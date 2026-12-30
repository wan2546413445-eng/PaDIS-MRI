"""Training-only grouped weight gradients and per-branch Adam displacement projection."""
from contextlib import contextmanager
from functools import partial
import torch
from torch.nn import functional as F

TOL = 1e-12


def groups(sigma, side, n):
    s = sigma.detach().reshape(-1)
    if s.numel() != n or not torch.isfinite(s).all():
        raise ValueError("Need one finite raw sigma per input")
    if side == 64 and (n % 2 or not torch.equal(s[:n//2], s[n//2:])):
        raise ValueError("Expected [sigma, sigma] for P64")
    return tuple(torch.where(mask)[0] for mask in (s <= .5, s > .5))


def adjoint(g):
    flat = g.flatten(2)
    left, right = flat[..., :4], flat[..., 5:].flip(-1)
    r = left + right - 2 * flat[..., 4:5]
    return left - right, r - (2 / 3) * r.mean(-1, keepdim=True)


class GroupConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, indices, cache):
        ctx.save_for_backward(x, w, *indices)
        ctx.cache = cache
        return F.conv2d(x, w, padding=1)

    @staticmethod
    def backward(ctx, dy):
        x, w, lo, hi = ctx.saved_tensors
        dx = torch.nn.grad.conv2d_input(x.shape, w, dy, padding=1) if ctx.needs_input_grad[0] else None
        total = None
        for group, ix in enumerate((lo, hi)):
            if not ix.numel():
                continue
            if ix.numel() == len(x):
                g = torch.nn.grad.conv2d_weight(x, w.shape, dy, padding=1)
            else:
                g = torch.nn.grad.conv2d_weight(x.index_select(0, ix), w.shape,
                                               dy.index_select(0, ix), padding=1)
            if group == 0:
                for acc, grad in zip(ctx.cache, adjoint(g)):
                    acc.add_(grad)
            if total is None:
                total = g
            else:
                total.add_(g)
        # effective_weight's original graph applies both adjoints to total.
        return dx, total, None, None


def project(d, low, high):
    """Closest feasible descent displacement. FP64 workspace for one branch only."""
    shape = d.shape
    x, u, v = (t.flatten().double() for t in (d, low, high))
    norm = torch.linalg.vector_norm
    a, b, scale = norm(u), norm(v), norm(x)
    u, v = u / a.clamp_min(1e-300), v / b.clamp_min(1e-300)
    eps = TOL * scale

    def feasible(y):
        return (u.dot(y) >= -eps) & (v.dot(y) >= -eps)

    change = (a > 0) & (b > 0) & (scale > 0) & ~feasible(x)
    # Twice orthogonalize for nearly parallel or antiparallel normals.
    q = v - u.dot(v) * u
    q = q - u.dot(q) * u
    length = norm(q)
    q = torch.where(length > TOL, q / length.clamp_min(1e-300), 0.)
    first = x - u.dot(x) * u
    best, dist = torch.zeros_like(x), scale
    for y in (first, x - v.dot(x) * v, first - q.dot(first) * q):
        radius = norm(y - x)
        use = feasible(y) & (radius < dist)
        best = torch.where(use, y, best)
        dist = torch.where(use, radius, dist)
    return torch.where(change, best, x).reshape(shape), change


class Router:
    def __init__(self, net):
        self.net = net
        self.layers = {}
        self.targets = []
        for name, m in net.named_modules():
            if not hasattr(m, 'coefficients') or not hasattr(m, 'difference_kernel'):
                continue
            if not (name.endswith('.conv0') and '_block' in name and m.balanced_lsc
                    and set(m.coefficients) == {'fdc', 'sdc'} and not hasattr(m, 'ms_out')):
                raise ValueError('Unexpected CA-NDGR target ' + name)
            cache = []
            for key in ('fdc', 'sdc'):
                p = m.coefficients[key]
                cache.append(torch.zeros_like(p))
                self.targets.append((key, p, cache[-1]))
            self.layers[m] = cache
        if len(self.layers) != 27 or net.sigma_data != .5 or net.use_fp16:
            raise ValueError('Expected 27 static Balanced LSC blocks and sigma_data=.5')
        self.reset()

    def reset(self):
        self.count = [0, 0]
        self.rounds = 0
        for _, _, acc in self.targets:
            acc.zero_()

    def _conv(self, layer, x):
        y = GroupConv.apply(x, layer.effective_weight(), self.indices, self.layers[layer])
        if layer.bias is not None:
            y = y.add_(layer.bias.to(x.dtype).reshape(1, -1, 1, 1))
        return y

    @contextmanager
    def capture(self):
        # Scope to one synchronous loss call. Never serialize hooks or caches.
        def mark(module, args, kwargs):
            x = args[0] if args else kwargs['x']
            s = args[1] if len(args) > 1 else kwargs['sigma']
            self.indices = groups(s, x.shape[-1], len(x))
            self.rounds += 1
            for k, ix in enumerate(self.indices):
                self.count[k] += ix.numel()

        hook = self.net.register_forward_pre_hook(mark, with_kwargs=True)
        try:
            for m in self.layers:
                m.forward = partial(self._conv, m)
            yield
        finally:
            hook.remove()
            for m in self.layers:
                del m.forward
            self.indices = None

    @torch.no_grad()
    def step(self, optimizer):
        if self.rounds != 4:
            raise RuntimeError('Expected four Patch_EDMPrecond calls per step')
        pairs = all(self.count)
        if not torch.stack([torch.isfinite(t).all() for _, p, l in self.targets
                            for t in (p, l, p.grad, p.grad-l)]).all():
            raise FloatingPointError('Nonfinite CA-NDGR gradient or parameter')
        before = [p.clone() for _, p, _ in self.targets] if pairs else []
        optimizer.step()
        if not torch.stack([p.isfinite().all() for _, p, _ in self.targets]).all():
            raise FloatingPointError('Nonfinite Adam candidate')
        stats = {'fdc': [], 'sdc': []}
        if pairs:
            flags = []
            for (key, p, l), old in zip(self.targets, before):
                d = old.double() - p.double()
                y, changed = project(d, l, p.grad-l)
                # Reuse the pre-step buffer. One batched decision for all branches.
                flags.append(changed)
                candidate = torch.where(changed, (old.double()-y).to(p.dtype), p)
                size = d.norm()
                kept = (old.double()-candidate.double()).norm()
                old.copy_(candidate)
                ratio = torch.where(size > 0, kept/size.clamp_min(1e-300), 1.)
                stats[key].append(torch.stack((changed.double(), ratio,
                                               ((size > 0) & (ratio <= 1e-6)).double())))
            for flag, (_, p, _), candidate in zip(torch.stack(flags).tolist(), self.targets, before):
                if flag:
                    p.copy_(candidate)
        return {key: torch.stack(rows).mean(0) if rows else
                self.targets[0][1].new_tensor([0., 1., 0.], dtype=torch.float64)
                for key, rows in stats.items()}
