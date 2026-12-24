"""CPU regression tests. No BART installation, checkpoint or real data required."""

import os, sys, tempfile, unittest, types, copy, contextlib, io
from pathlib import Path
from unittest.mock import patch

os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    MPLBACKEND="Agg",
    PADIS_PATCH_BATCH="49",
    PADIS_PATCH_CHECKPOINT="0",
)
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "eval"), str(ROOT)]
import numpy as np
import torch
import knee_metrics as m, knee_run as run, knee_pair as pair

torch.set_num_threads(2)


class Tests(unittest.TestCase):
    def setUp(self):
        self.g = np.random.default_rng(43).random((384, 384))

    def test_identity(self):
        d = m.evaluate(self.g, self.g)
        for r in m.REGIONS:
            self.assertEqual(
                (d["psnr_" + r], d["ssim_" + r], d["nrmse_" + r]), (np.inf, 1.0, 0.0)
            )

    def test_crop(self):
        g = self.g
        x = g.copy()
        x[:32] += 2
        x[:, 352:] += 1
        self.assertTrue(np.array_equal(m.crop(g, "center320"), g[32:352, 32:352]))
        d = m.evaluate(g, x)
        self.assertEqual(d["ssim_center320"], 1)
        self.assertLess(d["ssim_full384"], 1)
        x[32, 351] += 1
        self.assertGreater(m.evaluate(g, x)["nrmse_center320"], 0)
        x = g.copy()
        x[180, 180] += 1
        a = m.evaluate(g, x)
        for r in m.REGIONS:
            self.assertLess(a["ssim_" + r], 1)
        g[:32] = 999
        b = m.evaluate(g, x)
        self.assertEqual(a["psnr_center320"], b["psnr_center320"])
        self.assertEqual(a["ssim_center320"], b["ssim_center320"])

    def test_scale_complex(self):
        x = self.g * 0.8
        a = m.evaluate(self.g, x)
        b = m.evaluate(self.g * 6j, x * 6)
        np.testing.assert_allclose(list(a.values()), list(b.values()), atol=1e-11)
        self.assertAlmostEqual(a["nrmse_center320"], 0.2)

    def test_invalid(self):
        for x in [
            np.zeros((320, 320)),
            np.zeros_like(self.g),
            self.g * np.nan,
            np.full_like(self.g, np.inf),
        ]:
            with self.assertRaises(ValueError):
                m.evaluate(x, self.g)

    def test_pair(self):
        self.assertEqual(pair.gain(3, 5, "psnr_full384"), 2)
        self.assertAlmostEqual(pair.gain(0.1, 0.2, "ssim_center320"), 0.1)
        self.assertAlmostEqual(pair.gain(0.2, 0.1, "nrmse_center320"), 0.1)
        self.assertEqual(m.stats([1, 3])["std"], 1)

    def test_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "run"
            m.reserve(p, "run")
            with self.assertRaises(ValueError):
                m.reserve(p, "run")
            with self.assertRaises(ValueError):
                m.reserve(p, "pair", True)
            m.reserve(p, "run", True)
            with self.assertRaises(FileNotFoundError):
                m.array(p, 1)

    def test_cpu_pipeline(self):
        import dnnlib

        # Only unrelated import-time dependencies are stubbed. No posterior function replaced.
        stubs = {k: types.ModuleType(k) for k in ["bart", "diffusers", "sigpy"]}
        stubs["bart"].bart = None
        stubs["diffusers"].AutoencoderKL = None
        with patch.dict(sys.modules, stubs), patch.object(
            dnnlib.util, "configure_bart", return_value=None
        ), tempfile.TemporaryDirectory() as tmp, patch.object(
            torch.Tensor, "cuda", lambda x, *args, **kwargs: x
        ), patch.dict(
            m.HASH, m.HASH.copy()
        ), contextlib.redirect_stdout(
            io.StringIO()
        ):
            import evaluator_fixed_seed123 as fixed, evaluator, utils, recon

            val = Path(tmp) / "val"
            val.mkdir()
            rows = [
                dict(new_sample_id=i, original_sample_id=j, source_filename=f"f{j}.h5")
                for i, j in enumerate(j for j in range(37) if j not in {9, 31})
            ]
            m.write(val / "manifest_knee35.csv", rows)
            self.assertEqual(m.cohort(val, [24])[0]["original_sample_id"], 25)
            with self.assertRaises(ValueError):
                m.cohort(val, [35])
            torch.manual_seed(7)
            d = dict(
                gt=torch.tensor(self.g, dtype=torch.complex64),
                ksp=torch.randn(15, 384, 384, dtype=torch.complex64),
                s_map=torch.randn(15, 384, 384, dtype=torch.complex64) / 4,
                norm_consts_99=1.0,
            )
            for r in [4, 7]:
                t = torch.zeros(1, 384, 384, dtype=torch.float64)
                n = 25 if r == 4 else 24
                t[:, :, 180 : 180 + n] = 1
                t[:, :, : 384 // r - n] = 1
                with self.assertRaises(ValueError):
                    m.mask_hash(t.numpy(), r)
                m.HASH[r] = m.hashlib.sha256(
                    t.numpy().astype("u1").tobytes()
                ).hexdigest()
                d[f"mask_{r}"] = t
                m.mask_hash(t.numpy(), r)
            torch.save(d, val / "sample_0.pt")
            (
                (val / "sample_1.pt").hardlink_to(val / "sample_0.pt")
                if hasattr(Path, "hardlink_to")
                else os.link(val / "sample_0.pt", val / "sample_1.pt")
            )
            ck = Path(tmp) / "mock.pkl"
            ck.write_bytes(b"not loaded")
            a = run.args(
                [
                    "--val-dir",
                    str(val),
                    "--network",
                    str(ck),
                    "--sample-indices",
                    "0",
                    "--mask-select",
                    "7",
                    "--experiment-name",
                    "smoke",
                    "--model-name",
                    "A",
                    "--dry-run",
                    "--output-root",
                    str(Path(tmp) / "results"),
                ]
            )
            out, cfg, info = run.prepare(a)
            self.assertFalse(out.exists())

            class Net(torch.nn.Module):
                def round_sigma(self, x):
                    return x

                def forward(self, x, t, p, c):
                    return x * 0.98

            net = Net()

            def create(cls, ids):
                return cls(net, 7, str(val), 384, 64, 64, seed=123, sample_indices=ids)

            ev = create(fixed.DPSHyperEvaluator, [0, 1])
            old = create(evaluator.DPSHyperEvaluator, [0])
            y, g, op = ev._load_sample(0)
            y0, _, op0 = old._load_sample(0)
            self.assertTrue(torch.equal(y, y0) and torch.equal(op.maps, op0.maps))
            self.assertEqual(y.dtype, torch.complex128)
            z = m.cpu_zf(d, 7)
            np.testing.assert_array_equal(z, op.adjoint(y).numpy())
            k = d["ksp"] * d["mask_7"]
            centered = torch.fft.fftshift(
                torch.fft.ifft2(torch.fft.ifftshift(k, dim=(-2, -1)), norm="ortho"),
                dim=(-2, -1),
            )
            np.testing.assert_allclose(
                z.squeeze(), (centered * d["s_map"].conj()).sum(0).numpy(), atol=1e-10
            )
            u = torch.randn(1, 384, 384, dtype=torch.complex128)
            left = (
                op.forward(torch.view_as_real(u).permute(0, 3, 1, 2)).conj() * y
            ).sum()
            right = (u.conj() * op.adjoint(y)).sum()
            torch.testing.assert_close(left, right)

            def draw(e):
                e._set_sample_seed(idx=0, gpu_id=0)
                e._reset_sample_latent(gpu_id=0)
                return recon.dps2(
                    net,
                    e.latents,
                    e.latents_pos,
                    op,
                    y,
                    num_steps=2,
                    inner_loops=1,
                    sigma_max=1.0,
                    device="cpu",
                )[0].numpy()

            x = draw(ev)
            np.testing.assert_array_equal(x, draw(create(fixed.DPSHyperEvaluator, [0])))
            # Exercise the complete Knee runner with CUDA plumbing and pickle I/O isolated.
            a.device = "cpu"
            a.num_steps = 2
            a.inner_loops = 1
            out.mkdir(parents=True)
            with contextlib.ExitStack() as stack:
                for key in (
                    "current_device",
                    "set_device",
                    "synchronize",
                    "get_device_name",
                    "get_device_properties",
                    "reset_peak_memory_stats",
                    "max_memory_allocated",
                    "max_memory_reserved",
                ):
                    stack.enter_context(patch.object(torch.cuda, key, return_value=0))
                stack.enter_context(
                    patch.object(run.pickle, "load", return_value={"ema": net})
                )
                stack.enter_context(patch.object(Net, "cuda", lambda self: self))
                run.execute(a, out, copy.deepcopy(cfg))
            np.testing.assert_array_equal(m.array(out / "evaluate/recons", 0), x)
            self.assertTrue((out / "evaluate/metrics/per_image_center320.csv").exists())
            b = m.evaluate(self.g, x)
            self.assertAlmostEqual(
                utils._psnr_np(self.g, m.mag(x), np.ptp(self.g)), b["psnr_full384"]
            )
            self.assertAlmostEqual(
                utils._nrmse_np(self.g, m.mag(x)), b["nrmse_full384"]
            )
            cfg.update(status="complete", levels_with_terminal_zero=[1, 0.003, 0])
            other = copy.deepcopy(cfg)
            other["posterior"]["rho"] = 4
            with self.assertRaises(ValueError):
                pair.compatible(cfg, other)
            for name in ["A", "B"]:
                folder = Path(tmp) / name
                dest = folder / "evaluate"
                for sub in ["zero_filled", "recons"]:
                    (dest / sub).mkdir(parents=True)
                np.save(dest / "zero_filled/zf_0.npy", z.squeeze())
                np.save(dest / "recons/recon_patch_0.npy", x)
                m.dump(folder / "run_config.json", dict(cfg, model=name))
                m.dump(folder / "checkpoint_info.json", info)
                m.write(folder / "timing.csv", [dict(sample_id=0, recon_time_s=1)])
            with patch.object(
                sys,
                "argv",
                [
                    "offline",
                    "--val-dir",
                    str(val),
                    "--recon-dir",
                    str(dest / "recons"),
                    "--mask-select",
                    "7",
                    "--sample-indices",
                    "0",
                    "--output-dir",
                    str(Path(tmp) / "offline"),
                ],
            ):
                m.main()
            self.assertFalse(
                m.read(Path(tmp) / "offline/metrics/summary.json")["complete35"]
            )
            with patch.object(
                sys,
                "argv",
                [
                    "pair",
                    "--val-dir",
                    str(val),
                    "--baseline",
                    str(Path(tmp) / "A"),
                    "--candidate",
                    str(Path(tmp) / "B"),
                    "--output-dir",
                    str(Path(tmp) / "pair"),
                ],
            ):
                pair.main()
            self.assertEqual(
                m.read(Path(tmp) / "pair/summary.json")["metrics"][
                    "delta_psnr_center320"
                ]["ties"],
                1,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
