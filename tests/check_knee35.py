"""Offline CPU contract test. Synthetic H5, deterministic test patterns, mock BART only."""

import ast, csv, sys, tempfile, hashlib, contextlib, io
from pathlib import Path
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from data import knee_val_data as k
import numpy as np, torch, h5py, sigpy as sp


def functions(file, names, env):
    tree = ast.parse((root / file).read_text())
    tree.body = [
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    exec(compile(tree, str(file), "exec", flags=0x1000000), env)
    return env


def bart(count, cmd, a, b=None):
    if cmd == "fft -iu 3":
        return k.npfft(a, True)
    if cmd == "fft -u 3":
        return k.npfft(a)
    if cmd == "whiten":
        assert a.shape[2:] == (1, 15) and b.shape == (900, 1, 1, 15)
        return a * 2
    if cmd == "ecalib -m 1 -c0 -r 24:24:1":
        assert a.shape[0] == 640 and a.shape[2:] == (1, 15)
        return np.ones_like(a) / np.sqrt(np.float32(15)), np.ones(a.shape[:2])
    assert cmd == "pics -S -i 30"
    return k.ls_single(k.npfft(a.squeeze(), True), b.squeeze())


def runtime(a):
    env = functions(
        "data/data_utils.py",
        {"forward_fs", "normalization_const"},
        dict(np=np, sp=sp, bart=bart),
    )
    return "MOCK", bart, sp, env["normalization_const"]


def rejected(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError("expected refusal")


def read(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def test(d):
    rows = []
    rois = []
    if len(sys.argv) == 3:
        rois = read(sys.argv[1])
        reviewed = {r["source_filename"]: r for r in read(sys.argv[2])}
    for i in range(37):
        name = f"{i}.h5"
        width = [368, 386, 320][i % 3]
        if len(sys.argv) == 3:
            name = next(r["source_filename"] for r in rois if int(r["sample_id"]) == i)
            width = int(reviewed[name]["kspace_shape"].split("x")[-1])
        else:
            rois.append(
                dict(
                    sample_id=i,
                    source_filename=name,
                    variant="candidate" if i in k.CANDIDATE_IDS else "legacy",
                    y=k.REVIEWED.get(i, (122, 0))[0],
                    x=k.REVIEWED.get(i, (122, 0))[1],
                    size=30,
                    min_eigen=1,
                    covariance_condition=1,
                    exact_zero_fraction=0,
                )
            )
        path = d / name
        rows.append(
            dict(
                sample_id=i,
                source_filename=name,
                source_h5=str(path),
                slice_index=20,
                acquisition="CORPDFS_FBK",
                field_strength_t=3,
            )
        )
        with h5py.File(path, "w") as f:
            f.attrs["acquisition"] = "CORPDFS_FBK"
            a = f.create_dataset(
                "kspace", (21, 15, 640, width), dtype="c8", chunks=(1, 1, 640, width)
            )
            o = f.create_dataset(
                "reconstruction_rss", (21, 320, 320), dtype="f4", chunks=(1, 320, 320)
            )
            if i == 25:
                gen = np.random.default_rng(123)
                a[20] = gen.standard_normal(
                    a.shape[1:], dtype="f"
                ) + 1j * gen.standard_normal(a.shape[1:], dtype="f")
                o[20] = 1
    k.write(d / "roi.csv", rois)
    k.write(d / "m.csv", rows)
    tensors = {}
    hashes = {}
    for r, n in [(4, 25), (7, 24)]:
        m = np.zeros((1, 384, 384), "f8")
        m[:, :, 180 : 180 + n] = 1
        m[:, :, : 384 // r - n] = 1
        tensors[f"mask_{r}"] = torch.tensor(m)
        hashes[r] = hashlib.sha256(m.astype("u1").tobytes()).hexdigest()
        np.save(d / f"fixed_brain_mask_{r}.npy", m.astype("u1"))
    torch.save(tensors, d / "brain.pt")
    args = [
        "--manifest",
        str(d / "m.csv"),
        "--noise-rois-csv",
        str(d / "roi.csv"),
        "--brain-mask-pt",
        str(d / "brain.pt"),
        "--h5-folder",
        str(d),
        "--output-root",
        str(d / "out"),
    ]
    dry = lambda: k.main(args + ["--dry-run"])
    rejected(dry)
    with patch.object(k, "EXPECTED_MASK_HASH", hashes), patch.object(
        k, "runtime", runtime
    ):
        dry()
        assert not (d / "out").exists()
        for j in [9, 31, 37]:
            rejected(lambda: k.main(args + ["--dry-run", "--sample-ids", str(j)]))
        k.write(d / "m.csv", rows[::-1])
        assert (
            k.cohort(k.parse(args), k.roi_table(d / "roi.csv"))[0]["original_sample_id"]
            == 36
        )
        k.write(d / "m.csv", rows)
        small = args + ["--sample-ids", "25"]
        k.main(small)
        rejected(lambda: k.main(small))
        out = d / "out"
        mapping = read(out / "manifest_knee35.csv")
        assert [int(r["original_sample_id"]) for r in mapping] == [
            i for i in range(37) if i not in (9, 31)
        ]
        assert mapping[24]["noise_roi_type"] == "candidate"
        assert len(list(out.glob("sample_*.pt"))) == 1
        s = k.load_pt(out / "sample_24.pt")
        scale = runtime(None)[3](
            s["s_map"].numpy(), s["gt"].numpy(), ACS_size=24, imsize=384
        )
        assert abs(scale - 1) < 1e-5
        assert np.load(out / "reference/official_rss/rss_24.npy").shape == (320, 320)
        assert np.load(out / "reference/whitened_rss/rss_24.npy").shape == (384, 384)
        env = functions("eval/utils.py", {"fftmod"}, dict(torch=torch))
        env.update(torch=torch, os=k.os, MRI_utils=lambda **kwargs: kwargs)
        loader = functions("eval/evaluator.py", {"_load_sample"}, env)["_load_sample"]
        with patch.object(torch.Tensor, "cuda", lambda self: self):
            for r in (4, 7):
                obj = type("Loader", (), dict(val_dir=str(out), mask_select=r))()
                y, x, op = loader(obj, 24)
                assert y.shape == (1, 15, 384, 384) and x.shape == (1, 1, 384, 384)
                assert torch.equal(
                    y,
                    env["fftmod"](s["ksp"].clone())[None] * tensors[f"mask_{r}"][None],
                )
        altered = np.load(d / "fixed_brain_mask_4.npy")
        altered[:, :, 0] = 0
        altered[:, :, 120] = 1
        np.save(d / "fixed_brain_mask_4.npy", altered)
        rejected(dry)
        return read(out / "preprocessing_summary.csv")[0]


if __name__ == "__main__":
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(
        io.StringIO()
    ):
        result = test(Path(tmp))
    print(
        "PASS mock only",
        {
            key: result[key]
            for key in (
                "original_sample_id",
                "new_sample_id",
                "pics_ls_rel",
                "pics_scale_rel",
                "R4_adjoint_error",
                "R7_adjoint_error",
                "full_forward_residual",
            )
        },
    )
