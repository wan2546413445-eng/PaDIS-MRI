"""Compare two complete Knee runs. Positive changes favor the second model."""

import argparse
from pathlib import Path
import numpy as np
import knee_metrics as m


def compatible(a, b):
    for c in (a, b):
        m.check(
            c["status"] == "complete" and c["protocol"] == m.PROTOCOL,
            "Incomplete run or different evaluation protocol",
        )
    for key in [
        "manifest_sha256",
        "rows",
        "mask",
        "mask_hashes",
        "data_hashes",
        "posterior",
        "levels_with_terminal_zero",
        "core",
    ]:
        m.check(a[key] == b[key], f"{key} differs. Cannot report matched comparison.")


def gain(a, b, key):
    if a == b:
        return 0.0
    return a - b if key.startswith("nrmse") else b - a


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "candidate", "output-dir"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--val-dir", type=Path, default=m.VAL)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    runs = [a.baseline, a.candidate]
    cfg = [m.read(x / "run_config.json") for x in runs]
    compatible(*cfg)
    c = cfg[0]
    m.check(
        m.sha(a.val_dir / "manifest_knee35.csv") == c["manifest_sha256"],
        "Manifest changed",
    )
    meta = m.cohort(a.val_dir, [x["sample_id"] for x in c["rows"]])
    m.check(meta == c["rows"], "Sample mapping changed")
    out = a.output_dir
    m.protect(out, a.val_dir, *runs)
    m.reserve(out, "pair", a.overwrite)
    results = []
    for row in meta:
        i = row["sample_id"]
        m.check(
            m.sha(a.val_dir / f"sample_{i}.pt") == c["data_hashes"][str(i)],
            "Sample changed",
        )
        d = m.sample(a.val_dir, i)
        g = d["gt"].numpy()
        z = [
            np.load(r / "evaluate/zero_filled" / f"zf_{i}.npy", allow_pickle=False)
            for r in runs
        ]
        m.check(
            z[0].shape == z[1].shape and np.allclose(z[0], z[1], rtol=1e-6, atol=1e-7),
            f"ZF differs {i}",
        )
        x = [m.array(r / "evaluate/recons", i) for r in runs]
        left, right = [m.evaluate(g, t) for t in x]
        delta = {"delta_" + k: gain(left[k], right[k], k) for k in left}
        record = dict(
            **row,
            mask=c["mask"],
            baseline=c["model"],
            candidate=cfg[1]["model"],
            **delta,
        )
        m.plot(
            out,
            record,
            [("GT", g), ("ZF", z[0]), (c["model"], x[0]), (cfg[1]["model"], x[1])],
        )
        results.append(record)
    summary = {}
    for key in delta:
        v = np.array([x[key] for x in results])
        summary[key] = dict(
            **m.stats(v),
            candidate_wins=int(sum(v > 0)),
            baseline_wins=int(sum(v < 0)),
            ties=int(sum(v == 0)),
        )
    m.write(out / "paired.csv", results)
    m.dump(
        out / "summary.json",
        dict(
            n=len(results),
            complete35=len(results) == 35,
            positive="favors candidate; reversed NRMSE",
            runs=runs,
            checkpoints=[m.read(r / "checkpoint_info.json")["sha256"] for r in runs],
            metrics=summary,
        ),
    )
    print(summary)


if __name__ == "__main__":
    main()
