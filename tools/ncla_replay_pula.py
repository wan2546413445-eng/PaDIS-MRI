"""Replay a recorded pure-pULA control, including its actual noise schedule."""
import json
import os
from pathlib import Path
import subprocess
import sys

from eval_pula import run

def main(config, mask, output):
    recorded = json.loads(Path(config).read_text())
    expected = dict(pula_levels=47, langevin_steps=5, sigma_min=.01, sigma_max=1.,
                    trajectories=1, seed=123, dps_tail_sigmas=[], patch_batch=int(os.environ["PADIS_PATCH_BATCH"]))
    for key, value in expected.items():
        if recorded.get(key) != value:
            raise ValueError(f"Control setting {key}: expected {value}, got {recorded.get(key)}")
    args = []
    for key, value in recorded.items():
        # Use the canonical parser defaults to enumerate actual reconstruction arguments.
        if key in {"model_path", "val_dir", "out_root", "mask_select", "sample_indices"} or value is None:
            continue
        if key not in accepted:
            continue
        if isinstance(value, bool):
            if value:
                args.append("--"+key)
        else:
            args.extend(["--"+key, ",".join(map(str,value)) if isinstance(value,list) else str(value)])
    args.extend(["--model_path", os.environ["MODEL_PATH"], "--val_dir", os.environ["VAL_DIR"],
                 "--out_root", output, "--mask_select", mask, "--sample_indices", os.environ["SAMPLES"]])
    sys.argv = ["eval_pula/run.py", *args]
    parsed = run.parse_args()
    levels, tail, count = run.sampling_schedule(parsed)
    if levels[1:count+1] != recorded["sigma_levels"] or tail:
        raise ValueError("Recorded and replayed pULA noise levels differ")
    subprocess.run([sys.executable, *sys.argv], check=True)

if __name__ == "__main__":
    args = sys.argv[1:]
    sys.argv = ["run.py", "--model_path", ".", "--val_dir", ".", "--out_root", "."]
    accepted = vars(run.parse_args()).keys()
    main(*args)
