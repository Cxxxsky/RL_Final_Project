"""Choose one policy per available group on a separate validation split."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from env.interface_spec import PROJECT_ROOT, load_yaml_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation_dir", type=Path)
    parser.add_argument("test_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    val, test = [json.loads((p / "manifest.json").read_text()) for p in (args.validation_dir, args.test_dir)]
    if val.get("protocol") != "stage3-queues-cube-noise-scaled-table" or test.get("protocol") != val["protocol"]:
        raise ValueError("Expected both splits to use the Stage 3 observation and action protocol")
    if val["backend"] != test["backend"] or val["models"] != test["models"] or val["config_sha256"] != test["config_sha256"]:
        raise ValueError("Use the same backend, configuration and checkpoints across splits")
    v0, t0 = val["first_seed"], test["first_seed"]
    if max(v0, t0) < min(v0 + val["episodes"], t0 + test["episodes"]):
        raise ValueError("Validation layouts overlap the test set")
    with (args.validation_dir / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    cfg = load_yaml_config()
    result = {}
    for group in sorted({r["group"] for r in rows}):
        candidates = []
        for seed in cfg["project"]["seed_list"]:
            subset = [r for r in rows if r["group"] == group and int(r["training_seed"]) == seed]
            if len(subset) != len(cfg["evaluation"]["held_out_conditions"]) or {r["condition"] for r in subset} != set(cfg["evaluation"]["held_out_conditions"]):
                raise ValueError(f"Incomplete validation: {group}, seed {seed}")
            sr = float(np.mean([float(r["success_rate"]) for r in subset]))
            err = float(np.mean([float(r["mean_final_error_m"]) for r in subset]))
            candidates.append((-sr, err, seed))
        neg_sr, err, seed = min(candidates)
        model = Path("checkpoints") / group / f"seed_{seed}.npz"
        if not (PROJECT_ROOT / model).is_file():
            raise FileNotFoundError(model)
        result[group] = dict(seed=seed, checkpoint=model.as_posix(), validation_success_rate=-neg_sr,
                             validation_mean_error_m=err, sha256=val["models"][f"{group}/seed_{seed}"])
    if args.output.name == "best_for_real.json" and set(result) != set(cfg["ablation_groups"]):
        raise ValueError("Final handoff requires all four groups; use a provisional filename")
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
