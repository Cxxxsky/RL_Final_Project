"""Validate a measured run. With no arguments, also check the final relay files."""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from env.interface_spec import DEFAULT_CONFIG_PATH, load_yaml_config


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def check_split(folder, models, conditions, count):
    manifest = json.loads((folder / "manifest.json").read_text())
    require(manifest.get("protocol") == "stage3-queues-cube-noise-scaled-table", f"{folder}: incompatible sensing protocol")
    require(manifest["config_sha256"] == sha(DEFAULT_CONFIG_PATH), f"{folder}: frozen config changed")
    require(manifest["models"] == models, f"{folder}: model hashes differ")
    require(manifest["episodes"] == count, f"{folder}: wrong episode count")
    require(manifest["settings"] == load_yaml_config()["evaluation"], f"{folder}: condition settings differ")
    require(manifest["backend"] in ("numpy", "mujoco"), f"{folder}: unknown backend")
    start = manifest["first_seed"]
    layouts = set(range(start, start + count))
    rows = read_csv(folder / "episodes.csv")
    keys = Counter()
    for r in rows:
        key = (f"{r['group']}/seed_{r['training_seed']}", r["condition"], int(r["layout_seed"]))
        keys[key] += 1
        require(r["success"] in ("0", "1"), f"Invalid outcome: {key}")
        hit = r["first_hit_s"]
        require((r["success"] == "0" and not hit) or
                (r["success"] == "1" and hit and 0 < float(hit) <= 5.000001), f"Invalid hit time: {key}")
        error = float(r["error_m"])
        require(math.isfinite(error) and error >= 0, f"Invalid error: {key}")
    expected = {(m, c, s) for m in models for c in conditions for s in layouts}
    require(set(keys) == expected and max(keys.values()) == 1, f"{folder}: missing, extra or duplicate trials")
    summary = read_csv(folder / "summary.csv")
    index = {(f"{r['group']}/seed_{r['training_seed']}", r["condition"]): r for r in summary}
    require(set(index) == {(m,c) for m in models for c in conditions} and len(summary)==len(index),
            f"{folder}: incomplete summary")
    for (model, condition), entry in index.items():
        trials = [r for r in rows if f"{r['group']}/seed_{r['training_seed']}" == model and r["condition"] == condition]
        hits = [float(r["first_hit_s"]) for r in trials if r["success"] == "1"]
        require(int(entry["episodes"]) == count and math.isclose(float(entry["success_rate"]), len(hits)/count),
                f"{folder}: success summary mismatch")
        require(math.isclose(float(entry["mean_final_error_m"]), sum(float(r["error_m"]) for r in trials)/count),
                f"{folder}: error summary mismatch")
        hit_mean = entry["mean_first_hit_s_success_only"]
        require((not hits and not hit_mean) or
                (hits and hit_mean and math.isclose(float(hit_mean), sum(hits)/len(hits))), f"{folder}: hit-time mismatch")
    return manifest["backend"], layouts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, help="Run directory. Default is results/stage4/final.")
    p.add_argument("--groups", nargs="+", choices=list("ABCD"), default=list("ABCD"))
    args = p.parse_args()
    relay = args.results is None
    folder = args.results or ROOT / "results/stage4/final"
    groups = {f"group_{g}" for g in args.groups}
    full = groups == {"group_A", "group_B", "group_C", "group_D"}
    if relay:
        require(full, "Relay verification requires all four groups")
    cfg = load_yaml_config()
    seeds = cfg["project"]["seed_list"]
    models = {f"{g}/seed_{s}": sha(ROOT / "checkpoints" / g / f"seed_{s}.npz") for g in groups for s in seeds}
    cond = cfg["evaluation"]["held_out_conditions"]
    test_backend, test = check_split(folder/"test", models, cond, cfg["evaluation"]["episodes_per_condition"])
    val_backend, val = check_split(folder/"validation", models, cond, 50)
    require(test_backend == val_backend and test.isdisjoint(val), "Incompatible or overlapping splits")
    candidates = json.loads((folder / ("best_for_real.json" if full else "representative_provisional.json")).read_text())
    require(set(candidates) == groups, "Representative list incomplete")
    for g, data in candidates.items():
        key = f"{g}/seed_{data['seed']}"
        require(data["sha256"] == models[key] and data["checkpoint"] == f"checkpoints/{key}.npz",
                f"Representative mismatch: {g}")
    for name in ("comparison.png","learning_efficiency.png"):
        require((folder/name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), f"Missing figure {name}")
    if relay:
        require(json.loads((ROOT/"checkpoints/best_for_real.json").read_text()) == candidates, "Publish the verified representatives")
        for name in ("comparison.png","learning_efficiency.png"):
            require(sha(ROOT/"report/figures"/name) == sha(folder/name), f"Publish {name}")
        section = (ROOT/"report/REPORT_DRAFT.md").read_text().split("## 3.", 1)[1].split("## 4.", 1)[0]
        require("交棒前填写" not in section and len(section.strip()) > 100, "Complete report section 3")
    print(f"Verified {len(models)} checkpoints, {len(cond)} conditions, {len(test)} test layouts and {len(val)} validation layouts. Backend: {test_backend}.")
    print("Inspect camera video, hardware model, failure analysis and Stage 3 wrapper alignment separately.")


if __name__ == "__main__":
    main()
