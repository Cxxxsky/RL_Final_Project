"""Audit A/F episode alignment and write comparisons at the training-seed level."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

CONDITIONS = {
    "nominal": "正常",
    "unseen_delays": "未见延迟",
    "sensing_bias": "感知偏差",
    "combined_perturbations": "组合扰动",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with (args.run / "mujoco/episodes.csv").open(newline="") as stream:
        episodes = list(csv.DictReader(stream))
    manifest = json.loads((args.run / "mujoco/manifest.json").read_text())
    assert manifest["backend"] == "mujoco" and manifest["first_seed"] == 92000
    assert manifest["episodes"] == 100 and len(episodes) == 2400
    for arm in ("A", "F"):
        for seed in range(3):
            model = args.run / arm / f"seed_{seed}.npz"
            assert hashlib.sha256(model.read_bytes()).hexdigest() == manifest["models"][f"group_{arm}/seed_{seed}"]
    keyed = {(r["group"], int(r["training_seed"]), r["condition"], int(r["layout_seed"])): r
             for r in episodes}
    assert len(keyed) == len(episodes)
    comparisons = []
    for condition in CONDITIONS:
        for seed in range(3):
            a, f = [[keyed[f"group_{arm}", seed, condition, layout] for layout in range(92000, 92100)]
                    for arm in ("A", "F")]
            for ar, fr in zip(a, f):
                assert ar["success"] in {"0", "1"} and fr["success"] in {"0", "1"}
                for coord in ("start_x", "start_y", "target_x", "target_y"):
                    assert ar[coord] == fr[coord]
            a_hit = sum(int(r["success"]) for r in a)
            f_hit = sum(int(r["success"]) for r in f)
            comparisons.append(dict(condition=condition, training_seed=seed, episodes=100,
                                    A_successes=a_hit, F_successes=f_hit, F_minus_A_pp=f_hit-a_hit,
                                    A_mean_end_error_cm=100 * mean(float(r["error_m"]) for r in a),
                                    F_mean_end_error_cm=100 * mean(float(r["error_m"]) for r in f)))
    with (args.output / "A-F逐种子比较.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    table = ["| 条件 | A 原版 PPO | F 校准后 PPO | 差值 | 三个种子的差值（百分点） |",
             "| --- | ---: | ---: | ---: | --- |"]
    for condition, name in (*CONDITIONS.items(), (None, "四条件合计")):
        rows = [row for row in comparisons if condition is None or row["condition"] == condition]
        n = sum(row["episodes"] for row in rows)
        ac = sum(row["A_successes"] for row in rows)
        fc = sum(row["F_successes"] for row in rows)
        seed_delta = [mean(row["F_minus_A_pp"] for row in rows if row["training_seed"] == seed)
                      for seed in range(3)]
        table.append(f"| {name} | {ac}/{n}（{100*ac/n:.1f}%） | {fc}/{n}（{100*fc/n:.1f}%） | "
                     f"{100*(fc-ac)/n:+.1f} 个百分点 | " + " / ".join(f"{x:+g}" for x in seed_delta) + " |")
    (args.output / "A-F结果表.md").write_text("\n".join(table) + "\n")
    print("\n".join(table))


if __name__ == "__main__":
    main()
