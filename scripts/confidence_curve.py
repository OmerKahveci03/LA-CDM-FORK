"""The HA's confidence over training: calibration (ECE) and discrimination (AUROC) at every validation step.

Reads ``val_step_<N>_episodes.csv`` from one or more training runs and writes one aggregate row per step
(no patient data), so the curve can be plotted anywhere:

    python scripts/confidence_curve.py --run baseline=outputs/cost_sweep/cost_1_attempt2/train \\
        --run h3a=outputs/h3/h3a_ha0/train --out outputs/confidence_curve.csv

Every scored HA call counts (each hypothesis with a 0-10 confidence), the same calls as the ECE in
``src/utils/episode_log.py`` and the AUROC in ``scripts/test_stats.py``. ECE uses one bin per confidence
value; AUROC asks whether confidence ranks right hypotheses above wrong ones (0.5 = no information).
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.test_stats import auroc, ha_calls  # noqa: E402
from src.utils.episode_log import expected_calibration_error, read_rows  # noqa: E402

FIELDS = ["run", "step", "episodes", "ha_calls", "ha_call_accuracy", "mean_confidence", "ece", "auroc",
          "final_hypothesis_accuracy", "final_auroc"]


def curve(name: str, train_dir: Path) -> list[dict]:
    episodes = train_dir / "episodes" if (train_dir / "episodes").is_dir() else train_dir
    points = []
    for path in sorted(episodes.glob("val_step_*_episodes.csv")):
        match = re.search(r"val_step_(\d+)_episodes\.csv$", path.name)
        if not match:
            continue
        rows = read_rows(path)
        calls = [call for row in rows for call in ha_calls(row)]
        finals = [(row["final_confidence"] / 10, row["final_hypothesis"] == row["label"]) for row in rows
                  if row["final_confidence"] is not None and row["final_hypothesis"] not in ("", "unknown")]
        points.append({
            "run": name,
            "step": int(match.group(1)),
            "episodes": len(rows),
            "ha_calls": len(calls),
            "ha_call_accuracy": sum(y for _, y in calls) / len(calls) if calls else None,
            "mean_confidence": sum(c for c, _ in calls) / len(calls) if calls else None,
            "ece": expected_calibration_error(rows),
            "auroc": auroc([c for c, _ in calls], [y for _, y in calls]),
            "final_hypothesis_accuracy": sum(y for _, y in finals) / len(finals) if finals else None,
            "final_auroc": auroc([c for c, _ in finals], [y for _, y in finals]),
        })
    return sorted(points, key=lambda p: p["step"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, metavar="NAME=TRAIN_DIR")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    points = []
    for item in args.run:
        name, sep, path = item.partition("=")
        if not sep or not Path(path).is_dir():
            raise SystemExit(f"--run needs NAME=TRAIN_DIR with an existing directory: {item}")
        found = curve(name, Path(path))
        if not found:
            raise SystemExit(f"{path}: no val_step_*_episodes.csv files")
        points.extend(found)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for p in points:
            writer.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in p.items()})

    print("| run | step | HA calls | HA accuracy | mean confidence | ECE | AUROC | final AUROC |")
    print("|---|---|---|---|---|---|---|---|")
    for p in points:
        def pct(v):
            return "-" if v is None else f"{100 * v:.1f}"

        def num(v):
            return "-" if v is None else f"{v:.3f}"
        print(f"| {p['run']} | {p['step']} | {p['ha_calls']} | {pct(p['ha_call_accuracy'])} | "
              f"{pct(p['mean_confidence'])} | {pct(p['ece'])} | {num(p['auroc'])} | {num(p['final_auroc'])} |")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
