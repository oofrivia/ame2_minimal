"""Summarize Phase 3 closed-loop JSON and fused-map recordings.

Closed-loop episodes are produced by ``play.py --eval_episodes``. This script
does not start Isaac Sim.

    python scripts/neural_mapping/eval_closed_loop.py --json run_a.json run_b.json
    python scripts/neural_mapping/eval_closed_loop.py --npz clip.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _rate(num: float, den: float) -> float:
    return float(num) / float(den) if den else float("nan")


def summarize_reach(path: Path) -> None:
    report = json.loads(path.read_text())
    episodes = int(report["episodes"])
    print(
        f"{path.name}  episodes {episodes}  "
        f"reach {_rate(report['reached'], episodes):.3f}  "
        f"reach_late {_rate(report['reached_late'], episodes):.3f}  "
        f"early {_rate(report['early'], episodes):.3f}  "
        f"timeout {_rate(report['timeout'], episodes):.3f}  "
        f"mean_end_dist {report['mean_end_dist_m']:.3f} m"
    )
    rows = []
    for name, row in sorted(report["by_terrain"].items()):
        n = int(row["episodes"])
        rows.append((name, n, _rate(row["reached"], n), _rate(row["early"], n), row["mean_end_dist_m"]))
    if rows:
        print(f"  {'terrain':<14} {'n':>4} {'reach':>7} {'early':>7} {'end_m':>7}")
        for name, n, reach, early, dist in rows:
            print(f"  {name:<14} {n:4d} {reach:7.3f} {early:7.3f} {dist:7.3f}")


def score_npz(path: Path) -> dict:
    """Pooled map error on cells the fuser has observed and the ray hit."""
    data = np.load(path)
    est = data["est"]
    gt = data["gt"].astype(np.float64)
    std = np.sqrt(np.maximum(data["var"], 0.0))
    seen = std < 2.5
    finite = np.isfinite(gt) & (gt > -50.0)
    ok = seen & finite
    err = np.abs(est.astype(np.float64) - gt)

    def _pack(frame_slice: slice) -> dict:
        mask = ok[frame_slice]
        values = err[frame_slice][mask]
        if values.size == 0:
            return {"cells": 0, "median_m": None, "mae_m": None, "p90_m": None, "within_5cm": None, "within_15cm": None}
        return {
            "cells": int(values.size),
            "median_m": float(np.median(values)),
            "mae_m": float(values.mean()),
            "p90_m": float(np.quantile(values, 0.9)),
            "within_5cm": float(np.mean(values <= 0.05)),
            "within_15cm": float(np.mean(values <= 0.15)),
        }

    out = {"path": str(path), "frames": int(est.shape[0]), "all": _pack(slice(None))}
    goal = data["goal"][:, :2]
    if goal.shape[0] > 1:
        jump = np.linalg.norm(np.diff(goal, axis=0), axis=1)
        hits = np.flatnonzero(jump > 1.0)
        if hits.size:
            cut = int(hits[0]) + 1
            out["goal_switch_frame"] = cut
            out["before_switch"] = _pack(slice(0, cut))
            out["after_switch"] = _pack(slice(cut, None))
    return out


def _print_pack(title: str, pack: dict) -> None:
    if not pack["cells"]:
        print(f"  {title}: no observed cells")
        return
    print(
        f"  {title}: cells {pack['cells']}  median {100 * pack['median_m']:.2f} cm  "
        f"mae {100 * pack['mae_m']:.2f} cm  p90 {100 * pack['p90_m']:.2f} cm  "
        f"within5 {100 * pack['within_5cm']:.1f}%  within15 {100 * pack['within_15cm']:.1f}%"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", nargs="*", default=[])
    parser.add_argument("--npz", nargs="*", default=[])
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    fused = []
    for name in args.json:
        summarize_reach(Path(name))
    for name in args.npz:
        scored = score_npz(Path(name))
        fused.append(scored)
        print(Path(name).name)
        _print_pack("all frames", scored["all"])
        if "before_switch" in scored:
            _print_pack("before goal switch", scored["before_switch"])
            _print_pack("after goal switch", scored["after_switch"])
    if args.out:
        Path(args.out).write_text(json.dumps({"fusion": fused}, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
