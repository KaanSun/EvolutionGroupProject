"""
Summarize several EA runs (one per seed) saved by ea.py.

Usage (from the project root, after running ea.py with --seed 0..4):
  python source/summarize_seeds.py
  python source/summarize_seeds.py --seeds 15 67 22 100 30
  python source/summarize_seeds.py --mutation cauchy
"""

import argparse
import csv
from pathlib import Path

import numpy as np

import site_tools as st
from wind_model import aep, wake_loss


def load_history(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    evals = np.array([float(r["evals"]) for r in rows])
    best = np.array([float(r["best_fitness"]) for r in rows])
    mean = np.array([float(r["mean_fitness"]) for r in rows])
    return evals, best, mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutation", default="scheduled")
    ap.add_argument(
        "--results", default=None, help="results folder (default: DATA_DIR/results)"
    )
    ap.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="only these seeds, e.g. --seeds 15 67 22 100 30 (default: all found)",
    )
    args = ap.parse_args()

    root = Path(args.results) if args.results else st.DATA_DIR / "results"
    if args.seeds:
        runs = [root / f"{args.mutation}_seed{s}" for s in args.seeds]
        missing = [r.name for r in runs if not (r / "history.csv").exists()]
        if missing:
            raise SystemExit(f"Missing runs in {root}: {', '.join(missing)}")
    else:
        runs = sorted(
            root.glob(f"{args.mutation}_seed*"),
            key=lambda p: int(p.name.split("seed")[-1]),
        )
    if not runs:
        raise SystemExit(f"No runs found in {root} matching {args.mutation}_seed*")

    rows, curves = [], []
    for run in runs:
        seed = int(run.name.split("seed")[-1])
        best_xy = np.load(run / "best_layout.npy")
        evals, best, mean = load_history(run / "history.csv")
        rows.append(
            {
                "seed": seed,
                "evals": int(evals[-1]),
                "fitness": best[-1],
                "energy_gwh": aep(best_xy) / 1e6,
                "wake_loss_pct": 100 * wake_loss(best_xy),
                "cable_km": st.cable_length(best_xy) / 1000,
            }
        )
        curves.append((evals, best, mean))

    # per-seed table
    print(f"\n{len(rows)} runs ({args.mutation})")
    print(
        f"{'seed':>4} {'evals':>7} {'fitness':>9} {'GWh/yr':>8} {'wake %':>7} {'cable km':>9}"
    )
    for r in rows:
        print(
            f"{r['seed']:>4} {r['evals']:>7} {r['fitness']:>9.2f} {r['energy_gwh']:>8.1f} "
            f"{r['wake_loss_pct']:>7.2f} {r['cable_km']:>9.1f}"
        )

    budgets = {r["evals"] for r in rows}
    if len(budgets) > 1:
        print(
            f"\nWARNING: runs used different budgets {sorted(budgets)}; "
            "the summary mixes them."
        )

    # mean ± std across seeds
    print("\nacross seeds: mean ± std (min – max)")
    for key, label in [
        ("fitness", "fitness"),
        ("energy_gwh", "energy GWh/yr"),
        ("wake_loss_pct", "wake loss %"),
        ("cable_km", "cable km"),
    ]:
        v = np.array([r[key] for r in rows])
        sd = v.std(ddof=1) if len(v) > 1 else 0.0
        print(
            f"  {label:<14} {v.mean():8.2f} ± {sd:5.2f}   ({v.min():.2f} – {v.max():.2f})"
        )

    real = st.load_real_layout()
    if real is not None:
        e_real = aep(real) / 1e6
        e = np.array([r["energy_gwh"] for r in rows])
        print(
            f"\nreal 2009 layout: {e_real:.1f} GWh/yr, wake loss {wake_loss(real):.1%}, "
            f"cable {st.cable_length(real) / 1000:.1f} km"
        )
        print(
            f"energy gain vs real: {100 * (e.mean() / e_real - 1):+.1f}% on average "
            f"({100 * (e.min() / e_real - 1):+.1f}% to {100 * (e.max() / e_real - 1):+.1f}%)"
        )

    # save table
    out_csv = root / f"{args.mutation}_seeds_summary.csv"
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    # convergence plot with spread across seeds
    import matplotlib.pyplot as plt

    n = min(len(c[0]) for c in curves)
    x = curves[0][0][:n]
    B = np.array([c[1][:n] for c in curves])
    M = np.array([c[2][:n] for c in curves])
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    ax.fill_between(
        x,
        B.min(0),
        B.max(0),
        alpha=0.25,
        color="C0",
        label="best, min–max across seeds",
    )
    ax.plot(x, B.mean(0), color="C0", label=f"best, mean of {len(rows)} seeds")
    ax.plot(x, M.mean(0), color="C1", label="population mean, mean of seeds")
    ax.set_xlabel("fitness evaluations")
    ax.set_ylabel("fitness (GWh/yr equivalent)")
    ax.set_title(f"Convergence across {len(rows)} seeds")
    ax.legend()
    out_png = root / f"{args.mutation}_seeds_convergence.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    print(f"\nsaved {out_csv}\nsaved {out_png}")


if __name__ == "__main__":
    main()
