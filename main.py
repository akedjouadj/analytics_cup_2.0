"""End to end: download the open data, build the phase table, score every metric against the baseline.

    python main.py            # all 20 matches (downloads ~1.8 GB once, then ~5 min)
    python main.py --quick    # 3 matches, to check the pipeline
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import pandas as pd  # noqa: E402

from pressbench.data import MATCH_IDS  # noqa: E402
from pressbench.evaluate import PRIMARY, ROBUSTNESS, figure, leaderboard, markdown_table  # noqa: E402
from pressbench.features import build  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="3 matches only")
    ap.add_argument("--replicates", type=int, default=1000)
    ap.add_argument("--rebuild", action="store_true", help="recompute the phase table")
    args = ap.parse_args()

    out = Path("results_quick" if args.quick else "results")
    out.mkdir(exist_ok=True)
    table = out / "phases.csv.gz"
    t0 = time.time()
    if table.exists() and not args.rebuild:
        df = pd.read_csv(table)
    else:
        df = build(MATCH_IDS[:3] if args.quick else MATCH_IDS)
        df.to_csv(table, index=False)
    print(f"{len(df)} phases, {df.match_id.nunique()} matches, shot rate {df[PRIMARY].mean():.3f}")

    board = leaderboard(df, PRIMARY, replicates=args.replicates)
    board.to_csv(out / "leaderboard.csv", index=False)
    (out / "leaderboard.md").write_text(markdown_table(board), encoding="utf-8")
    figure(board, str(out / "figure.png"),
           f"{len(df):,} opponent phases, {df.match_id.nunique()} matches · 95% intervals, matches resampled")

    rob = []
    for y in ROBUSTNESS:
        b = leaderboard(df, y, replicates=max(args.replicates // 5, 50))
        rob.append(b[["target", "name", "label", "d", "d_lo", "d_hi", "skill_loc", "d_beyond_loc"]])
    pd.concat(rob).to_csv(out / "robustness.csv", index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(board[["name", "label", "n", "d", "d_lo", "d_hi", "skill_b0", "skill_loc", "skill_loc_lo",
                     "skill_loc_hi", "d_beyond_loc", "d_beyond_loc_lo", "d_beyond_loc_hi", "rho_with_b0"]]
              .round(3).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s -> {out}/")
