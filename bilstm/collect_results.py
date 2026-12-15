"""Collect run results from out/ into a comparison table for the paper.

Usage:  python bilstm/collect_results.py       # table to stdout + CSV
        python bilstm/collect_results.py --csv out/sweep_results.csv

Anchors to the repository's out/ via this file's own location, so it runs from
any working directory. Reads each run directory's final.json (scalars, config)
and stats.jsonl (per-epoch history). Rows are sorted by test Jaccard. Runs
without final.json are listed as incomplete (crashed/interrupted); the "diffs"
column shows which flags differ from the scripted defaults
(b64 hidden128 drop0.3 lr1e-3).
"""

import argparse
import json
import os
from collections import Counter

# <repo>/bilstm/collect_results.py -> <repo>
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(PROJECT_ROOT, "out")
DEFAULTS = {"seed": 31415, "batch_size": 64, "hidden": 128,
            "dropout": 0.3, "lr": 0.001, "epochs": 40}
# seed is the sampling factor by design in a multi-seed sweep, so it isn't a
# "diff from defaults" worth flagging — it's a column of its own.
DIFF_NAMES = {"batch_size": "b", "hidden": "hidden",
              "dropout": "drop", "lr": "lr"}
DIFF_KEYS = ("batch_size", "hidden", "dropout", "lr")


def load_run(d):
    final_path = os.path.join(d, "final.json")
    stats_path = os.path.join(d, "stats.jsonl")
    run = {"dir": os.path.basename(d)}
    if os.path.exists(final_path):
        with open(final_path) as f:
            final = json.load(f)
        run.update(final)
        run["complete"] = True
        # The chosen operating point lives in the winning epoch's stats line,
        # not in final.json (best_val holds only the evaluate() triple).
        with open(stats_path) as f:
            history = [json.loads(line) for line in f]
        best_epoch = final.get("best_epoch", 0)
        best_line = next((r for r in history if r.get("epoch") == best_epoch), None)
        run["best_record"] = best_line or {}
    else:
        run["complete"] = False
        run["best_record"] = {}
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            run["epochs_run"] = sum(1 for _ in f)
    else:
        run["epochs_run"] = 0
    return run


def diffs(config):
    return ", ".join(f"{DIFF_NAMES[k]}={config[k]:g}" if isinstance(config[k], float)
                     else f"{DIFF_NAMES[k]}={config[k]}"
                     for k in DIFF_KEYS
                     if config.get(k) != DEFAULTS.get(k)) or "defaults"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", default=os.path.join(OUT_DIR, "sweep_results.csv"))
    args = parser.parse_args()

    runs = [load_run(os.path.join(OUT_DIR, d))
            for d in sorted(os.listdir(OUT_DIR)) if os.path.isdir(os.path.join(OUT_DIR, d))]
    done = [r for r in runs if r["complete"]]
    done.sort(key=lambda r: r["test"]["jaccard"], reverse=True)

    print(f"{'seed':>7}{'b':>4}{'hidden':>7}{'drop':>6}{'lr':>7}"
          f"{'testJ':>7}{'microF1':>8}{'macroF1':>8}"
          f"{'valJ':>7}{'tau*':>5}{'ep':>4}  {'flags (diffs from defaults)'}")
    for r in done:
        c = r["config"]
        print(f"{c['seed']:>7}{c['batch_size']:>4}{c['hidden']:>7}{c['dropout']:>6.2f}"
              f"{c['lr']:>7.0e}{r['test']['jaccard']:>7.4f}{r['test']['micro_f1']:>8.4f}"
              f"{r['test']['macro_f1']:>8.4f}{r['best_val']['jaccard']:>7.4f}"
              f"{r['best_record'].get('validation_jaccard_best_threshold', 0):>5.2f}"
              f"{r['best_epoch']:>4}  {diffs(r['config'])}")
    print(f"\n{len(done)} complete, {len(runs) - len(done)} incomplete")

    incomplete = [r for r in runs if not r["complete"]]
    if incomplete:
        print("\nIncomplete (no final.json):")
        for r in incomplete:
            print(f"  {r['dir']}  ({r['epochs_run']} epochs recorded)")

    with open(args.csv, "w") as f:
        f.write("seed,batch_size,hidden,dropout,lr,"
                "test_jaccard,test_micro_f1,test_macro_f1,"
                "val_jaccard,val_tau,best_epoch,epochs_run,dir\n")
        for r in done:
            c = r["config"]
            f.write(f"{c['seed']},{c['batch_size']},{c['hidden']},"
                    f"{c['dropout']},{c['lr']},"
                    f"{r['test']['jaccard']:.4f},"
                    f"{r['test']['micro_f1']:.4f},{r['test']['macro_f1']:.4f},"
                    f"{r['best_val']['jaccard']:.4f},"
                    f"{r['best_record'].get('validation_jaccard_best_threshold', 0):.4f},"
                    f"{r['best_epoch']},{r['epochs_run']},"
                    f"{r['dir']}\n")
    print(f"CSV: {args.csv}")


if __name__ == "__main__":
    main()
