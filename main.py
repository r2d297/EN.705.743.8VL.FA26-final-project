"""Post-training quantization of a from-scratch GPT: run every experiment.

    python main.py                  the study: data, (training if needed), E1-E5, figures
    python main.py --with-e6        the same plus E6, the optional pretrained GPT-2 extension
    python main.py --only e1 e2     a subset of the experiments (their rows replace the old ones)
    python main.py --skip e5        leave experiments out
    python main.py --quick          a few-minute end-to-end smoke test (throw-away models)
    python main.py --retrain        retrain the FP32 models instead of using checkpoints/
    python main.py --figures-only   redraw the figures from the existing results/results.csv

Steps:
  1. data.prepare_booksum()   download BookSum, tokenize it with our BPE tokenizer (cached)
  2. train.train_model()      only for model sizes that have no checkpoint in checkpoints/
  3. experiments.EXPERIMENTS  each returns result rows; all rows go to results/results.csv
  4. plots.make_all()         figures in results/figures/

Seeds are fixed everywhere (training, calibration subset, random channel draws, sampling,
bootstrap), so a rerun on the same machine reproduces the tables. Timings and the last digits
of the perplexities depend on the hardware (CPU vs Apple MPS vs CUDA arithmetic).
"""

import argparse
import csv
import os
import time

import torch

import data
import train
from experiments import BASELINE, EXPERIMENTS, FIELDS, Context

ROOT = os.path.dirname(os.path.abspath(__file__))

# E1-E4 share one FP32 baseline and E5 repeats the sweep on three model sizes: these five are
# the study and run by default. E6 (pretrained GPT-2 on other data, with another tokenizer) is
# an optional extension and only runs when asked for with --with-e6 or --only e6.
OPTIONAL_EXPERIMENTS = ("e6",)


def select_experiments(only, skip, with_e6):
    """Names of the experiments to run, in their fixed order e1 ... e6.

    param only    : names given with --only, or None to take the default set
    param skip    : names given with --skip
    param with_e6 : True adds the optional experiments to the default set
    """
    if only:
        chosen = only
    else:
        chosen = [name for name in EXPERIMENTS if with_e6 or name not in OPTIONAL_EXPERIMENTS]
    # iterate over EXPERIMENTS, not over `chosen`, so the order never depends on the command line
    return [name for name in EXPERIMENTS if name in chosen and name not in skip]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", nargs="+", choices=list(EXPERIMENTS), metavar="EXP",
                        help="run only these experiments (e1 ... e6)")
    parser.add_argument("--skip", nargs="+", choices=list(EXPERIMENTS), default=[], metavar="EXP",
                        help="experiments to leave out")
    parser.add_argument("--with-e6", action="store_true",
                        help="also run E6, the optional pretrained GPT-2 extension (downloads GPT-2 "
                             "and WikiText-2; about 12 more minutes)")
    parser.add_argument("--device", default=None, help="cpu, mps or cuda (default: best available)")
    parser.add_argument("--quick", action="store_true",
                        help="smoke test: trains tiny throw-away models and evaluates a slice of "
                             "the test set; everything is written to results_quick/")
    parser.add_argument("--retrain", action="store_true", help="retrain the FP32 models from scratch")
    parser.add_argument("--figures-only", action="store_true", help="only redraw the figures")
    return parser.parse_args()


def ensure_checkpoints(sizes, device, retrain=False, quick=False):
    """Train every requested model size that has no checkpoint yet (or all, with --retrain)."""
    for size in sizes:
        if retrain or not os.path.exists(train.checkpoint_path(size)):
            recipe = dict(token_budget=2_000_000, eval_every=40) if quick else None
            train.train_model(size, device, recipe)


def write_results(rows, path, replaced_experiments):
    """Write rows to the results CSV, keeping rows of experiments that were not rerun."""
    kept = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            kept = [r for r in csv.DictReader(f) if r["experiment"] not in replaced_experiments]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, restval="")
        writer.writeheader()
        writer.writerows(sorted(kept + rows, key=lambda r: r["experiment"]))   # stable: keeps run order
    print(f"wrote {len(kept) + len(rows)} rows to {path}")


def main():
    args = parse_args()
    out_dir = os.path.join(ROOT, "results_quick" if args.quick else "results")
    os.makedirs(out_dir, exist_ok=True)
    results_csv = os.path.join(out_dir, "results.csv")

    if args.quick:      # throw-away models live next to the throw-away results
        train.set_output_dirs(os.path.join(out_dir, "checkpoints"), os.path.join(out_dir, "training"))

    if not args.figures_only:
        device = torch.device(args.device) if args.device else train.pick_device()
        selected = select_experiments(args.only, args.skip, args.with_e6)
        print(f"device: {device}; torch {torch.__version__}; experiments: {' '.join(selected)}")

        data.prepare_booksum()
        sizes = list(train.MODEL_SIZES) if "e5" in selected else [BASELINE]
        ensure_checkpoints(sizes, device, args.retrain, args.quick)

        ctx = Context(device, out_dir, quick=args.quick)
        rows = []
        for name in selected:
            t0 = time.time()
            print(f"\n=== {name.upper()}: {EXPERIMENTS[name].__doc__.strip().splitlines()[0]}")
            rows += EXPERIMENTS[name](ctx)
            print(f"=== {name.upper()} finished in {time.time() - t0:.0f}s")
        write_results(rows, results_csv, {name.upper() for name in selected})

    import plots                                   # imported late: needs matplotlib only here
    plots.make_all(out_dir)


if __name__ == "__main__":
    main()
