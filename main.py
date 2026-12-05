"""Post-training quantization of a from-scratch GPT: run every experiment.

    python main.py                  the study: data, (training if needed), E1-E5, figures
    python main.py --with-e6        the same plus E6, the optional pretrained GPT-2 extension
    python main.py --only e1 e2     a subset of the experiments (their rows replace the old ones)
    python main.py --skip e5        leave experiments out
    python main.py --quick          a short end-to-end smoke test (briefly trained throw-away
                                    models, everything written to results_quick/)
    python main.py --retrain        retrain the FP32 models instead of using checkpoints/
                                    (replaces the checkpoints; see "Retraining" below)
    python main.py --figures-only   redraw the figures from the existing results/results.csv
    python main.py --device cpu     force a device (default: CUDA, then Apple MPS, then CPU)

Steps:
  1. data.prepare_booksum()   download BookSum, tokenize it with our BPE tokenizer (cached)
  2. train.train_model()      for the model sizes the chosen experiments need (all three for
                              E5, the baseline for E1-E4, none for E6) that have no checkpoint
                              in checkpoints/ yet
  3. experiments.EXPERIMENTS  each returns result rows; all rows go to results/results.csv
  4. plots.make_all()         figures in results/figures/ and tables in results/summary.md

This file only orchestrates. It holds no model, quantizer or metric code: the experiments are
defined in experiments.py, the metrics in evaluate.py, the quantizer in quant/ and the FP32
model in gpt/. What it adds is the order of the steps, the choice of experiments and of the
models they need, and the bookkeeping of the results file (a partial rerun replaces only the
rows of the experiments that were run again).

The study is post-training quantization, so training (step 2) is a prerequisite and not part
of an experiment: the experiments load FP32 checkpoints and none of them trains or fine-tunes.

Seeds are fixed everywhere (training, calibration subset, random channel draws, sampling,
bootstrap), so a rerun from the same checkpoints on the same machine reproduces the quality
and storage columns. Timings vary from run to run, and the last digits of the perplexities
depend on the hardware (CPU vs Apple MPS vs CUDA arithmetic).

Retraining. The fixed seed does not make training repeatable bit for bit on the devices we
used: on Apple MPS, and on the CPU with PyTorch's default thread count, two trainings of one
model with the same code and seed end in slightly different weights, so a retrained model
has other numbers than the tables made from the previous one. Result rows are therefore tied
to the checkpoint they were measured on, and a run must not train a model while it keeps rows
of that model from an earlier run. check_training_keeps_results_valid() refuses such a run
before anything is trained or overwritten. check_same_baseline() then compares the kept rows
with the models that are actually loaded; it runs after any training, so it can still stop a
run in which a missing model was trained first (for example a partial rerun on another
device). The checkpoints are then newer than results.csv, as after an interrupted --retrain
or after `python train.py <size>`, and a full `python main.py` makes the two consistent again.
"""

import argparse
import csv
import os
import time

import torch

import data
import train
from experiments import BASELINE, EXPERIMENTS, FIELDS, Context

# directory of this file: results are written next to the code, whatever the working directory
ROOT = os.path.dirname(os.path.abspath(__file__))

# E1-E4 share one FP32 baseline and E5 repeats the sweep on three model sizes: these five are
# the study and run by default. E6 (pretrained GPT-2 on other data, with another tokenizer) is
# an optional extension and only runs when asked for with --with-e6 or --only e6.
OPTIONAL_EXPERIMENTS = ("e6",)


def select_experiments(only, skip, with_e6):
    """Names of the experiments to run, in their fixed order e1 ... e6.

    param only    : names given with --only, or None to take the default set
    param skip    : names given with --skip
    param with_e6 : True adds the optional experiments to the default set. It has no effect
                    when `only` is given, because --only already names exactly what to run.
    returns a list of keys of experiments.EXPERIMENTS ("e1" ... "e6"). A name given to both
    --only and --skip is left out.
    """
    if only:
        chosen = only
    else:
        chosen = [name for name in EXPERIMENTS if with_e6 or name not in OPTIONAL_EXPERIMENTS]
    # iterate over EXPERIMENTS, not over `chosen`, so the order never depends on the command line
    return [name for name in EXPERIMENTS if name in chosen and name not in skip]


def parse_args():
    """Define and parse the command line (the module docstring lists typical calls).

    returns an argparse.Namespace with the attributes only, skip, with_e6, device, quick,
    retrain and figures_only
    """
    # the first line of the module docstring doubles as the description shown by --help
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    # The valid names are the keys of the EXPERIMENTS registry, so argparse rejects a mistyped
    # experiment before any data is loaded or any model is trained.
    parser.add_argument("--only", nargs="+", choices=list(EXPERIMENTS), metavar="EXP",
                        help="run only these experiments (e1 ... e6)")
    parser.add_argument("--skip", nargs="+", choices=list(EXPERIMENTS), default=[], metavar="EXP",
                        help="experiments to leave out")
    parser.add_argument("--with-e6", action="store_true",
                        help="also run E6, the optional pretrained GPT-2 extension (downloads GPT-2 "
                             "and WikiText-2)")
    parser.add_argument("--device", default=None, help="cpu, mps or cuda (default: best available)")
    parser.add_argument("--quick", action="store_true",
                        help="smoke test: briefly trains throw-away models and evaluates a slice of "
                             "the test set; everything is written to results_quick/")
    parser.add_argument("--retrain", action="store_true",
                        help="retrain the FP32 models from scratch; this replaces the checkpoints, so every "
                             "experiment with rows of a retrained model has to be rerun in the same run")
    parser.add_argument("--figures-only", action="store_true", help="only redraw the figures")
    return parser.parse_args()


def sizes_to_train(sizes, retrain=False):
    """The requested model sizes that this run will train.

    param sizes   : keys of train.MODEL_SIZES ("small", "medium", "large") that the chosen
                    experiments need; may be empty
    param retrain : True for --retrain

    returns the sizes without a checkpoint file, or all of `sizes` with --retrain, in the
    order given. checkpoint_path() follows train.set_output_dirs(), so with --quick this looks
    in results_quick/checkpoints/ and never at the real checkpoints.
    """
    return [size for size in sizes if retrain or not os.path.exists(train.checkpoint_path(size))]


def check_training_keeps_results_valid(path, to_train, replaced_experiments, command="python main.py"):
    """Stop before a model is trained whose result rows this run keeps.

    Training is in general not repeatable bit for bit, so a newly trained model is another
    model than the one the existing rows were measured on. A run that trains a model and reruns only
    some of the experiments would leave the other rows describing a checkpoint that no longer
    exists: results.csv, the tables and the figures would mix two models. The decision is
    made from the rows that would actually be kept, not from the command line: with no
    results file, or when every row of the models to be trained is rerun in this run, there
    is nothing to protect and training may go ahead.

    This is called before data preparation and before train.train_model(), so a refused run
    has changed no file.

    param path                 : the existing results.csv, if any
    param to_train             : model sizes this run would train (sizes_to_train())
    param replaced_experiments : labels ("E1" ...) of the experiments about to be rerun
    param command              : the command of a full run in the mode of this run, used in the
                                 advice of the message: "python main.py", or with --quick
                                 appended for a smoke test, so that following the advice of a
                                 refused smoke test cannot retrain the real models
    """
    if not to_train or not os.path.exists(path):
        return
    with open(path, newline="") as f:
        kept = [r for r in csv.DictReader(f) if r["experiment"] not in replaced_experiments]
    for size in to_train:
        stale = sorted({r["experiment"] for r in kept if r["model"] == size})
        if not stale:
            continue
        if os.path.exists(train.checkpoint_path(size)):       # trained because of --retrain
            way_out = ("Leave out --retrain to rerun the selected experiments on the existing "
                       "checkpoint, or run every experiment again together with the training: "
                       f"`{command} --retrain`.")
        else:                                                 # trained because the file is missing
            way_out = (f"Put {train.checkpoint_path(size)} back, or run every experiment on the "
                       f"newly trained model: `{command}`.")
        raise SystemExit(
            f"This run would train the FP32 '{size}' model, but {path} holds rows of "
            f"{', '.join(stale)} that were measured on the previous '{size}' model and are not "
            "rerun now. A newly trained model differs from the previous one (training is in "
            "general not repeatable bit for bit), so those rows would describe a model that no longer "
            f"exists. Nothing was trained or overwritten. {way_out}")


def ensure_checkpoints(sizes, device, retrain=False, quick=False):
    """Train every requested model size that has no checkpoint yet (or all, with --retrain).

    param sizes   : keys of train.MODEL_SIZES ("small", "medium", "large"); may be empty
    param device  : torch device to train on
    param retrain : True trains every requested size again, even if its checkpoint exists
    param quick   : True trains with a much smaller token budget (smoke test). Validation then
                    runs every 40 steps instead of the recipe's 250, so that the short run still
                    reaches several validation passes, which is where checkpoints are saved.
                    All other settings of train.RECIPE are unchanged.

    train_model() replaces checkpoints/gpt_<size>.pt and the training log of that size when a
    training is complete. main() calls check_training_keeps_results_valid() first.
    """
    for size in sizes_to_train(sizes, retrain):
        # the dict overrides two entries of train.RECIPE; None means the recipe as it is
        recipe = dict(token_budget=2_000_000, eval_every=40) if quick else None
        train.train_model(size, device, recipe)


def write_results(rows, path, replaced_experiments):
    """Write rows to the results CSV, keeping rows of experiments that were not rerun.

    The file is rewritten as a whole: old rows of the experiments that were just run are
    dropped and the new rows take their place, so the file never holds two generations of the
    same experiment. plots.load_results() reads the file back for the figures and the summary
    tables.

    param rows                 : result rows (dicts) of the experiments run now. A row may omit
                                 the columns that do not apply to it.
    param path                 : the CSV file, results.csv in the output directory
    param replaced_experiments : set of labels as stored in the "experiment" column ("E1" ...
                                 "E6") whose existing rows are to be replaced
    """
    kept = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            # rows read back are dicts of strings; they are written out again unchanged
            kept = [r for r in csv.DictReader(f) if r["experiment"] not in replaced_experiments]
    # written to a temporary file that replaces the old one only when it is complete: an
    # error while writing must not destroy the results that are already there
    with open(path + ".tmp", "w", newline="") as f:
        # FIELDS fixes the column order. restval fills the columns a row does not have, e.g.
        # the speed and memory columns of an experiment that measures quality only.
        writer = csv.DictWriter(f, fieldnames=FIELDS, restval="")
        writer.writeheader()
        # sorted() is stable: inside one experiment the rows stay in the order they were run
        writer.writerows(sorted(kept + rows, key=lambda r: r["experiment"]))
    os.replace(path + ".tmp", path)
    print(f"wrote {len(kept) + len(rows)} rows to {path}")


def check_same_baseline(ctx, path, replaced_experiments, command="python main.py"):
    """Stop before a partial rerun mixes two FP32 baselines in one results file.

    --only reruns some experiments and keeps the rows of the others. That is only sound if
    the kept rows were measured against the same FP32 model, on the same windows and the same
    device as the rows about to be added. Every row records the FP32 perplexity it was
    compared with (ppl_fp32) and its number of scored tokens, so the kept rows can be checked
    against the FP32 model that is loaded now. A full run replaces every row and has nothing
    to check.

    param ctx                  : the Context of this run (FP32 models, test rows, device)
    param path                 : the existing results.csv, if any
    param replaced_experiments : labels ("E1" ...) of the experiments about to be rerun
    param command              : the command of a full run in the mode of this run (see
                                 check_training_keeps_results_valid)
    """
    if not os.path.exists(path):
        return
    with open(path, newline="") as f:
        kept = [r for r in csv.DictReader(f) if r["experiment"] not in replaced_experiments]
    # Rows of one model that were measured together carry identical FP32 numbers, so one row
    # per distinct (model, FP32 perplexity, token count) is enough; every distinct combination
    # among the kept rows has to match the model loaded now.
    reference = {(r["model"], r["ppl_fp32"], r["eval_tokens"]): r
                 for r in kept if r["model"] in train.MODEL_SIZES}
    for (model, _, _), row in reference.items():
        if not os.path.exists(train.checkpoint_path(model)):
            continue                       # this run does not use the model, nothing to compare
        now = ctx.fp32_eval(model)
        same_ppl = abs(float(row["ppl_fp32"]) / now["ppl"] - 1) < 1e-9
        if not same_ppl or int(float(row["eval_tokens"])) != now["tokens"]:
            raise SystemExit(
                f"{path} holds {row['experiment']} rows measured against another FP32 '{model}' "
                f"model, test set or device (FP32 perplexity {float(row['ppl_fp32']):.6f} on "
                f"{row['eval_tokens']} tokens there, {now['ppl']:.6f} on {now['tokens']} tokens "
                f"now). Rerun all experiments with `{command}`, or delete the file, so that "
                "every row uses the same baseline.")


def main():
    """Run the pipeline of the module docstring: data, checkpoints, experiments, CSV, figures.

    With --figures-only everything before the figures is skipped: the figures and the summary
    tables are redrawn from the results.csv that is already on disk.
    """
    args = parse_args()
    # a smoke test gets its own output directory, so it can never overwrite the real results
    out_dir = os.path.join(ROOT, "results_quick" if args.quick else "results")
    os.makedirs(out_dir, exist_ok=True)
    results_csv = os.path.join(out_dir, "results.csv")

    if args.quick:      # throw-away models live next to the throw-away results
        train.set_output_dirs(os.path.join(out_dir, "checkpoints"), os.path.join(out_dir, "training"))

    if not args.figures_only:
        # One device for training and for every quality number of the run: an explicit --device,
        # otherwise the best one available. Generation speed is measured on this device and on
        # the CPU, peak memory on the CPU only (experiments.runtime_fields).
        device = torch.device(args.device) if args.device else train.pick_device()
        selected = select_experiments(args.only, args.skip, args.with_e6)
        # the registry keys are lower case ("e1"), the labels in the CSV upper case ("E1")
        replaced = {name.upper() for name in selected}
        print(f"device: {device}; torch {torch.__version__}; experiments: {' '.join(selected)}")

        # E5 compares all three model sizes; E1-E4 need only their common baseline; E6 uses the
        # pretrained GPT-2 and none of our checkpoints
        if "e5" in selected:
            sizes = list(train.MODEL_SIZES)
        elif any(name not in OPTIONAL_EXPERIMENTS for name in selected):
            sizes = [BASELINE]
        else:
            sizes = []
        # First of all, before any file is written: a run that would train a model while
        # keeping result rows of that model is refused.
        full_run = "python main.py --quick" if args.quick else "python main.py"
        check_training_keeps_results_valid(results_csv, sizes_to_train(sizes, args.retrain), replaced, full_run)

        # returns at once when data/ was already built with the same settings
        data.prepare_booksum()
        ensure_checkpoints(sizes, device, args.retrain, args.quick)

        # The context loads the held-out and calibration rows once and caches each FP32 model
        # and its FP32 evaluation, so all experiments compare against the same reference.
        ctx = Context(device, out_dir, quick=args.quick)
        # Second check, on the models that are loaded now: kept rows must have been measured
        # against the same FP32 model, test set and device. It runs before any experiment, so
        # no finished experiment is thrown away.
        check_same_baseline(ctx, results_csv, replaced, full_run)
        rows = []
        for name in selected:
            t0 = time.time()
            # the title is the first docstring line of the experiment function
            print(f"\n=== {name.upper()}: {EXPERIMENTS[name].__doc__.strip().splitlines()[0]}")
            rows += EXPERIMENTS[name](ctx)
            print(f"=== {name.upper()} finished in {time.time() - t0:.0f}s")
        write_results(rows, results_csv, replaced)

    # The figures are always drawn from the CSV on disk, not from `rows`, so a full run and a
    # later --figures-only run produce them from the same data.
    import plots                                   # imported late: matplotlib is needed only here
    plots.make_all(out_dir)


if __name__ == "__main__":
    main()
