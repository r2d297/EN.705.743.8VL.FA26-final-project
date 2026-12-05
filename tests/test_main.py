"""Unit tests of the bookkeeping in main.py that ties result rows to the model they describe.

Run from the project root:   python -m pytest tests -q

Training is in general not repeatable bit for bit, so a retrained model is another model
than the one the rows in results.csv were measured on. main.py must therefore never train a model while it
keeps rows of that model from an earlier run. These tests check that decision:

    which models a run would train (missing checkpoint, or --retrain)
    the run is refused when a row that is kept belongs to such a model, and allowed when
    there is no results file or every such row is rerun
    the refusal comes before data preparation and before training, so no file is changed

No dataset, checkpoint or training is needed: the results file is a small CSV written by the
test, and train.train_model() and data.prepare_booksum() are replaced by recorders.
"""

import csv
import os
import sys

import pytest

# make the project root importable when pytest is started from another directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import data
import main
import train


def write_csv(path, rows):
    """Write a results file that holds only the two columns the check reads.

    param path : the file to write
    param rows : list of (experiment label, model name), e.g. ("E2", "medium")
    """
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["experiment", "model"])
        writer.writeheader()
        writer.writerows(dict(experiment=e, model=m) for e, m in rows)


# the rows of a finished study, reduced to (experiment, model): E1-E4 on the baseline, E5 on
# all three sizes, and the optional E6 on GPT-2
STUDY = [("E1", "medium"), ("E2", "medium"), ("E3", "medium"), ("E4", "medium"),
         ("E5", "small"), ("E5", "medium"), ("E5", "large"), ("E6", "gpt2-small")]


@pytest.fixture
def checkpoint_dir(tmp_path, monkeypatch):
    """An empty directory that train.checkpoint_path() points to for the length of one test."""
    directory = tmp_path / "checkpoints"
    directory.mkdir()
    monkeypatch.setattr(train, "CHECKPOINT_DIR", str(directory))
    monkeypatch.setattr(train, "TRAIN_LOG_DIR", str(tmp_path / "training"))
    return directory


def test_sizes_to_train_are_the_missing_ones_or_all_with_retrain(checkpoint_dir):
    """Without --retrain only a size without a checkpoint file is trained; with it, every
    requested size is, in the order given."""
    (checkpoint_dir / "gpt_medium.pt").write_bytes(b"")
    assert main.sizes_to_train(["small", "medium", "large"]) == ["small", "large"]
    assert main.sizes_to_train(["medium"]) == []
    assert main.sizes_to_train(["small", "medium", "large"], retrain=True) == ["small", "medium", "large"]
    assert main.sizes_to_train([], retrain=True) == []


def test_training_is_refused_when_kept_rows_belong_to_the_model(tmp_path, checkpoint_dir):
    """Retraining the baseline while keeping any row measured on it is refused, and the
    message names the experiments whose rows would go stale.

    `--retrain --only e1` reruns E1 only: the rows of E2, E3, E4 and the medium row of E5
    would then describe the previous checkpoint.
    """
    path = str(tmp_path / "results.csv")
    write_csv(path, STUDY)
    (checkpoint_dir / "gpt_medium.pt").write_bytes(b"")
    with pytest.raises(SystemExit) as stop:
        main.check_training_keeps_results_valid(path, ["medium"], {"E1"})
    message = str(stop.value)
    assert "'medium'" in message and "E2, E3, E4, E5" in message
    assert "E1," not in message and "E6" not in message      # rerun now / another model
    assert "`python main.py --retrain`" in message           # the checkpoint exists: advice for --retrain


def test_every_model_to_be_trained_is_checked_not_only_the_first(tmp_path, checkpoint_dir):
    """`--retrain --only e5` trains small, medium and large. The rows of small are all rerun,
    but E1-E4 keep rows of medium: the run is refused, although the first size is clean."""
    path = str(tmp_path / "results.csv")
    write_csv(path, STUDY)
    for size in ("small", "medium", "large"):
        (checkpoint_dir / f"gpt_{size}.pt").write_bytes(b"")
    with pytest.raises(SystemExit) as stop:
        main.check_training_keeps_results_valid(path, ["small", "medium", "large"], {"E5"})
    assert "'medium'" in str(stop.value) and "E1, E2, E3, E4" in str(stop.value)


def test_the_advice_names_the_command_of_the_same_mode(tmp_path, checkpoint_dir):
    """The message of a refused smoke test advises `python main.py --quick ...`. Advice without
    --quick, followed literally, would retrain the real models and replace their checkpoints."""
    path = str(tmp_path / "results.csv")
    write_csv(path, STUDY)
    (checkpoint_dir / "gpt_medium.pt").write_bytes(b"")
    with pytest.raises(SystemExit) as stop:
        main.check_training_keeps_results_valid(path, ["medium"], {"E1"}, "python main.py --quick")
    assert "`python main.py --quick --retrain`" in str(stop.value)
    with pytest.raises(SystemExit) as stop:                    # checkpoint missing
        main.check_training_keeps_results_valid(path, ["small"], {"E1"}, "python main.py --quick")
    assert "`python main.py --quick`" in str(stop.value)


def test_a_missing_checkpoint_is_refused_with_its_own_advice(tmp_path, checkpoint_dir):
    """The same refusal when the model would be trained because its file is missing; the
    advice then is to put the file back or to run the whole study, not to drop --retrain."""
    path = str(tmp_path / "results.csv")
    write_csv(path, STUDY)
    with pytest.raises(SystemExit) as stop:
        main.check_training_keeps_results_valid(path, ["small"], {"E1", "E2"})
    message = str(stop.value)
    assert "'small'" in message and "E5" in message
    assert "gpt_small.pt" in message and "--retrain" not in message


def test_training_is_allowed_when_no_kept_row_belongs_to_the_model(tmp_path, checkpoint_dir):
    """The decision follows the rows that are really kept, not the command line.

    Allowed: no results file (first run); nothing to train; every row of the model is rerun
    (a full run, also when rows of the optional E6 stay, which belong to GPT-2); the kept rows
    belong only to other models (E5 trains a missing small model while the E1-E4 rows of the
    baseline stay, provided E5 itself is rerun).
    """
    path = str(tmp_path / "results.csv")
    main.check_training_keeps_results_valid(path, ["medium"], {"E1"})                 # no file yet
    write_csv(path, STUDY)
    main.check_training_keeps_results_valid(path, [], {"E1"})                         # nothing to train
    main.check_training_keeps_results_valid(path, ["small", "medium", "large"],
                                            {"E1", "E2", "E3", "E4", "E5"})           # full run, E6 kept
    main.check_training_keeps_results_valid(path, ["small"], {"E5"})                  # other models kept
    write_csv(path, [("E1", "medium")])
    main.check_training_keeps_results_valid(path, ["medium"], {"E1"})                 # only rerun rows


class TrainingReached(Exception):
    """Raised by the stand-in for train.train_model(): the run got as far as training."""


class ContextReached(Exception):
    """Raised by the stand-in for main.Context: the run got past data preparation and training
    and was about to load the models for the experiments."""


@pytest.fixture
def recorded_run(tmp_path, checkpoint_dir, monkeypatch):
    """Point main.py at an empty project directory and record what a run touches.

    returns (results_csv, calls): the path main() will use for results.csv, and a list that
    receives "data" when data.prepare_booksum() is called and ("train", size) when
    train.train_model() is. The stand-in for train_model() raises TrainingReached, which ends
    the run where a real one would start to train.
    """
    calls = []
    monkeypatch.setattr(main, "ROOT", str(tmp_path))
    monkeypatch.setattr(data, "prepare_booksum", lambda: calls.append("data"))

    def fake_train(size, device, recipe=None):
        calls.append(("train", size))
        raise TrainingReached(size)

    def fake_context(*args, **kwargs):
        raise ContextReached()

    monkeypatch.setattr(train, "train_model", fake_train)
    monkeypatch.setattr(main, "Context", fake_context)
    os.makedirs(tmp_path / "results")
    return str(tmp_path / "results" / "results.csv"), calls


@pytest.mark.parametrize("only", ["e1", "e5"])
def test_main_refuses_a_partial_retrain_before_anything_is_touched(recorded_run, checkpoint_dir, monkeypatch, only):
    """`main.py --retrain --only e1` on a finished study stops before data preparation and
    before training: nothing was called, and the results file and the checkpoints are unchanged.

    `--only e5` is the case with several models: small, medium and large would be trained,
    the rows of small are all rerun, and the run is refused because of medium (E1-E4 keep its
    rows). A check that looked at the first model only would let it through.
    """
    results_csv, calls = recorded_run
    write_csv(results_csv, STUDY)
    for size in ("small", "medium", "large"):
        (checkpoint_dir / f"gpt_{size}.pt").write_bytes(b"the committed model")
    before = open(results_csv).read()
    monkeypatch.setattr(sys, "argv", ["main.py", "--retrain", "--only", only, "--device", "cpu"])
    with pytest.raises(SystemExit) as stop:
        main.main()
    assert "would train the FP32 'medium' model" in str(stop.value)
    assert calls == []
    assert open(results_csv).read() == before
    assert all((checkpoint_dir / f"gpt_{size}.pt").read_bytes() == b"the committed model"
               for size in ("small", "medium", "large"))


@pytest.mark.parametrize("existing_rows", [None, [("E1", "medium")], [("E6", "gpt2-small")]])
def test_main_lets_a_retrain_through_when_no_kept_row_is_affected(recorded_run, monkeypatch, existing_rows):
    """The same command is allowed on a first run (no results file), when the file holds only
    rows that this run replaces, and when the kept rows belong to another model: the run
    then prepares the data and reaches the training of the baseline."""
    results_csv, calls = recorded_run
    if existing_rows is not None:
        write_csv(results_csv, existing_rows)
    monkeypatch.setattr(sys, "argv", ["main.py", "--retrain", "--only", "e1", "--device", "cpu"])
    with pytest.raises(TrainingReached):
        main.main()
    assert calls == ["data", ("train", "medium")]


def test_main_trains_nothing_when_the_checkpoint_exists_and_retrain_is_not_asked(recorded_run, checkpoint_dir,
                                                                                 monkeypatch):
    """`main.py --only e1` on a finished study with the checkpoint in place is an ordinary
    partial rerun: it is not refused, nothing is trained, and the run goes on to load the model."""
    results_csv, calls = recorded_run
    write_csv(results_csv, STUDY)
    (checkpoint_dir / "gpt_medium.pt").write_bytes(b"the committed model")
    monkeypatch.setattr(sys, "argv", ["main.py", "--only", "e1", "--device", "cpu"])
    with pytest.raises(ContextReached):
        main.main()
    assert calls == ["data"]


def test_a_smoke_test_is_judged_on_its_own_results_and_checkpoints(recorded_run, tmp_path, monkeypatch):
    """With --quick the decision is taken from results_quick/results.csv and from the
    throw-away checkpoints in results_quick/checkpoints/, never from the real ones.

    A finished smoke test lies in results_quick/; the real results/ and checkpoints are empty.
    `--quick --retrain --only e1` is refused before anything is called, and its advice keeps
    --quick. `--quick --only e1` is an ordinary partial rerun and trains nothing.
    """
    _, calls = recorded_run
    quick_dir = tmp_path / "results_quick"
    os.makedirs(quick_dir / "checkpoints")
    write_csv(str(quick_dir / "results.csv"), STUDY)
    (quick_dir / "checkpoints" / "gpt_medium.pt").write_bytes(b"a throw-away model")
    monkeypatch.setattr(sys, "argv", ["main.py", "--quick", "--retrain", "--only", "e1", "--device", "cpu"])
    with pytest.raises(SystemExit) as stop:
        main.main()
    assert "`python main.py --quick --retrain`" in str(stop.value) and calls == []
    monkeypatch.setattr(sys, "argv", ["main.py", "--quick", "--only", "e1", "--device", "cpu"])
    with pytest.raises(ContextReached):
        main.main()
    assert calls == ["data"]
