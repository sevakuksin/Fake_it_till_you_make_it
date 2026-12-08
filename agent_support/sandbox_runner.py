"""Entrypoint used only in ephemeral Docker containers with networking disabled."""

import argparse
import contextlib
import io
import traceback
import importlib.util
from pathlib import Path

import numpy as np


def load_candidate(source: Path):
    spec = importlib.util.spec_from_file_location("candidate", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def default_training_set(seed: int = 0):
    """Small labelled set used when none is supplied (validation, unit tests)."""
    rng = np.random.default_rng(seed)
    train = np.concatenate((rng.normal(size=(4, 100, 2)), rng.normal(loc=1.0, size=(4, 100, 2))))
    return train, np.repeat([0.0, 1.0], 4)


def execute(module, kind: str, *, n: int = 0, seed: int = 0, values=None,
            train_values=None, train_labels=None):
    if kind == "generator":
        inputs = module.Inputs(n=n, seed=seed)
    else:
        if train_values is None:
            train_values, train_labels = default_training_set(seed)
        inputs = module.Inputs(values=values, train_values=train_values, train_labels=train_labels)
    result = module.run(inputs)
    # LLMs often return the bare array, or an object of their own Outputs-like class.
    # Accept anything carrying .total (or the array itself); shape/finiteness are checked below.
    if result is None:
        raise ValueError("run returned None: the submitted body must end with "
                         "`return Outputs(total=array)` (or return the array)")
    total = result.total if hasattr(result, "total") else result
    try:
        array = np.asarray(total, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"run returned {type(result).__name__}; return Outputs(total=array) "
                         "or a float array") from error
    expected = (n, 100, 2) if kind == "generator" else (len(values),)
    if array.shape != expected or not np.all(np.isfinite(array)):
        raise ValueError(f"Expected finite output of shape {expected}; got {array.shape}")
    if kind == "discriminator" and np.any((array < 0) | (array > 1)):
        raise ValueError("Probabilities must be in [0, 1]")
    return array


def run_analysis(source: Path, archive: Path, limit: int = 4000) -> str:
    """Run a G-written analysis on G's own fakes. Errors are returned as text for the agent."""
    buffer = io.StringIO()
    try:
        with np.load(archive, allow_pickle=False) as data:
            fakes = {key[len("fakes__"):]: data[key] for key in data.files if key.startswith("fakes__")}
            p_fake = {key[len("pfake__"):]: data[key] for key in data.files if key.startswith("pfake__")}
        module = load_candidate(source)
        with contextlib.redirect_stdout(buffer):
            module.analyze(fakes, p_fake)
    except Exception:
        buffer.write("\n[the analysis script raised an error]\n" + traceback.format_exc(limit=3))
    text = buffer.getvalue()
    if len(text) > limit:
        text = text[:limit] + f"\n[output truncated at {limit} characters]"
    return text or "(the script printed nothing)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("validate", "generate", "discriminate", "analyze"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--kind", choices=("generator", "discriminator"), required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--train", type=Path, help="npz with train_values and train_labels (discriminator)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=4000, help="analyze: max characters of output")
    args = parser.parse_args()
    if args.operation == "analyze":
        args.output.write_text(run_analysis(args.source, args.input, args.limit))
        return
    module = load_candidate(args.source)
    if args.operation == "validate":
        for n in (1, 4, 17):
            for seed in (0, 42):
                values = np.random.default_rng(seed).normal(size=(n, 100, 2))
                first = execute(module, args.kind, n=n, seed=seed, values=values.copy())
                second = execute(module, args.kind, n=n, seed=seed, values=values.copy())
                if not np.array_equal(first, second):
                    raise ValueError("Implementations must be deterministic for the same inputs/seed")
        args.output.write_text("validated\n")
    elif args.operation == "generate":
        np.save(args.output, execute(module, "generator", n=args.n, seed=args.seed), allow_pickle=False)
    else:
        values = np.load(args.input, allow_pickle=False)
        train = {}
        if args.train is not None:
            with np.load(args.train, allow_pickle=False) as data:
                train = {"train_values": data["train_values"], "train_labels": data["train_labels"]}
        np.save(args.output, execute(module, "discriminator", values=values, **train), allow_pickle=False)


if __name__ == "__main__":
    main()
