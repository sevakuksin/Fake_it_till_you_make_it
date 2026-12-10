"""Alternate discriminator and generator improvement while keeping the opponent frozen.

Run with --help. Real data stays on the Dealer host. Agents receive only their
own source history and scalar scores; candidate code executes only in Docker.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import secrets
import shlex
import shutil
import subprocess
import tempfile
import time
from typing import Protocol
import uuid

import numpy as np

from agents.discriminator.tool_discriminator import submit_discriminator
from agents.generator.tool_generator import submit_generator
from agent_support.submission_tool import Implementation, build_analysis_source
from agent_support.reporting import DECISION_EXPLANATION, metric_note, regenerate_reports, write_reports


ROOT = Path(__file__).resolve().parent
ROLES = ("discriminator", "generator")
# Versions that ran and were scored (rejected included); their fakes can be analysed by G.
SCORED_STATUSES = ("baseline", "accepted", "rejected")
ANALYSIS_TEMPLATE = ROOT / "agents" / "generator" / "template_analysis.py"
ANALYSIS_MAX_VERSIONS = 10      # bound the analysis input to the most recent scored G versions
SUBMITTERS = {"generator": submit_generator, "discriminator": submit_discriminator}
BASELINES = {
    "generator": "return Outputs(total=np.zeros((inputs.n, 100, 2), dtype=np.float64))",
    "discriminator": "return np.full(values.shape[0], 0.5, dtype=np.float64)",  # Ignores training data for now
}
# Nearest-class-mean on per-sample mean/std, fitted on the labelled training set. A constant
# 0.5 D gives BCE = ln 2 for every G, so every G candidate ties and is rejected (deadlock).
# Starting from this non-constant D gives G a signal from cycle 1. Selected with --d-baseline.
# All-zero fakes are degenerate (zero variance): any D separates them perfectly and saturates,
# which hides G's first improvements. Selected with --g-baseline.
NOISE_G_BASELINE = ("rng = np.random.default_rng(inputs.seed)\n"
                    "return Outputs(total=rng.uniform(-1.0, 1.0, size=(inputs.n, 100, 2)))")
INFORMATIVE_D_BASELINE = (
        
        "if train_labels.min() == train_labels.max():\n"
        "    return np.full(values.shape[0], 0.5, dtype=np.float64)\n"
        "def feats(x):\n"
        "    return np.concatenate([x.mean(axis=1), x.std(axis=1)], axis=1)\n"
        "ft, f = feats(train_values), feats(values)\n"
        "scale = ft.std(axis=0) + 1e-9\n"
        "d_real = (((f - ft[train_labels == 0].mean(axis=0)) / scale) ** 2).sum(axis=1)\n"
        "d_fake = (((f - ft[train_labels == 1].mean(axis=0)) / scale) ** 2).sum(axis=1)\n"
        # Distance ratio instead of a sigmoid: never saturates at 0/1, so even a poor G
        # moves p(fake) when it improves (a saturated D gives G no signal at all).
        "return d_real / (d_real + d_fake + 1e-12)"
)


def one_line(text: str, limit: int = 400) -> str:
    """Collapse whitespace so an agent's reasoning fits on one log line."""
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    """Publish a complete manifest, including when a run is interrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class Metric(Protocol):
    """Supply another metric to Dealer(metric=...) or --metric module:factory."""

    name: str

    def evaluate(self, labels: np.ndarray, probabilities: np.ndarray) -> float: ...

    def objective(self, role: str, score: float) -> float:
        """Convert the metric to an objective that this role minimizes."""
        ...


class BinaryCrossEntropy:
    name = "binary_cross_entropy"
    # Clip so one confidently wrong sample costs at most ln(1e6) ≈ 13.8 (not ~27.6), while
    # keeping resolution near 0/1: with eps = 0.01 a confident D pinned every score at the
    # floor -ln(0.99), so G improvements were invisible (all ties).
    eps = 1e-6

    def evaluate(self, labels: np.ndarray, probabilities: np.ndarray) -> float:
        p = np.clip(probabilities, self.eps, 1 - self.eps)
        return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log1p(-p)))

    def objective(self, role: str, score: float) -> float:
        # A minimax objective: D lowers its classification loss; G raises it.
        return score if role == "discriminator" else -score


@dataclass
class Config:
    cycles: int
    n: int = 2
    retries: int = 5
    seed: int = 0
    script_timeout: float = 30
    agent_timeout: float = 180
    sandbox_image: str = "adversarial-science-sandbox:latest"
    agent_command: tuple[str, ...] = ("python", "-m", "agent_support.agent_runner")
    generator_container: str = "agent-generator"
    discriminator_container: str = "agent-discriminator"
    memory: str = "512m"
    cpus: float = 1
    # "constant" (0.5, kept as the library default for the unit tests) or "informative".
    d_baseline: str = "constant"
    g_baseline: str = "zeros"           # "zeros" (unit-test default) or "noise"
    reject_identical: bool = False      # treat resubmitting the current source as a failed attempt
    d_iterations: int | None = None     # D code updates per cycle (None: use n)
    g_iterations: int | None = None     # G code updates per cycle (None: use n)
    analysis_rounds: int = 0            # G analysis scripts before each G code update
    analysis_chars: int = 4000          # max printed characters returned from one analysis

    def iterations(self, role: str) -> int:
        value = self.d_iterations if role == "discriminator" else self.g_iterations
        return self.n if value is None else value

    def __post_init__(self):
        if self.cycles < 1 or self.n < 1 or self.retries < 0 or self.seed < 0:
            raise ValueError("cycles/n must be positive; retries/seed must be nonnegative")
        if self.script_timeout <= 0 or self.agent_timeout <= 0 or self.cpus <= 0:
            raise ValueError("Timeouts and CPU limit must be positive")
        if any(value is not None and value < 1 for value in (self.d_iterations, self.g_iterations)):
            raise ValueError("d_iterations/g_iterations must be positive")
        if self.analysis_rounds < 0 or self.analysis_chars < 100:
            raise ValueError("analysis_rounds must be nonnegative and analysis_chars at least 100")
        if self.d_baseline not in ("constant", "informative"):
            raise ValueError("d_baseline must be 'constant' or 'informative'")
        if not self.agent_command:
            raise ValueError("agent_command must not be empty")


class ExecutionError(RuntimeError):
    def __init__(self, role: str, message: str):
        self.role = role
        super().__init__(message)


class DockerSandbox:
    """Mount one source file and its inputs, never a history directory or secrets."""

    def __init__(self, config: Config):
        self.config = config

    def _run(self, source: Path, role: str, operation: str, *, n=0, seed=0, values=None, train=None):
        name = f"dealer-sandbox-{uuid.uuid4().hex}"
        with tempfile.TemporaryDirectory(prefix="dealer-sandbox-") as temporary:
            stage = Path(temporary)
            candidate = stage / "candidate.py"
            shutil.copyfile(source, candidate)
            output = stage / "output"
            output.mkdir()
            result = output / ("validated.txt" if operation == "validate" else "result.npy")
            command = [
                "docker", "run", "--rm", "--name", name,
                "--network", "none", "--read-only", "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges", "--pids-limit", "64",
                "--memory", self.config.memory, "--cpus", str(self.config.cpus),
                "--user", f"{os.getuid()}:{os.getgid()}",
                "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
                "--env", "OPENBLAS_NUM_THREADS=1", "--env", "OMP_NUM_THREADS=1",
                "--mount", f"type=bind,source={candidate},target=/candidate.py,readonly",
                "--mount", f"type=bind,source={output},target=/output",
            ]
            if values is not None:
                input_file = stage / "input.npy"
                np.save(input_file, values, allow_pickle=False)
                command += ["--mount", f"type=bind,source={input_file},target=/input.npy,readonly"]
            if train is not None:
                train_file = stage / "train.npz"
                np.savez(train_file, train_values=train[0], train_labels=train[1])
                command += ["--mount", f"type=bind,source={train_file},target=/train.npz,readonly"]
            command += [
                self.config.sandbox_image, operation,
                "--source", "/candidate.py", "--kind", role,
                "--output", f"/output/{result.name}",
                "--n", str(n), "--seed", str(seed),
            ]
            if values is not None:
                command += ["--input", "/input.npy"]
            if train is not None:
                command += ["--train", "/train.npz"]
            try:
                process = subprocess.run(command, capture_output=True, text=True,
                                         timeout=self.config.script_timeout)
                if process.returncode:
                    raise ExecutionError(role, process.stderr[-2000:] or "Sandbox execution failed")
            except subprocess.TimeoutExpired as error:
                raise ExecutionError(role, "Sandbox execution exceeded its timeout") from error
            finally:
                # Killing docker's client does not kill its container. Remove it explicitly.
                subprocess.run(["docker", "rm", "--force", name],
                               capture_output=True, timeout=10)
            if not result.is_file() or result.is_symlink():
                raise ExecutionError(role, "Sandbox did not produce the required output")
            if operation == "validate":
                if result.stat().st_size != len("validated\n") or result.read_text() != "validated\n":
                    raise ExecutionError(role, "Runtime validation did not complete")
                return None
            expected = (n, 100, 2) if role == "generator" else (len(values),)
            if result.stat().st_size > math.prod(expected) * 8 + 4096:
                raise ExecutionError(role, "Sandbox output exceeds the expected array size")
            try:
                # Check the header before NumPy can allocate from untrusted dimensions.
                with result.open("rb") as stream:
                    version = np.lib.format.read_magic(stream)
                    if version == (1, 0):
                        shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                    elif version == (2, 0):
                        shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                    else:
                        raise ValueError("Unsupported NumPy output format")
                    if shape != expected or dtype != np.dtype("float64"):
                        raise ValueError("Unexpected output dimensions or dtype")
                    if result.stat().st_size != stream.tell() + math.prod(expected) * dtype.itemsize:
                        raise ValueError("Unexpected output payload size")
                array = np.load(result, allow_pickle=False)
            except (ValueError, OSError) as error:
                raise ExecutionError(role, "Sandbox output is not a valid NumPy array") from error
            if array.shape != expected or not np.all(np.isfinite(array)):
                raise ExecutionError(role, f"Expected finite output with shape {expected}")
            if role == "discriminator" and np.any((array < 0) | (array > 1)):
                raise ExecutionError(role, "Discriminator probabilities must be in [0, 1]")
            return array

    def validate(self, source: Path, role: str) -> None:
        self._run(source, role, "validate")

    def analyze(self, source: Path, fakes: dict, p_fake: dict) -> str:
        """Run a G analysis script offline on G's own fakes and D's scores for them only."""
        name = f"dealer-analysis-{uuid.uuid4().hex}"
        limit = self.config.analysis_chars
        with tempfile.TemporaryDirectory(prefix="dealer-analysis-") as temporary:
            stage = Path(temporary)
            candidate = stage / "candidate.py"
            shutil.copyfile(source, candidate)
            output = stage / "output"
            output.mkdir()
            archive = stage / "input.npz"
            np.savez(archive, **{f"fakes__{key}": value for key, value in fakes.items()},
                     **{f"pfake__{key}": value for key, value in p_fake.items()})
            command = [
                "docker", "run", "--rm", "--name", name,
                "--network", "none", "--read-only", "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges", "--pids-limit", "64",
                "--memory", self.config.memory, "--cpus", str(self.config.cpus),
                "--user", f"{os.getuid()}:{os.getgid()}",
                "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
                "--env", "OPENBLAS_NUM_THREADS=1", "--env", "OMP_NUM_THREADS=1",
                "--mount", f"type=bind,source={candidate},target=/candidate.py,readonly",
                "--mount", f"type=bind,source={archive},target=/input.npz,readonly",
                "--mount", f"type=bind,source={output},target=/output",
                self.config.sandbox_image, "analyze", "--source", "/candidate.py", "--kind", "generator",
                "--input", "/input.npz", "--output", "/output/analysis.txt", "--limit", str(limit),
            ]
            try:
                process = subprocess.run(command, capture_output=True, text=True,
                                         timeout=self.config.script_timeout)
            except subprocess.TimeoutExpired:
                return f"[the analysis script exceeded its {self.config.script_timeout:g} s time limit]"
            finally:
                subprocess.run(["docker", "rm", "--force", name], capture_output=True, timeout=10)
            result = output / "analysis.txt"
            if result.is_file() and not result.is_symlink():
                return result.read_text(errors="replace")[:limit + 100]
            return (process.stderr or "[the analysis produced no output]")[-limit:]

    def generate(self, source: Path, n: int, seed: int) -> np.ndarray:
        return self._run(source, "generator", "generate", n=n, seed=seed)

    def discriminate(self, source: Path, values: np.ndarray, train_values=None, train_labels=None) -> np.ndarray:
        train = None if train_values is None else (train_values, train_labels)
        return self._run(source, "discriminator", "discriminate", values=values, train=train)


class DockerAgent:
    """Custom commands may replace the runner, using the same JSON protocol."""

    def __init__(self, config: Config):
        self.config = config

    def request(self, role: str, request: dict) -> dict:
        container = getattr(self.config, f"{role}_container")
        try:
            process = subprocess.run(
                ["docker", "exec", "-i", container,
                 "python", "-m", "agent_support.command_runner", "--timeout",
                 str(self.config.agent_timeout), *self.config.agent_command],
                input=json.dumps(request), capture_output=True, text=True,
                timeout=self.config.agent_timeout + 10,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("Agent request exceeded its timeout") from error
        if process.returncode:
            raise RuntimeError(process.stderr[-2000:] or "Agent command failed")
        try:
            response = json.loads(process.stdout)
            expected = "submit_analysis" if request.get("mode") == "analysis" else f"submit_{role}"
            if response["tool_name"] != expected or not isinstance(response["arguments"], str):
                raise ValueError("Response must call this agent's submission tool")
            if not isinstance(response.get("rationale", ""), str):
                raise ValueError("Rationale must be a string")
            return response
        except (ValueError, KeyError, TypeError) as error:
            raise RuntimeError(f"Invalid agent response: {error}") from error


class History:
    def __init__(self, path: Path, role: str, run_id: str, metric_name: str):
        path.mkdir(parents=True, exist_ok=False)
        self.path = path
        self.data = {
            "schema_version": 2, "run_id": run_id, "role": role,
            "metric": metric_name, "objective": "minimize objective_loss",
            "sample_shape": [100, 2], "current": None, "implementations": {}, "failures": [],
        }
        self.save()

    def save(self):
        write_json(self.path / "metadata.json", self.data)

    def next_filename(self, cycle: int, iteration: int, attempt: int) -> str:
        role = self.data["role"]
        version = len(self.data["implementations"])
        if cycle == 0:
            return f"{role}_v000_baseline.py"
        return f"{role}_v{version:03d}_c{cycle:03d}_i{iteration:02d}_a{attempt + 1:02d}.py"

    def add(self, path: Path, *, rationale: str, context: dict) -> str:
        key = path.stem
        self.data["implementations"][key] = {
            "version": len(self.data["implementations"]),
            "file": path.name, "sha256": digest(path), "created_at": now(),
            "parent": self.data["current"], "rationale": rationale,
            "status": "validated", **context, "evaluations": [],
        }
        self.save()
        return key

    def source(self, key: str) -> Path:
        record = self.data["implementations"][key]
        path = self.path / record["file"]
        if digest(path) != record["sha256"]:
            raise RuntimeError(f"Recorded {self.data['role']} implementation was modified: {key}")
        return path

    def status(self, key: str, status: str, *, promote=False):
        self.data["implementations"][key]["status"] = status
        if promote:
            self.data["current"] = key
        self.save()

    def failure(self, context: dict, error: str, key: str | None = None):
        self.data["failures"].append({**context, "at": now(), "implementation": key, "error": error})
        if key:
            self.data["implementations"][key]["status"] = "evaluation_failed"
        self.save()


class Dealer:
    def __init__(
        self, config: Config, datasets: dict[str, np.ndarray], *,
        root: Path = ROOT, metric: Metric | None = None,
        sandbox=None, agent=None,
    ):
        self.config = config
        self.datasets = validate_datasets(datasets)
        # Disjoint real train/test halves: D fits on train, is scored on test.
        self.splits = split_datasets(self.datasets, config.seed)
        # {generator version: {"fakes": (m, 100, 2), "p_fake": (m,)}} from its latest evaluation.
        # Holds only G's own samples and D's verdict on them: never real data or D code.
        self.g_archive: dict[str, dict] = {}
        self.metric = metric or BinaryCrossEntropy()
        self.sandbox = sandbox or DockerSandbox(config)
        self.agent = agent or DockerAgent(config)
        # A public experiment/generator seed must not reveal the batch labels.
        # Keep this salt only in Dealer's private state so batches can be replayed.
        self.shuffle_secret = secrets.randbits(128)
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]
        self.root = Path(root).resolve()
        self.private_path = self.root / "runs" / self.run_id
        self.histories = {
            role: History(self.root / "agents" / role / "history" / self.run_id,
                          role, self.run_id, self.metric.name)
            for role in ROLES
        }
        self.state = {
            "run_id": self.run_id, "created_at": now(), "status": "initialized",
            "config": vars(config), "metric": self.metric.name,
            "shuffle_secret": self.shuffle_secret,
            "datasets": {name: list(array.shape) for name, array in self.datasets.items()},
            "events": [], "evaluations": [], "current": {},
        }
        self.save()

    def save(self):
        self.state["current"] = {role: history.data["current"] for role, history in self.histories.items()}
        write_json(self.private_path / "state.json", self.state)

    def log(self, message: str):
        print(message, flush=True)
        with (self.private_path / "terminal.log").open("a") as stream:
            stream.write(message + "\n")

    def update_reports(self):
        return write_reports(self.root, self.state, {role: history.data for role, history in self.histories.items()})

    def initialize(self):
        self.log("\nCreating and validating the starting implementations...")
        for role in ROLES:
            history = self.histories[role]
            filename = history.next_filename(0, 0, 0)
            self.log(f"  {role.title()}: {filename}")
            body = (INFORMATIVE_D_BASELINE if role == "discriminator" and self.config.d_baseline == "informative"
                    else NOISE_G_BASELINE if role == "generator" and self.config.g_baseline == "noise"
                    else BASELINES[role])
            result = SUBMITTERS[role](json.dumps({"body": body}), history.path,
                                      validator=self.sandbox.validate, filename=filename)
            if not result["ok"]:
                failure_context = {"cycle": 0, "phase": role, "iteration": 0, "attempt": 0,
                                   "stage": "validation", "candidate_file": filename}
                history.failure(failure_context, result["error"])
                self.state["events"].append({**failure_context, "implementation": None, "error": result["error"]})
                raise RuntimeError(f"Cannot validate the {role} baseline: {result['error']}")
            rationale = ("Nearest class mean on per-sample mean/std, fitted on the labelled training set."
                         if role == "discriminator" and self.config.d_baseline == "informative"
                         else "Always predicts 0.5: random-chance discrimination." if role == "discriminator"
                         else "Uniform noise in [-1, 1] for every coordinate." if self.config.g_baseline == "noise"
                         else "Returns 100 zero-valued coordinate pairs per sample.")
            key = history.add(Path(result["path"]), rationale=rationale,
                              context={"cycle": 0, "iteration": 0, "attempt": 0})
            history.status(key, "baseline", promote=True)
        self.save()
        self.update_reports()

    def evaluate(self, pair: dict[str, str], seed: int, context: dict) -> dict:
        sources = {role: self.histories[role].source(key) for role, key in pair.items()}
        total, count = 0.0, 0
        d_stats = dict.fromkeys(("real_correct", "real_total", "fake_correct", "fake_total",
                                 "confident_errors", "sum_p_real", "sum_p_fake"), 0.0)
        g_feedback = []
        archive_fakes, archive_p = [], []
        for index, (train_real, real) in enumerate(self.splits.values()):
            data_seed = int(np.random.SeedSequence([seed, index]).generate_state(1)[0])
            train_seed = int(np.random.SeedSequence([seed, index, 1]).generate_state(1)[0])
            self.log(f"    Dataset {index + 1}/{len(self.splits)}: running G for {len(train_real)} training "
                     f"and {len(real)} test fakes...")
            train_fake = self.sandbox.generate(sources["generator"], len(train_real), train_seed)
            fake = self.sandbox.generate(sources["generator"], len(real), data_seed)
            train_values = np.concatenate((train_real, train_fake), axis=0)
            train_labels = np.concatenate((np.zeros(len(train_real)), np.ones(len(train_fake))))
            train_order = np.random.default_rng(
                np.random.SeedSequence([self.shuffle_secret, seed, index, 1])).permutation(len(train_values))
            # Mix whole 100-point samples along the batch axis; never flatten points.
            values = np.concatenate((real, fake), axis=0)
            labels = np.concatenate((np.zeros(len(real)), np.ones(len(fake))))
            shuffle_rng = np.random.default_rng(np.random.SeedSequence([self.shuffle_secret, seed, index]))
            order = shuffle_rng.permutation(len(values))
            # Only coordinates cross the sandbox boundary; Dealer retains labels.
            self.log(f"    Running D on {len(values)} shuffled samples ({len(real)} real + {len(fake)} fake)...")
            probabilities = self.sandbox.discriminate(sources["discriminator"], values[order],
                                                      train_values[train_order], train_labels[train_order])
            score = float(self.metric.evaluate(labels[order], probabilities))
            # Undo the shuffle privately to build per-role feedback.
            p = np.empty_like(probabilities)
            p[order] = probabilities
            p_real, p_fake = p[:len(real)], p[len(real):]
            d_stats["real_correct"] += float(np.sum(p_real < 0.5))
            d_stats["fake_correct"] += float(np.sum(p_fake >= 0.5))
            d_stats["real_total"] += len(p_real)
            d_stats["fake_total"] += len(p_fake)
            d_stats["confident_errors"] += float(np.sum(p_real > 0.9) + np.sum(p_fake < 0.1))
            d_stats["sum_p_real"] += float(p_real.sum())
            d_stats["sum_p_fake"] += float(p_fake.sum())
            # G only learns about ITS OWN fakes, indexed so it can regenerate them with
            # sample(n, generator_seed). No real data, no D code, no real-sample scores.
            archive_fakes.append(fake)
            archive_p.append(p_fake)
            ranked = np.argsort(-p_fake)
            g_feedback.append({
                "dataset": index, "generator_seed": data_seed, "n": len(p_fake),
                "caught_by_D": int(np.sum(p_fake >= 0.5)),
                "p_fake_quantiles_10_50_90": [round(float(q), 3) for q in np.quantile(p_fake, [0.1, 0.5, 0.9])],
                "most_caught_indices": ranked[:5].tolist(),
                "least_caught_indices": ranked[::-1][:5].tolist(),
            })
            if not math.isfinite(score):
                raise ValueError("Metric returned a nonfinite score")
            total += score * len(values)
            count += len(values)
        score = total / count
        self.g_archive[pair["generator"]] = {"fakes": np.concatenate(archive_fakes),
                                             "p_fake": np.concatenate(archive_p)}
        objectives = {role: float(self.metric.objective(role, score)) for role in ROLES}
        diagnostics = {
            "discriminator": {
                "accuracy_on_real": round(d_stats["real_correct"] / d_stats["real_total"], 4),
                "accuracy_on_fake": round(d_stats["fake_correct"] / d_stats["fake_total"], 4),
                "mean_p_fake_on_real": round(d_stats["sum_p_real"] / d_stats["real_total"], 4),
                "mean_p_fake_on_fake": round(d_stats["sum_p_fake"] / d_stats["fake_total"], 4),
                "confident_errors": int(d_stats["confident_errors"]),
            },
            "generator": {"own_fakes": g_feedback},
        }
        if not all(math.isfinite(value) for value in objectives.values()):
            raise ValueError("Metric returned a nonfinite objective")
        for role in ROLES:
            opponent = "generator" if role == "discriminator" else "discriminator"
            history = self.histories[role]
            history.data["implementations"][pair[role]]["evaluations"].append({
                **context, "at": now(),
                "opponent_revision": self.histories[opponent].data["implementations"][pair[opponent]]["sha256"],
                "opponent_file": sources[opponent].name,
                "metrics": {self.metric.name: score}, "objective_loss": objectives[role],
                "feedback": diagnostics[role],
            })
            history.save()
        evaluation = {"metrics": {self.metric.name: score}, "objectives": objectives}
        self.state["evaluations"].append({**context, "at": now(), "pair": dict(pair),
                                          "seed": seed, "sample_count": count, **evaluation})
        self.save()
        return evaluation

    def run_analyses(self, cycle: int, iteration: int) -> list[dict]:
        """Let G write analysis scripts over its own earlier fakes and D's per-fake scores.

        The scripts run in the offline sandbox. Their source and printed output are returned so
        they can be shown to G when it writes its next generator. A failed round is logged and
        skipped; it never blocks the code update.
        """
        history = self.histories["generator"]
        records = sorted(history.data["implementations"].items(), key=lambda item: item[1]["version"])
        keys = [key for key, record in records
                if record["status"] in SCORED_STATUSES and key in self.g_archive][-ANALYSIS_MAX_VERSIONS:]
        if not keys:
            self.log("    No scored generator outputs yet; skipping analysis.")
            return []
        fakes = {key: self.g_archive[key]["fakes"] for key in keys}
        p_fake = {key: self.g_archive[key]["p_fake"] for key in keys}
        folder = history.path / "analyses"
        folder.mkdir(exist_ok=True)
        analyses = []
        for round_number in range(1, self.config.analysis_rounds + 1):
            stem = f"analysis_c{cycle:03d}_i{iteration:02d}_r{round_number:02d}"
            self.log(f"\n  Generator analysis {round_number}/{self.config.analysis_rounds} "
                     f"(iteration {iteration}) over {len(keys)} earlier version(s)")
            try:
                response = self.agent.request("generator", {
                    "role": "generator", "mode": "analysis", "history_dir": f"history/{self.run_id}",
                    "cycle": cycle, "iteration": iteration, "attempt": 0, "analysis_round": round_number,
                    "api_timeout": self.config.agent_timeout * 0.9, "analyses": analyses,
                    "available": {key: list(value.shape) for key, value in fakes.items()},
                })
                self.log(f"    Reasoning: {one_line(response.get('rationale'))}")
                body = Implementation.model_validate_json(response["arguments"]).body
                source = build_analysis_source(body, ANALYSIS_TEMPLATE)
            except (RuntimeError, ValueError, SyntaxError) as error:
                self.log(f"    Analysis request failed; continuing without it: {str(error)[:300]}")
                history.data.setdefault("analyses", []).append(
                    {"cycle": cycle, "iteration": iteration, "round": round_number, "at": now(), "error": str(error)})
                history.save()
                continue
            path = folder / f"{stem}.py"
            path.write_text(source)
            self.log("    Running the analysis offline on G's own fakes...")
            output = self.sandbox.analyze(path, fakes, p_fake)
            (folder / f"{stem}.txt").write_text(output)
            analyses.append({"round": round_number, "script": body, "output": output})
            history.data.setdefault("analyses", []).append({
                "cycle": cycle, "iteration": iteration, "round": round_number, "at": now(),
                "file": f"analyses/{stem}.py", "output_file": f"analyses/{stem}.txt",
                "versions": keys, "rationale": response.get("rationale", ""),
            })
            history.save()
            self.log(f"    Analysis printed {len(output)} characters.")
        return analyses

    def improve(self, role: str, cycle: int):
        seed = int(np.random.SeedSequence([self.config.seed, cycle, ROLES.index(role)]).generate_state(1)[0])
        context = {"cycle": cycle, "phase": role, "iteration": 0}
        pair = {kind: history.data["current"] for kind, history in self.histories.items()}
        history = self.histories[role]
        opponent = "generator" if role == "discriminator" else "discriminator"
        frozen = pair[opponent]
        opponent_file = self.histories[opponent].data["implementations"][frozen]["file"]
        incumbent_file = history.data["implementations"][pair[role]]["file"]
        iterations = self.config.iterations(role)
        self.log(f"\nCycle {cycle}/{self.config.cycles} — improve {role.title()} ({iterations} iterations)")
        self.log(f"  Frozen {opponent}: {opponent_file}")
        self.log(f"  Active {role}: {incumbent_file}")
        self.log("  Evaluating the incumbent for a fair comparison in this phase...")
        best = self.evaluate(pair, seed, {**context, "purpose": "phase_baseline"})
        self.log(f"  Phase baseline: {self.metric.name}={best['metrics'][self.metric.name]:.10g}; "
                 f"{role} selection loss={best['objectives'][role]:.10g} (lower is better).")
        self.update_reports()
        for iteration in range(1, iterations + 1):
            previous_attempt = None
            analyses = (self.run_analyses(cycle, iteration)
                        if role == "generator" and self.config.analysis_rounds else [])
            for attempt in range(self.config.retries + 1):
                context = {"cycle": cycle, "phase": role, "iteration": iteration, "attempt": attempt}
                key = None
                response = None
                filename = history.next_filename(cycle, iteration, attempt)
                incumbent_file = history.data["implementations"][pair[role]]["file"]
                stage = "generation"
                started = time.monotonic()
                self.log(f"\n  {role.title()} iteration {iteration}/{iterations}, "
                         f"attempt {attempt + 1}/{self.config.retries + 1}")
                self.log(f"    Candidate: {filename}; parent: {incumbent_file}")
                try:
                    if self.histories[opponent].data["current"] != frozen:
                        raise RuntimeError("Frozen opponent changed during the phase")
                    # Check both incumbent files before asking the active agent for a revision.
                    for kind in ROLES:
                        self.histories[kind].source(pair[kind])
                    self.log("    Requesting an implementation from the model...")
                    response = self.agent.request(role, {
                        "role": role, "history_dir": f"history/{self.run_id}",
                        **context, "api_timeout": self.config.agent_timeout * 0.9,
                        "previous_attempt": previous_attempt, "analyses": analyses,
                    })
                    self.log(f"    Reasoning: {one_line(response.get('rationale'))}")
                    stage = "validation"
                    self.log("    Validating syntax, output contract, and determinism in an offline container...")
                    result = SUBMITTERS[role](response["arguments"], history.path,
                                              validator=self.sandbox.validate, filename=filename)
                    if not result["ok"]:
                        raise RuntimeError(result["error"])
                    key = history.add(Path(result["path"]), rationale=response.get("rationale", ""), context=context)
                    if (self.config.reject_identical and history.data["implementations"][key]["sha256"]
                            == history.data["implementations"][pair[role]]["sha256"]):
                        # Weak models often resubmit the current file; spend the retry on a real change.
                        raise RuntimeError("Submitted source is identical to the current implementation. "
                                           "Change the code in a way you expect to lower your objective_loss.")
                    candidate_pair = {**pair, role: key}
                    stage = "evaluation"
                    self.log(f"    Evaluating the validated candidate against frozen {opponent_file}...")
                    evaluation = self.evaluate(candidate_pair, seed, {**context, "purpose": "candidate"})
                except (RuntimeError, ValueError, OSError) as error:
                    # Opponent tracebacks may contain its source: never disclose them to this agent.
                    message = ("The frozen opponent could not evaluate this candidate"
                               if isinstance(error, ExecutionError) and error.role != role else str(error))
                    elapsed = time.monotonic() - started
                    failure_context = {**context, "stage": stage, "candidate_file": filename,
                                       "incumbent_file": incumbent_file, "opponent_file": opponent_file,
                                       "elapsed_seconds": elapsed}
                    history.failure(failure_context, message, key)
                    if key:
                        history.data["implementations"][key]["elapsed_seconds"] = elapsed
                        history.save()
                    previous_attempt = {"error": message,
                                        "arguments": response["arguments"] if response else None}
                    self.state["events"].append({**failure_context, "implementation": key, "error": str(error)})
                    self.save()
                    lines = [line.strip() for line in message.splitlines() if line.strip()
                             and not line.strip().startswith("For further information")]
                    self.log(f"    FAILED during {stage} after {elapsed:.1f}s: {(lines[-1] if lines else message)[:500]}")
                    if attempt < self.config.retries:
                        self.log(f"    Keeping {incumbent_file}; retrying this iteration. Full error is in the report.")
                    else:
                        self.log(f"    Retries exhausted. No candidate selected; keeping {incumbent_file} and advancing.")
                    self.update_reports()
                    continue

                # Reporting/selection errors are not candidate failures and must not trigger resubmission.
                before_loss, after_loss = best["objectives"][role], evaluation["objectives"][role]
                change = after_loss - before_loss
                accepted = change < 0
                reason = (f"Selection loss improved by {-change:.10g}; replaced {incumbent_file}." if accepted
                          else f"Selection loss tied; keeping {incumbent_file}." if change == 0
                          else f"Selection loss increased by {change:.10g}; keeping {incumbent_file}.")
                comparison = {
                    "incumbent": pair[role], "opponent_file": opponent_file,
                    "incumbent_metrics": dict(best["metrics"]), "candidate_metrics": dict(evaluation["metrics"]),
                    "incumbent_loss": before_loss, "candidate_loss": after_loss, "loss_change": change,
                }
                record = history.data["implementations"][key]
                record.update(comparison=comparison, decision_reason=reason, elapsed_seconds=time.monotonic() - started)
                if record["sha256"] == history.data["implementations"][pair[role]]["sha256"]:
                    reason += " Source is identical to the incumbent."
                    record["decision_reason"] = reason
                history.status(key, "accepted" if accepted else "rejected", promote=accepted)
                self.state["events"].append({**context, "implementation": key, "accepted": accepted,
                                             "evaluation": evaluation, "comparison": comparison, "reason": reason})
                self.log(f"    {self.metric.name}: incumbent {best['metrics'][self.metric.name]:.10g} "
                         f"→ candidate {evaluation['metrics'][self.metric.name]:.10g}")
                self.log(f"    Selection loss (lower is better): {before_loss:.10g} → {after_loss:.10g} "
                         f"(change {change:+.10g})")
                self.log(f"    {'ACCEPTED' if accepted else 'NOT SELECTED (valid candidate)'}: {reason}")
                if accepted:
                    pair, best = candidate_pair, evaluation
                self.save()
                self.update_reports()
                break

    def run(self) -> dict:
        self.state["status"] = "running"
        self.save()
        try:
            self.log(f"Dealer run: {self.run_id}")
            self.log(f"Plan: {self.config.cycles} cycles; {self.config.iterations('discriminator')} D iterations then "
                     f"{self.config.iterations('generator')} G iterations per cycle"
                     + (f", each G iteration preceded by {self.config.analysis_rounds} analysis round(s)"
                        if self.config.analysis_rounds else "")
                     + f"; up to {self.config.retries + 1} attempts per iteration.")
            self.log(f"Data: {len(self.datasets)} datasets, {sum(len(data) for data in self.datasets.values())} "
                     "real samples; 100 coordinate pairs per sample. Each evaluation mixes equal real/fake counts.")
            self.log(metric_note(self.metric.name))
            self.log(DECISION_EXPLANATION)
            self.log(f"Live report: {self.private_path / 'report.html'}")
            self.update_reports()
            self.initialize()
            for cycle in range(1, self.config.cycles + 1):
                for role in ROLES:
                    self.improve(role, cycle)
            self.state["status"] = "complete"
        except BaseException as error:
            self.state["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            self.state["error"] = str(error)
            raise
        finally:
            self.state["finished_at"] = now()
            self.save()
            # Preserve a partial report on validation failures and Ctrl-C, too.
            try:
                self.update_reports()
            except (OSError, ValueError) as report_error:
                self.state["report_error"] = str(report_error)
                self.log(f"Report generation failed: {report_error}. Recorded state is in {self.private_path / 'state.json'}")
                if self.state["status"] == "complete":
                    self.state["status"] = "report_failed"
                    self.save()
                    raise
                self.save()
            accepted = sum(event.get("accepted") is True for event in self.state["events"])
            rejected = sum(event.get("accepted") is False for event in self.state["events"])
            failures = sum("error" in event for event in self.state["events"])
            self.log(f"\nRun {self.state['status'].upper()}: {accepted} improvements accepted, "
                     f"{rejected} valid candidates not selected, {failures} failed attempts.")
            for role, history in self.histories.items():
                if history.data["current"]:
                    record = history.data["implementations"][history.data["current"]]
                    self.log(f"  Selected {role}: {history.path / record['file']}")
            self.log(f"  Report: {self.private_path / 'report.html'}")
            self.log(f"  Decision metrics: {self.private_path / 'metrics.csv'}")
            self.log(f"  Terminal log: {self.private_path / 'terminal.log'}")
        return self.state


def validate_datasets(datasets: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    if not datasets:
        raise ValueError("Provide at least one evaluation dataset")
    validated = {}
    for name, values in datasets.items():
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 3 or array.shape[1:] != (100, 2) or not len(array) or not np.all(np.isfinite(array)):
            raise ValueError(f"Dataset {name!r} must be a nonempty finite array with shape (n, 100, 2)")
        validated[name] = array.copy()
    return validated


def split_datasets(datasets: dict[str, np.ndarray], seed: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return {name: (train, test)}. Datasets with one sample reuse it for both (tiny test fixtures)."""
    splits = {}
    for index, (name, array) in enumerate(datasets.items()):
        order = np.random.default_rng(np.random.SeedSequence([seed, index, 7])).permutation(len(array))
        k = len(array) // 2
        splits[name] = (array[order[:k]], array[order[k:]]) if k else (array, array)
    return splits


def load_datasets(paths: list[Path]) -> dict[str, np.ndarray]:
    datasets = {}
    for path in paths:
        if path.suffix not in (".npy", ".npz"):
            raise ValueError("Data files must be .npy arrays or .npz collections of arrays")
        loaded = np.load(path, allow_pickle=False)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            with loaded:
                datasets.update({f"{path.resolve()}:{key}": loaded[key] for key in loaded.files})
        else:
            datasets[str(path.resolve())] = loaded
    return validate_datasets(datasets)


def preflight(config: Config):
    if not shutil.which("docker"):
        raise RuntimeError("Docker is required; no host execution fallback is enabled")
    checks = [["docker", "image", "inspect", config.sandbox_image]]
    for role in ROLES:
        checks.append(["docker", "inspect", "--format", "{{.State.Running}}",
                       getattr(config, f"{role}_container")])
    for command in checks:
        check = subprocess.run(command, capture_output=True, text=True, timeout=15)
        if check.returncode or ("--format" in command and check.stdout.strip() != "true"):
            raise RuntimeError("Build the sandbox image and start both agent containers; see README.md")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, help="Number of complete D-then-G cycles (required for a new run)")
    parser.add_argument("--report-run", metavar="RUN_ID", help="Regenerate reports for an existing run without Docker or model calls")
    parser.add_argument("--n", type=int, default=2, help="Default code updates per phase (default: 2)")
    parser.add_argument("--d-iterations", type=int, help="D code updates per cycle (default: --n)")
    parser.add_argument("--g-iterations", type=int, help="G code updates per cycle (default: --n)")
    parser.add_argument("--analysis-rounds", type=int, default=1,
                        help="G analysis scripts before each G code update; 0 disables (default: 1)")
    parser.add_argument("--analysis-chars", type=int, default=4000,
                        help="Max printed characters shown to G from one analysis (default: 4000)")
    parser.add_argument("--retries", type=int, default=5, help="Retries after a failed attempt (default: 5)")
    parser.add_argument("--seed", type=int, default=0)
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--data", type=Path, nargs="+", help="Held-out .npy/.npz arrays, each shaped (n, 100, 2)")
    data.add_argument("--demo", action="store_true", help="Explicitly use two synthetic demonstration datasets")
    parser.add_argument("--script-timeout", type=float, default=30)
    parser.add_argument("--agent-timeout", type=float, default=180)
    parser.add_argument("--sandbox-image", default="adversarial-science-sandbox:latest")
    parser.add_argument("--generator-container", default="agent-generator")
    parser.add_argument("--discriminator-container", default="agent-discriminator")
    parser.add_argument("--agent-command", default="python -m agent_support.agent_runner",
                        help="Command inside each container, consuming/returning JSON; no shell expansion")
    parser.add_argument("--memory", default="512m")
    parser.add_argument("--cpus", type=float, default=1)
    parser.add_argument("--g-baseline", choices=("noise", "zeros"), default="noise",
                        help="Starting generator (default: uniform noise; all-zero fakes saturate D)")
    parser.add_argument("--allow-identical", dest="reject_identical", action="store_false",
                        help="Do not treat resubmitting the current source as a failed attempt")
    parser.add_argument("--d-baseline", choices=("informative", "constant"), default="informative",
                        help="Starting discriminator (default: informative; constant 0.5 deadlocks G)")
    parser.add_argument("--metric", help="Optional importable module:factory implementing the Metric protocol")
    args = parser.parse_args(argv)
    try:
        if args.report_run:
            page = regenerate_reports(ROOT, args.report_run)
            print(f"Report: {page}")
            return
        if args.cycles is None:
            parser.error("--cycles is required for a new run")
        if not args.demo and not args.data:
            parser.error("provide --data or --demo for a new run")
        config = Config(**{key: getattr(args, key) for key in Config.__dataclass_fields__ if key != "agent_command"},
                        agent_command=tuple(shlex.split(args.agent_command)))
        if args.demo:
            rng = np.random.default_rng(config.seed)
            datasets = {"demo-normal": rng.normal(size=(256, 100, 2)),
                        "demo-shifted": rng.normal(loc=(1.5, -0.5), size=(256, 100, 2))}
        else:
            datasets = load_datasets(args.data)
        metric = None
        if args.metric:
            module, factory = args.metric.split(":", 1)
            metric = getattr(importlib.import_module(module), factory)()
        preflight(config)
        dealer = Dealer(config, datasets, metric=metric)
        dealer.run()
    except (RuntimeError, ValueError, OSError, ImportError, AttributeError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Dealer: {error}\n")


if __name__ == "__main__":
    main()
