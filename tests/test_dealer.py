"""Tests use only hand-authored fixtures; production never runs submissions locally."""

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from Dealer import (
    BASELINES, BinaryCrossEntropy, Config, Dealer, DockerAgent, DockerSandbox,
    ExecutionError, load_datasets, preflight, validate_datasets,
)
from agent_support.sandbox_runner import execute, load_candidate, run_analysis
from agent_support.submission_tool import Submission, build_source, submit_python
from agent_support import agent_runner
from agent_support.command_runner import run_command


ROOT = Path(__file__).resolve().parents[1]
GOOD_D = "return 1 / (1 + np.exp(np.clip(values.mean(axis=(1, 2)) * 2 - 4, -50, 50)))"
GOOD_G = "return Outputs(total=np.random.default_rng(inputs.seed).normal(loc=4, size=(inputs.n, 100, 2)))"
BAD_G = "return Outputs(total=np.random.default_rng(inputs.seed).normal(loc=-4, size=(inputs.n, 100, 2)))"


class FixtureSandbox:
    """Local execution is limited to the trusted bodies written in this test file."""

    def __init__(self):
        self.calls = []

    def validate(self, source, role):
        module = load_candidate(source)
        for n in (1, 4, 17):
            execute(module, role, n=n, seed=42, values=np.zeros((n, 100, 2)))

    def generate(self, source, n, seed):
        self.calls.append(("generator", source))
        try:
            return execute(load_candidate(source), "generator", n=n, seed=seed)
        except Exception as error:
            raise ExecutionError("generator", str(error)) from error

    def analyze(self, source, fakes, p_fake):
        self.calls.append(("analysis", source))
        self.analysis_inputs = getattr(self, "analysis_inputs", []) + [(dict(fakes), dict(p_fake))]
        with tempfile.TemporaryDirectory() as temporary:
            archive = Path(temporary) / "input.npz"
            np.savez(archive, **{f"fakes__{k}": v for k, v in fakes.items()},
                     **{f"pfake__{k}": v for k, v in p_fake.items()})
            return run_analysis(source, archive)

    def discriminate(self, source, values, train_values=None, train_labels=None):
        self.calls.append(("discriminator", source))
        try:
            return execute(load_candidate(source), "discriminator", values=values,
                           train_values=train_values, train_labels=train_labels)
        except Exception as error:
            raise ExecutionError("discriminator", str(error)) from error


class FixtureAgent:
    def __init__(self, bodies):
        self.bodies = {role: iter(values) for role, values in bodies.items()}
        self.requests = []

    analysis_body = ("for key in fakes:\n"
                     "    print(key, fakes[key].shape, 'mean p_fake', round(float(p_fake[key].mean()), 3))")

    def request(self, role, request):
        self.requests.append((role, request))
        if request.get("mode") == "analysis":
            return {"tool_name": "submit_analysis", "arguments": json.dumps({"body": self.analysis_body}),
                    "rationale": "Trusted test fixture"}
        body = next(self.bodies[role], BASELINES[role])
        return {"tool_name": f"submit_{role}", "arguments": json.dumps({"body": body}),
                "rationale": "Trusted test fixture"}


class DealerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        # 24 samples: half go to D's training split, so test batches (2 x 12) still exceed 17.
        self.real = np.full((24, 100, 2), 4.0)

    def make_dealer(self, bodies, **options):
        self.agent = FixtureAgent(bodies)
        self.sandbox = FixtureSandbox()
        return Dealer(Config(cycles=1, **options), {"private-real": self.real}, root=self.root,
                      agent=self.agent, sandbox=self.sandbox)

    def run_dealer(self, dealer):
        with contextlib.redirect_stdout(io.StringIO()):
            return dealer.run()

    def test_alternation_selection_and_frozen_opponents(self):
        dealer = self.make_dealer({"discriminator": [GOOD_D, BASELINES["discriminator"]],
                                   "generator": [GOOD_G, BAD_G]})
        result = self.run_dealer(dealer)
        self.assertEqual(result["status"], "complete")
        self.assertEqual([role for role, _ in self.agent.requests],
                         ["discriminator", "discriminator", "generator", "generator"])
        events = result["events"]
        self.assertEqual([event["accepted"] for event in events], [True, False, True, False])
        self.assertEqual(result["current"]["discriminator"], events[0]["implementation"])
        self.assertEqual(result["current"]["generator"], events[2]["implementation"])
        for role in ("generator", "discriminator"):
            history = dealer.histories[role]
            saved = json.loads((history.path / "metadata.json").read_text())
            self.assertEqual(len(saved["implementations"]), 3)
            for record in saved["implementations"].values():
                self.assertTrue((history.path / record["file"]).is_file())
                self.assertTrue(record["evaluations"])
            # Every evaluation during a phase used the same opponent source hash.
            phase_evaluations = [evaluation
                for record in saved["implementations"].values()
                for evaluation in record["evaluations"] if evaluation["phase"] == role]
            self.assertEqual(len({item["opponent_revision"] for item in phase_evaluations}), 1)
        for _, request in self.agent.requests:
            serialized = json.dumps(request)
            self.assertNotIn("private-real", serialized)
            self.assertNotIn("values", serialized)
            self.assertNotIn("source", serialized)

    def test_separate_iteration_counts_and_analysis_rounds(self):
        dealer = self.make_dealer({"discriminator": [], "generator": [GOOD_G, BAD_G, GOOD_G]},
                                  n=1, d_iterations=1, g_iterations=3, analysis_rounds=2)
        result = self.run_dealer(dealer)
        phases = [event["phase"] for event in result["events"] if "accepted" in event]
        self.assertEqual(phases.count("discriminator"), 1)
        self.assertEqual(phases.count("generator"), 3)
        modes = [request.get("mode") for role, request in self.agent.requests if role == "generator"]
        self.assertEqual(modes.count("analysis"), 3 * 2)
        # Every G code request carries the analyses of its iteration, with their printed output.
        code_requests = [request for role, request in self.agent.requests
                         if role == "generator" and request.get("mode") != "analysis"]
        for request in code_requests:
            self.assertEqual([item["round"] for item in request["analyses"]], [1, 2])
            self.assertIn("mean p_fake", request["analyses"][0]["output"])
        history = dealer.histories["generator"]
        self.assertEqual(len(history.data["analyses"]), 6)
        self.assertTrue((history.path / history.data["analyses"][0]["output_file"]).is_file())

    def test_analysis_input_is_only_own_fakes_and_their_scores(self):
        dealer = self.make_dealer({"discriminator": [], "generator": [GOOD_G]},
                                  n=1, analysis_rounds=1)
        self.run_dealer(dealer)
        fakes, p_fake = self.sandbox.analysis_inputs[0]
        self.assertEqual(set(fakes), set(p_fake))
        for key, array in fakes.items():
            self.assertTrue(key.startswith("generator_"))
            self.assertEqual(array.shape[1:], (100, 2))
            self.assertEqual(p_fake[key].shape, (len(array),))
            self.assertTrue(np.all((p_fake[key] >= 0) & (p_fake[key] <= 1)))
            # The fixture's real samples are all 4.0; none may appear in the analysis input.
            self.assertFalse(np.any(np.all(array == 4.0, axis=(1, 2))))

    def test_analysis_errors_are_returned_as_text(self):
        source = self.root / "analysis.py"
        source.write_text("def analyze(fakes, p_fake):\n    print('before')\n    raise ValueError('BROKEN')\n")
        archive = self.root / "input.npz"
        np.savez(archive, fakes__g=np.zeros((2, 100, 2)), pfake__g=np.ones(2))
        text = run_analysis(source, archive)
        self.assertIn("before", text)
        self.assertIn("BROKEN", text)
        self.assertIn("raised an error", text)

    def test_analysis_output_is_truncated(self):
        source = self.root / "analysis.py"
        source.write_text("def analyze(fakes, p_fake):\n    print('x' * 10000)\n")
        archive = self.root / "input.npz"
        np.savez(archive, fakes__g=np.zeros((1, 100, 2)), pfake__g=np.ones(1))
        self.assertIn("truncated at 500", run_analysis(source, archive, limit=500))

    def test_analysis_prompt_shows_template_data_and_versions(self):
        workspace = ROOT / "agents" / "generator"
        history = self.root / "history"
        history.mkdir()
        (history / "own.py").write_text("def run(inputs):\n    return 'OWN_SOURCE'\n")
        metadata = {"current": "own", "implementations": {"own": {
            "version": 0, "file": "own.py", "status": "accepted", "evaluations": []}}}
        request = {"analysis_round": 1, "available": {"own": [50, 100, 2]},
                   "analyses": [{"round": 1, "script": "print(1)", "output": "EARLIER_OUTPUT"}]}
        prompt = agent_runner.build_analysis_prompt(request, workspace, history, metadata, "TOOL_RULES")
        for expected in ("def analyze(fakes: dict, p_fake: dict)", "TOOL_RULES", "own: fakes [50, 100, 2]",
                         "OWN_SOURCE", "EARLIER_OUTPUT"):
            self.assertIn(expected, prompt)
        self.assertNotIn("real", prompt.split("## Data passed")[1].split("##")[0].lower())

    def test_tied_candidates_are_rejected(self):
        dealer = self.make_dealer({"discriminator": [], "generator": []}, n=1)
        result = self.run_dealer(dealer)
        self.assertEqual([item["accepted"] for item in result["events"]], [False, False])
        self.assertAlmostEqual(result["events"][0]["evaluation"]["metrics"]["binary_cross_entropy"], np.log(2))

    def test_dealer_mixes_whole_samples_and_scores_matching_private_labels(self):
        class CaptureSandbox(FixtureSandbox):
            def __init__(self):
                super().__init__()
                self.generated = []
                self.received = []

            def generate(self, source, n, seed):
                # Unique coordinates trace every point of each fake sample through mixing.
                fake = -np.arange(1, n * 100 * 2 + 1, dtype=float).reshape(n, 100, 2)
                self.generated.append((n, seed, fake.copy()))
                return fake

            def discriminate(self, source, values, train_values=None, train_labels=None):
                self.received.append(values.copy())
                return np.where(values[:, 0, 0] < 0, 1 - 1e-8, 1e-8)

        class CaptureMetric(BinaryCrossEntropy):
            def __init__(self):
                self.labels = []
            def evaluate(self, labels, probabilities):
                self.labels.append(labels.copy())
                return super().evaluate(labels, probabilities)

        real_sets = {"first": np.arange(10, 1010, dtype=float).reshape(5, 100, 2),
                     "second": np.arange(2000, 2600, dtype=float).reshape(3, 100, 2)}
        sandbox, metric = CaptureSandbox(), CaptureMetric()
        dealer = Dealer(Config(cycles=1, n=1), real_sets, root=self.root,
                        agent=FixtureAgent({"discriminator": [], "generator": []}),
                        sandbox=sandbox, metric=metric)
        dealer.initialize()
        pair = {role: history.data["current"] for role, history in dealer.histories.items()}
        evaluation = dealer.evaluate(pair, 42, {"purpose": "test"})
        # BCE is clipped at p in [1e-6, 1 - 1e-6], so a perfect D scores -ln(1 - 1e-6).
        self.assertAlmostEqual(evaluation["metrics"][metric.name], -np.log1p(-1e-6))
        self.assertEqual(len(sandbox.received), 2)
        for index, (_, real) in enumerate(dealer.splits.values()):
            # G is called twice per dataset: training fakes for D, then test fakes.
            n, _, fake = sandbox.generated[2 * index + 1]
            batch, labels = sandbox.received[index], metric.labels[index]
            self.assertEqual(n, len(real))
            self.assertEqual(batch.shape, (2 * n, 100, 2))
            self.assertEqual(labels.shape, (2 * n,))  # Labels describe whole samples.
            np.testing.assert_array_equal(labels, (batch[:, 0, 0] < 0).astype(float))
            self.assertEqual(np.count_nonzero(labels == 0), n)
            self.assertEqual(np.count_nonzero(labels == 1), n)
            # Every sample appears once with all 100 coordinate pairs intact and in order.
            real_samples = batch[labels == 0]
            np.testing.assert_array_equal(real_samples[np.argsort(real_samples[:, 0, 0])],
                                          real[np.argsort(real[:, 0, 0])])
            fake_samples = batch[labels == 1]
            np.testing.assert_array_equal(fake_samples[np.argsort(-fake_samples[:, 0, 0])], fake)
        # Comparing candidates in one phase repeats the same hidden shuffle.
        dealer.evaluate(pair, 42, {"purpose": "repeat"})
        for first, repeated in zip(sandbox.received[:2], sandbox.received[2:]):
            np.testing.assert_array_equal(first, repeated)
        for role, history in dealer.histories.items():
            manifest = json.loads((history.path / "metadata.json").read_text())
            self.assertEqual(manifest["sample_shape"], [100, 2])
            self.assertNotIn(str(dealer.shuffle_secret), json.dumps(manifest))
            for record in manifest["implementations"].values():
                for item in record["evaluations"]:
                    self.assertNotIn("seed", item)
                    self.assertNotIn("labels", item)
        private = json.loads((dealer.private_path / "state.json").read_text())
        self.assertEqual(private["shuffle_secret"], dealer.shuffle_secret)

    def test_shuffle_cannot_be_reconstructed_from_public_seed(self):
        dealer = self.make_dealer({"discriminator": [], "generator": []}, n=1)
        dealer.initialize()
        pair = {role: history.data["current"] for role, history in dealer.histories.items()}
        batches = []
        discriminate = self.sandbox.discriminate
        def capture(source, values, *train):
            batches.append(values.copy())
            return discriminate(source, values, *train)
        self.sandbox.discriminate = capture
        dealer.shuffle_secret = 123456789
        dealer.evaluate(pair, 42, {"purpose": "first"})
        dealer.shuffle_secret = 987654321
        dealer.evaluate(pair, 42, {"purpose": "second"})
        # The public seed, generator and real data are identical, but order is private.
        self.assertFalse(np.array_equal(batches[0], batches[1]))

    def test_invalid_submissions_retry_without_publishing(self):
        dealer = self.make_dealer({
            "discriminator": ["return (", "return np.zeros(values.shape)", GOOD_D],
            "generator": [GOOD_G],
        }, n=1, retries=2)
        self.run_dealer(dealer)
        self.assertEqual([role for role, _ in self.agent.requests], ["discriminator"] * 3 + ["generator"])
        history = dealer.histories["discriminator"]
        self.assertEqual(len(history.data["failures"]), 2)
        self.assertEqual(len(list(history.path.glob("*.py"))), 2)
        self.assertIsNotNone(self.agent.requests[1][1]["previous_attempt"])

    def test_retry_exhaustion_preserves_incumbent_and_continues(self):
        dealer = self.make_dealer({"discriminator": ["raise ValueError('invalid')"] * 3,
                                   "generator": []}, n=1, retries=2)
        result = self.run_dealer(dealer)
        history = dealer.histories["discriminator"]
        self.assertEqual(result["status"], "complete")
        self.assertEqual(len(history.data["failures"]), 3)
        self.assertEqual(len(history.data["implementations"]), 1)
        self.assertEqual(history.data["implementations"][history.data["current"]]["status"], "baseline")

    def test_runtime_evaluation_failure_is_recorded_and_retried(self):
        body = "if len(values) > 17:\n    raise ValueError('evaluation failure')\nreturn np.full(len(values), 0.5)"
        dealer = self.make_dealer({"discriminator": [body, GOOD_D], "generator": []}, n=1, retries=1)
        self.run_dealer(dealer)
        statuses = [record["status"] for record in dealer.histories["discriminator"].data["implementations"].values()]
        self.assertIn("evaluation_failed", statuses)
        self.assertIn("accepted", statuses)

    def test_opponent_errors_are_private(self):
        body = "if np.max(values) > 1e6:\n    raise ValueError('PRIVATE_OPPONENT_DETAIL')\n" + GOOD_D
        extreme = "return Outputs(total=np.full((inputs.n, 100, 2), 1e20))"
        dealer = self.make_dealer({"discriminator": [body], "generator": [extreme, GOOD_G]}, n=1, retries=1)
        result = self.run_dealer(dealer)
        self.assertIn("PRIVATE_OPPONENT_DETAIL", json.dumps(result))
        self.assertNotIn("PRIVATE_OPPONENT_DETAIL", json.dumps(dealer.histories["generator"].data))
        self.assertNotIn("PRIVATE_OPPONENT_DETAIL", json.dumps(self.agent.requests[-1]))

    def test_history_tampering_is_detected(self):
        dealer = self.make_dealer({"discriminator": [], "generator": []}, n=1)
        dealer.initialize()
        history = dealer.histories["generator"]
        key = history.data["current"]
        history.source(key).write_text("# changed")
        with self.assertRaisesRegex(RuntimeError, "modified"):
            history.source(key)

    def test_explicit_cycle_count_and_invalid_hyperparameters(self):
        for kwargs in ({"cycles": 0}, {"cycles": 1, "n": 0}, {"cycles": 1, "retries": -1}):
            with self.assertRaises(ValueError):
                Config(**kwargs)
        agent = FixtureAgent({"discriminator": [], "generator": []})
        dealer = Dealer(Config(cycles=2, n=1), {"x": self.real}, root=self.root,
                        agent=agent, sandbox=FixtureSandbox())
        self.run_dealer(dealer)
        self.assertEqual([role for role, _ in agent.requests], ["discriminator", "generator"] * 2)

    def test_dataset_formats_and_shape_validation(self):
        single = self.root / "single.npy"
        multiple = self.root / "multiple.npz"
        np.save(single, self.real)
        np.savez(multiple, first=self.real, second=np.zeros((3, 100, 2)))
        self.assertEqual(len(load_datasets([single, multiple])), 3)
        for values in (np.zeros((2, 2)), np.zeros((2, 99, 2)), np.zeros((2, 100, 3)),
                       np.zeros(2), np.empty((0, 100, 2)), np.full((2, 100, 2), np.nan)):
            with self.subTest(shape=values.shape):
                with self.assertRaises(ValueError):
                    validate_datasets({"invalid": values})

    def test_metric_extension(self):
        class CustomMetric:
            name = "custom_metric"
            def evaluate(self, labels, probabilities):
                return float(np.mean((labels - probabilities) ** 2))
            def objective(self, role, score):
                return score if role == "discriminator" else -score
        dealer = Dealer(Config(cycles=1, n=1), {"x": self.real}, root=self.root,
                        metric=CustomMetric(), agent=FixtureAgent({"generator": [], "discriminator": []}),
                        sandbox=FixtureSandbox())
        result = self.run_dealer(dealer)
        self.assertEqual(result["metric"], "custom_metric")
        self.assertEqual(result["events"][0]["evaluation"]["metrics"], {"custom_metric": 0.25})

    def test_submission_requires_runtime_validation(self):
        result = submit_python(json.dumps({"kind": "generator", "body": BASELINES["generator"]}),
                               self.root / "unvalidated", template_dir=ROOT / "agents/generator")
        self.assertFalse(result["ok"])
        self.assertFalse((self.root / "unvalidated").exists())

    def test_discriminator_requires_one_probability_per_whole_sample(self):
        for shape in ("values.shape", "values.shape[:2]", "(len(values) * 100,)"):
            with self.subTest(output_shape=shape):
                source = self.root / "wrong.py"
                source.write_text(build_source(Submission(kind="discriminator", body=f"return np.full({shape}, 0.5)"),
                                               ROOT / "agents/discriminator"))
                with self.assertRaises(ValueError):
                    execute(load_candidate(source), "discriminator", values=np.zeros((3, 100, 2)))

    def test_generator_requires_100_coordinate_pairs_per_sample(self):
        for shape in ("(inputs.n, 2)", "(inputs.n, 99, 2)", "(inputs.n, 100, 3)", "(inputs.n * 100, 2)"):
            with self.subTest(output_shape=shape):
                source = self.root / "wrong_generator.py"
                source.write_text(build_source(Submission(kind="generator", body=f"return Outputs(total=np.zeros({shape}))"),
                                               ROOT / "agents/generator"))
                with self.assertRaises(ValueError):
                    execute(load_candidate(source), "generator", n=3, seed=42)

    def test_baselines_preserve_single_sample_batch_dimensions(self):
        for role in ("generator", "discriminator"):
            source = self.root / f"{role}.py"
            source.write_text(build_source(Submission(kind=role, body=BASELINES[role]), ROOT / "agents" / role))
            result = execute(load_candidate(source), role, n=1, seed=42, values=np.zeros((1, 100, 2)))
            self.assertEqual(result.shape, (1, 100, 2) if role == "generator" else (1,))

    def test_sandbox_mounts_only_candidate_and_no_network(self):
        source = self.root / "candidate.py"
        source.write_text("# trusted fixture")
        commands = []
        def fake_run(command, **kwargs):
            commands.append(command)
            if command[1] == "run":
                mount = next(value for value in command if "target=/output" in value)
                output = Path(mount.split("source=", 1)[1].split(",target=", 1)[0])
                np.save(output / "result.npy", np.zeros((3, 100, 2)))
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        with patch("Dealer.subprocess.run", side_effect=fake_run):
            result = DockerSandbox(Config(cycles=1)).generate(source, 3, 42)
        command = commands[0]
        self.assertEqual(command[command.index("--network") + 1], "none")
        self.assertIn("--read-only", command)
        self.assertIn("no-new-privileges", command)
        self.assertFalse(any(".env" in item or "/agents/" in item for item in command))
        self.assertEqual(commands[-1][:3], ["docker", "rm", "--force"])
        self.assertEqual(result.shape, (3, 100, 2))

    def test_sandbox_timeout_removes_container(self):
        source = self.root / "candidate.py"
        source.write_text("# trusted fixture")
        with patch("Dealer.subprocess.run", side_effect=[
            subprocess.TimeoutExpired("docker run", 1), SimpleNamespace(returncode=0),
        ]) as run:
            with self.assertRaises(ExecutionError):
                DockerSandbox(Config(cycles=1)).validate(source, "generator")
        self.assertEqual(run.call_args_list[-1].args[0][:3], ["docker", "rm", "--force"])

    def test_agent_command_uses_json_stdin_without_shell(self):
        response = {"tool_name": "submit_generator", "arguments": '{"body":"return Outputs(total=np.zeros((inputs.n, 100, 2)))"}'}
        with patch("Dealer.subprocess.run", return_value=SimpleNamespace(
            returncode=0, stdout=json.dumps(response), stderr=""
        )) as run:
            self.assertEqual(DockerAgent(Config(cycles=1)).request("generator", {"role": "generator"}), response)
        self.assertEqual(run.call_args.args[0][:4], ["docker", "exec", "-i", "agent-generator"])
        self.assertEqual(json.loads(run.call_args.kwargs["input"]), {"role": "generator"})
        self.assertNotIn("shell", run.call_args.kwargs)

    def test_no_docker_means_no_host_fallback(self):
        with patch("Dealer.shutil.which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "no host execution fallback"):
                preflight(Config(cycles=1))

    def test_returned_array_header_is_checked_before_loading(self):
        source = self.root / "candidate.py"
        source.write_text("# trusted fixture")
        def fake_run(command, **kwargs):
            if command[1] == "run":
                mount = next(value for value in command if "target=/output" in value)
                output = Path(mount.split("source=", 1)[1].split(",target=", 1)[0])
                with (output / "result.npy").open("wb") as stream:
                    np.lib.format.write_array_header_1_0(stream, {
                        "descr": "<f8", "fortran_order": False, "shape": (10**12, 100, 2),
                    })
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        with patch("Dealer.subprocess.run", side_effect=fake_run), patch("Dealer.np.load") as load:
            with self.assertRaises(ExecutionError):
                DockerSandbox(Config(cycles=1)).generate(source, 3, 42)
            load.assert_not_called()

    def test_model_runner_only_sends_own_history_and_custom_tool(self):
        workspace = self.root / "generator"
        history = workspace / "history" / "test"
        history.mkdir(parents=True)
        # A scored version is shown to the agent as its submitted body.
        (history / "own.py").write_text("def run(inputs):\n    return 'OWN_SOURCE'\n")
        (history / "metadata.json").write_text(json.dumps({"current": "own", "implementations": {"own": {
            "version": 0, "file": "own.py", "status": "accepted", "evaluations": []}}}))
        peer = self.root / "discriminator"
        peer.mkdir()
        (peer / "private.py").write_text("# PRIVATE_PEER_SOURCE")
        module = __import__("agents.generator.tool_generator", fromlist=["GENERATOR_TOOL"])
        arguments = json.dumps({"body": BASELINES["generator"]})
        reasoning = "D flags every fake, so I add spread to the samples to look less degenerate."
        submitted = json.dumps({"rationale": reasoning, "body": BASELINES["generator"]})
        message = SimpleNamespace(content=None, tool_calls=[SimpleNamespace(
            function=SimpleNamespace(name="submit_generator", arguments=submitted)
        )])
        with patch.object(agent_runner, "OpenAI") as client_class, \
             patch.object(agent_runner.importlib, "import_module", return_value=module), \
             patch.dict(os.environ, {"OPENLLM_API_KEY": "test-key", "OPENLLM_MODEL": "test-model"}), \
             patch.object(sys, "path", list(sys.path)):
            client = client_class.return_value
            client.chat.completions.create.return_value = SimpleNamespace(choices=[SimpleNamespace(message=message)])
            response = agent_runner.run_turn({"role": "generator", "history_dir": "history/test",
                                               "api_timeout": 30}, workspace=workspace)
            kwargs = client.chat.completions.create.call_args.kwargs
        # The rationale is split off: the Dealer receives only the body, plus the reasoning.
        self.assertEqual(response["arguments"], arguments)
        self.assertEqual(response["rationale"], reasoning)
        parameters = kwargs["tools"][0]["function"]["parameters"]
        self.assertEqual(parameters["required"][0], "rationale")
        self.assertEqual(list(parameters["properties"])[0], "rationale")
        self.assertIn("OWN_SOURCE", json.dumps(kwargs["messages"]))
        self.assertNotIn("PRIVATE_PEER_SOURCE", json.dumps(kwargs["messages"]))
        self.assertEqual(kwargs["tools"][0]["function"]["name"], "submit_generator")
        self.assertTrue(kwargs["tools"][0]["function"]["strict"])
        self.assertNotIn("type", kwargs["tools"][0]["function"])

    def test_model_runner_refuses_turns_without_reasoning(self):
        message = SimpleNamespace(content=None)
        with self.assertRaisesRegex(ValueError, "Missing reasoning"):
            agent_runner.split_rationale(json.dumps({"rationale": " ", "body": "return 1"}), message)
        with self.assertRaisesRegex(ValueError, "Missing reasoning"):
            agent_runner.split_rationale(json.dumps({"body": "return 1"}), message)
        # Free text is accepted as a fallback for servers that ignore the schema.
        fallback = SimpleNamespace(content="Free-text reasoning from a server that ignores the schema.")
        arguments, rationale = agent_runner.split_rationale(json.dumps({"body": "return 1"}), fallback)
        self.assertEqual(json.loads(arguments), {"body": "return 1"})
        self.assertIn("Free-text reasoning", rationale)

    def test_model_runner_rejects_history_outside_workspace(self):
        with self.assertRaisesRegex(ValueError, "History must belong"):
            agent_runner.run_turn({"role": "generator", "history_dir": "../other"}, workspace=self.root)

    def test_command_runner_timeout_and_json_passthrough(self):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            result = run_command([sys.executable, "-c", "import sys; print(sys.stdin.read())"], '{"ok":true}', 5)
            timed_out = run_command([sys.executable, "-c", "import time; time.sleep(10)"], "", 0.05)
        self.assertEqual(result, 0)
        self.assertEqual(json.loads(stdout.getvalue()), {"ok": True})
        self.assertEqual(timed_out, 124)
        self.assertIn("timeout", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
