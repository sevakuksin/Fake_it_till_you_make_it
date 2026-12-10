"""One model turn, invoked by Dealer using docker exec and a JSON stdin/stdout."""

import ast
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

from openai import OpenAI


FUNCTION = {"generator": "run", "discriminator": "_discriminate"}
# Reasoning is a required field INSIDE the tool call. With a forced tool_choice most
# OpenAI-compatible servers return no free text (message.content is None), so reasoning
# written "next to" the call was silently empty. Listing it first in the schema also makes
# the model write its reasoning before the code.
RATIONALE_HELP = {
    "code": ("Write this FIRST, in 2-6 sentences: what the feedback (and any analyses) of your "
             "earlier versions tell you, your hypothesis for what your opponent detects or misses, "
             "and exactly what this version changes and why you expect it to lower objective_loss."),
    "analysis": ("Write this FIRST, in 1-4 sentences: what you want to find out from your fakes "
                 "and D's scores, and how the answer should guide your next generator."),
}
MIN_RATIONALE_CHARS = 40


def with_rationale(parameters: dict, mode: str) -> dict:
    """Return a copy of the tool's JSON schema with a required leading 'rationale' field."""
    return {
        **parameters,
        "properties": {"rationale": {"type": "string", "description": RATIONALE_HELP[mode]},
                       **parameters.get("properties", {})},
        "required": ["rationale", *[name for name in parameters.get("required", []) if name != "rationale"]],
    }


def split_rationale(arguments: str, message) -> tuple[str, str]:
    """Separate the rationale from the code arguments, and refuse a turn without reasoning.

    Raising here makes the Dealer count the attempt as failed and retry it with this error,
    which is how reasoning is enforced. Free text (message.content) is used only as a fallback
    for servers that ignore the schema.
    """
    try:
        values = json.loads(arguments)
    except ValueError as error:
        raise ValueError(f"Tool arguments are not valid JSON: {error}") from error
    if not isinstance(values, dict):
        raise ValueError("Tool arguments must be a JSON object")
    rationale = values.pop("rationale", "")
    rationale = rationale.strip() if isinstance(rationale, str) else ""
    if len(rationale) < MIN_RATIONALE_CHARS:
        fallback = (message.content or "").strip() if isinstance(message.content, str) else ""
        rationale = fallback if len(fallback) >= MIN_RATIONALE_CHARS else rationale
    if len(rationale) < MIN_RATIONALE_CHARS:
        raise ValueError(
            "Missing reasoning: fill the 'rationale' field (at least "
            f"{MIN_RATIONALE_CHARS} characters) with what you learned from your earlier versions "
            "and why this submission should do better.")
    return json.dumps(values), rationale
# Statuses of versions that ran successfully (rejected ones included: they carry a score).
SCORED = ("baseline", "accepted", "rejected")


def submitted_body(path: Path, role: str) -> str:
    """Return only the body the agent submitted, not the fixed template around it."""
    source = path.read_text()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == FUNCTION[role]:
            return "\n".join(ast.unparse(statement) for statement in node.body)
    return source


def summarize_feedback(role: str, feedback: dict | None) -> str:
    """Plain counts only. Detailed diagnostics stay in the history for the human report."""
    if not feedback:
        return "no feedback recorded"
    if role == "discriminator":
        real, fake = feedback.get("accuracy_on_real"), feedback.get("accuracy_on_fake")
        return (f"correct on real samples: {real:.0%}, correct on fake samples: {fake:.0%}"
                if real is not None and fake is not None else "no feedback recorded")
    items = feedback.get("own_fakes", [])
    caught = sum(item.get("caught_by_D", 0) for item in items)
    total = sum(item.get("n", 0) for item in items)
    if not total:
        return "no feedback recorded"
    text = f"D flagged {caught} of your {total} fakes as fake"
    quantiles = [item.get("p_fake_quantiles_10_50_90") for item in items if item.get("p_fake_quantiles_10_50_90")]
    if len(quantiles) == 1:
        low, median, high = quantiles[0]
        text += f"; D's P(fake) on your fakes: median {median}, 10-90% range {low}-{high}"
    return text


def version_history(role: str, history: Path, metadata: dict) -> str:
    records = sorted((metadata.get("implementations") or {}).items(), key=lambda kv: kv[1].get("version", 0))
    current = metadata.get("current")
    blocks = []
    for key, record in records:
        if record.get("status") not in SCORED:
            continue  # failed versions are not shown; the last failure is reported separately
        path = history / record["file"]
        if not path.is_file():
            continue
        evaluation = next((item for item in reversed(record.get("evaluations", []))), {})
        loss = evaluation.get("objective_loss")
        lines = [f"### {record['file']}" + ("   <-- CURRENT (yours to improve)" if key == current else ""),
                 f"status: {record['status']}",
                 f"objective_loss: {loss:.4g} (lower is better)" if loss is not None else "objective_loss: n/a",
                 f"feedback: {summarize_feedback(role, evaluation.get('feedback'))}"]
        if record.get("decision_reason"):
            lines.append(f"decision: {record['decision_reason']}")
        if record.get("rationale"):
            lines.append(f"your rationale then: {record['rationale'][:400]}")
        lines.append("```python\n" + submitted_body(path, role) + "\n```")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) or "(none yet)"


def build_prompt(role: str, request: dict, workspace: Path, history: Path, metadata: dict, tool_description: str) -> str:
    template = workspace / f"template_{role}.py"
    parts = [
        f"## The file you write\nYou write only the body of `{FUNCTION[role]}` in this fixed template. "
        "The body is pasted in place of the `raise NotImplementedError` line. It MUST end with a `return` "
        "statement; a body that falls off the end returns None and fails validation.",
        "```python\n" + (template.read_text() if template.is_file() else "(template not available)") + "\n```",
        f"## Submission rules\n{tool_description}",
        f"## Your versions so far (oldest first)\n{version_history(role, history, metadata)}",
    ]
    analyses = request.get("analyses") or []
    if analyses:
        parts.append("## Your analyses of your own fakes (this iteration)\n" + format_analyses(analyses))
    previous = request.get("previous_attempt")
    if previous:
        error = (previous.get("error") or "")[-1500:]
        code = previous.get("arguments") or ""
        try:
            code = json.loads(code).get("body", code)
        except (ValueError, AttributeError):
            pass
        parts.append("## Your last attempt FAILED - fix this first\n"
                     f"Error:\n```\n{error}\n```\nThe code you submitted:\n```python\n{code}\n```")
    parts.append(f"## Now\nCycle {request.get('cycle')}, iteration {request.get('iteration')}, "
                 f"attempt {request.get('attempt', 0) + 1}. Submit a changed body that you expect to lower "
                 "objective_loss relative to the CURRENT version.")
    return "\n\n".join(parts)


def format_analyses(analyses: list[dict]) -> str:
    return "\n\n".join(
        f"### Analysis round {item['round']}\n```python\n{item['script']}\n```\nPrinted output:\n```\n{item['output']}\n```"
        for item in analyses)


def build_analysis_prompt(request: dict, workspace: Path, history: Path, metadata: dict, tool_description: str) -> str:
    template = workspace / "template_analysis.py"
    available = request.get("available") or {}
    parts = [
        "## This turn: ANALYSIS, not generator code\n"
        "Write a script that inspects your own earlier fakes and the discriminator's P(fake) for each "
        "of them. Its printed output will be shown to you when you next write the generator. Use it "
        "to find out what makes D flag your samples, e.g. how flagged and unflagged fakes differ.",
        "## The file you write\nYou write only the body of `analyze` in this template:",
        "```python\n" + (template.read_text() if template.is_file() else "(template not available)") + "\n```",
        f"## Submission rules\n{tool_description}",
        "## Data passed to analyze (version: array shape)\n"
        + "\n".join(f"- {key}: fakes {shape}" for key, shape in available.items()),
        f"## Your generator versions so far (oldest first)\n{version_history('generator', history, metadata)}",
    ]
    if request.get("analyses"):
        parts.append("## Your earlier analyses this iteration\n" + format_analyses(request["analyses"]))
    parts.append(f"## Now\nAnalysis round {request.get('analysis_round')}: submit the body of analyze.")
    return "\n\n".join(parts)


def run_turn(request: dict, workspace: Path = Path("/work")) -> dict:
    role = request["role"]
    if role not in ("generator", "discriminator"):
        raise ValueError("Unknown agent role")
    history = (workspace / request["history_dir"]).resolve()
    if not history.is_relative_to(workspace.resolve()):
        raise ValueError("History must belong to this agent's workspace")
    sys.path.insert(0, str(workspace))
    tool_module = importlib.import_module(f"tool_{role}")
    mode = request.get("mode", "code")
    if mode == "analysis" and role != "generator":
        raise ValueError("Only the generator agent has an analysis turn")
    schema = getattr(tool_module, "ANALYSIS_TOOL" if mode == "analysis" else f"{role.upper()}_TOOL")
    tool = {"type": "function", "function": {key: value for key, value in schema.items() if key != "type"}}
    tool["function"]["parameters"] = with_rationale(schema["parameters"], mode)
    packages = sorted(f"{item.metadata['Name']}=={item.version}" for item in importlib.metadata.distributions())
    metadata = json.loads((history / "metadata.json").read_text())
    client = OpenAI(
        api_key=os.getenv("OPENLLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENLLM_BASE_URL") or os.getenv("OPENAI_BASE_URL")
        or "https://openllm.scilifelab.se/api",
        timeout=request["api_timeout"], max_retries=0,
    )
    model = os.getenv("OPENLLM_MODEL") or os.getenv("OPENAI_MODEL")
    if not model:
        available = client.models.list().data
        if not available:
            raise RuntimeError("The configured API exposes no models")
        model = available[0].id
    system = (
        f"You are the {role} agent in an adversarial simulation. "
        "Your only action is to submit a Python implementation through your custom tool. "
        "Return exactly one tool call. Fill its 'rationale' field first (your reasoning), then "
        "the code. Your submitted code runs offline "
        "in a fresh container; no network, package installation, training files, "
        "opponent code, environment secrets or persistent state are available. "
        "Use only the Python standard library and installed packages listed below. "
        "Each sample contains 100 pairs of coordinates from a 2D distribution. "
        "G returns shape (n, 100, 2), where n is the number of whole samples; "
        "D receives shape (n, 100, 2) and returns shape (n,), one probability "
        "that each whole 100-point sample is fake. Do not classify individual points. "
        "Lower objective_loss is better. Scores from different opponent revisions "
        "are not directly comparable. Learn from your own versions and their feedback. "
        "Keep code deterministic for a generator seed and for discriminator inputs. "
        "Each turn, submit a CHANGED implementation that you expect to lower your objective_loss "
        "relative to the CURRENT version; resubmitting identical code is rejected. "
        "You cannot run code yourself: reason from the feedback of your earlier versions. "
        "Installed packages: " + ", ".join(packages)
    )
    # Earlier versions appended a hard-coded real sample here, but the continuation lines were
    # separate string statements, so nothing reached the prompt. D now receives labelled
    # training data at run time instead (inside the sandbox), so the agent never sees raw data.
    if role == "discriminator":
        system += (
            " Your function receives a labelled training set (train_values, train_labels; "
            "0 = real, 1 = fake from the current generator) and may fit any model on it at "
            "run time. Feedback reports how often you were right on real and on fake samples."
        )
    else:
        system += (
            " Feedback reports how many of your fakes D flagged as fake and how confident it was. "
            "You never see real data or D's code. Before each generator update you may get an "
            "analysis turn: a script you write that runs on your own fakes and D's score for each."
        )
    reply = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": (
                build_analysis_prompt(request, workspace, history, metadata, schema.get("description", ""))
                if mode == "analysis" else
                build_prompt(role, request, workspace, history, metadata, schema.get("description", "")))},
        ],
        tools=[tool],
        tool_choice={"type": "function", "function": {"name": schema["name"]}},
    )
    message = reply.choices[0].message
    calls = message.tool_calls or []
    if len(calls) != 1 or calls[0].function.name != schema["name"]:
        raise ValueError("Agent must call its own submission tool exactly once")
    arguments, rationale = split_rationale(calls[0].function.arguments, message)
    return {"tool_name": calls[0].function.name, "arguments": arguments, "rationale": rationale}


def main():
    print(json.dumps(run_turn(json.load(sys.stdin))))


if __name__ == "__main__":
    main()
