"""Build submissions; Dealer supplies runtime validation in an offline container."""

import ast
import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from textwrap import indent
from typing import Literal

from pydantic import BaseModel, ConfigDict


class Implementation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    body: str


class Submission(Implementation):
    kind: Literal["generator", "discriminator"]


RuntimeValidator = Callable[[Path, str], None]


def build_source(submission: Submission, template_dir: str | Path) -> str:
    tree = ast.parse((Path(template_dir) / f"template_{submission.kind}.py").read_text())
    function_name = "run" if submission.kind == "generator" else "_discriminate"
    implementation = ast.parse("def implementation():\n" + indent(submission.body, "    "))
    target = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == function_name
    )
    target.body = implementation.body[0].body
    source = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
    compile(source, f"{submission.kind}.py", "exec")
    return source


def submit_python(
    arguments: str,
    output_dir: str | Path,
    *,
    template_dir: str | Path,
    validator: RuntimeValidator | None = None,
    filename: str | None = None,
) -> dict:
    """Publish only after syntax and isolated runtime validation both succeed."""
    if validator is None:
        return {"ok": False, "error": "Dealer must supply an isolated runtime validator"}
    try:
        submission = Submission.model_validate_json(arguments)
        if filename is not None and (
            not re.fullmatch(r"[a-z0-9_]+\.py", filename)
            or not filename.startswith(submission.kind + "_")
        ):
            raise ValueError("Filename must be a plain role-prefixed Python filename")
        source = build_source(submission, template_dir)
        with tempfile.TemporaryDirectory(prefix="dealer-validation-") as temporary:
            candidate = Path(temporary) / f"{submission.kind}.py"
            candidate.write_text(source)
            validator(candidate, submission.kind)
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        if filename is None:
            version = 0
            while (destination / f"{submission.kind}_v{version:03d}.py").exists():
                version += 1
            filename = f"{submission.kind}_v{version:03d}.py"
        path = destination / filename
        # Exclusive creation preserves earlier revisions, including on accidental reuse.
        with path.open("x") as artifact:
            artifact.write(source)
        return {"ok": True, "path": str(path.resolve())}
    except (ValueError, SyntaxError, OSError, RuntimeError) as error:
        return {"ok": False, "error": str(error)}


def build_analysis_source(body: str, template: str | Path) -> str:
    """Paste an analysis body into template_analysis.py, keeping the template's docstring."""
    tree = ast.parse(Path(template).read_text())
    target = next(node for node in tree.body
                  if isinstance(node, ast.FunctionDef) and node.name == "analyze")
    implementation = ast.parse("def implementation():\n" + indent(body, "    "))
    docstring = target.body[:1] if ast.get_docstring(target) else []
    target.body = docstring + implementation.body[0].body
    source = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
    compile(source, "analysis.py", "exec")
    return source
