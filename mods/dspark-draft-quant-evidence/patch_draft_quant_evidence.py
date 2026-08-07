#!/usr/bin/env python3
"""Make the DSpark draft state its own resolved quantization, per stage.

The 0731 runtime resolves the draft's expert quantization but never says so.
`DeepseekV4FP8Config.get_quant_method` picks `Mxfp4MoEMethod` or
`ModelOptNvFp4FusedMoE` per layer and logs nothing, and every nearby message is
`logger.info_once`, so the target's identical lines suppress the draft's. The
result is a log in which the draft's path is simply absent -- unprovable either
way, which is exactly the state the evidence gate must refuse.

This mod injects TWO read-only passes into the draft's own `load_weights`,
where the model being described is unambiguously the draft: a capture
immediately BEFORE `self._finalize_moe()` -- which drops the parameters the
packing geometry is read from -- and a report immediately after it, so a
reported stage is one that finalized successfully.

The injected code lives in `evidence_method.py` as real importable source, so
the tests exercise what actually gets injected rather than a copy of it. ONLY
the function bodies are injected: anything defined beside them in that file
would be an undefined global inside dspark.py, and `compile()` cannot see
that -- so the methods must be self-contained.

It reads already-constructed attributes and formats strings. It selects no
kernel, changes no dtype, and moves no weight -- DSpark behaviour is identical
with and without it.

Idempotence is decided by PARSING the file, not by searching it. A substring
test accepts "the exact method, plus anything else", so the method is located as
a syntax node and checked for:

  * uniqueness   -- exactly one definition anywhere in the file;
  * placement    -- a direct member of the class that defines `load_weights`,
                    with exactly one call that is a STATEMENT of that method's
                    body (not nested in a branch or loop), positioned
                    immediately after `self._finalize_moe()` and before the
                    draft-loaded summary. Reporting before the MoE is finalized
                    would describe half-built layers, so adjacency is part of
                    the contract rather than an accident of insertion;
  * exact slice  -- its source segment must equal `evidence_method.py`, so
                    content grafted onto its body is rejected;
  * boundaries   -- the name may appear exactly twice in the file, the
                    definition and its call, so an appended duplicate or a
                    stray second call site cannot hide alongside a correct one.

Anything else is reported as PARTIAL and refused rather than mistaken for done.
The result is compiled before anything is written, and the write is an atomic
same-directory replace.

Usage:
    patch_draft_quant_evidence.py --check <vllm-models-deepseek_v4-dir>
    patch_draft_quant_evidence.py <vllm-models-deepseek_v4-dir>

Exit codes:
    0  applied, or already correctly applied
    1  refused: anchor missing/ambiguous, partial prior state, or bad result
    2  usage error
"""

from __future__ import annotations

import argparse
import ast
import os
import sys
import tempfile
import textwrap
from pathlib import Path

PREFIX = "[dspark-draft-quant-evidence]"
METHOD_NAME = "_log_draft_quant_evidence"
CAPTURE_NAME = "_capture_draft_quant_evidence"
METHOD_NAMES = (CAPTURE_NAME, METHOD_NAME)
CALL_LINE = f"        self.{METHOD_NAME}()\n"
CAPTURE_LINE = f"        self.{CAPTURE_NAME}()\n"
ANCHOR = "        self._finalize_moe()\n"
CLASS_ANCHOR = "    def load_weights(self"
INSERT_BEFORE = "\n    def _finalize_moe(self)"

MOD_DIR = Path(__file__).resolve().parent
METHOD_SOURCE_FILE = MOD_DIR / "evidence_method.py"

CLEAN, PATCHED, PARTIAL = "CLEAN", "PATCHED", "PARTIAL"


class Refused(Exception):
    """The file is not in a state this patcher may act on."""


def method_text() -> str:
    """The exact method body to inject, indented into a class."""
    try:
        source = METHOD_SOURCE_FILE.read_text()
    except OSError as exc:  # pragma: no cover - packaging error
        raise Refused(f"cannot read {METHOD_SOURCE_FILE}: {exc}") from exc

    first = f"def {METHOD_NAMES[0]}(self) -> None:"
    if first not in source:
        raise Refused(f"{METHOD_SOURCE_FILE} no longer defines {METHOD_NAMES[0]}")
    for name in METHOD_NAMES:
        if f"def {name}(self) -> None:" not in source:
            raise Refused(f"{METHOD_SOURCE_FILE} no longer defines {name}")

    body = source[source.index(first) :].rstrip("\n") + "\n"
    indented = "".join(
        ("    " + line if line.strip() else line.lstrip(" ")) + "\n"
        for line in body.splitlines()
    )
    return "\n" + indented


def expected_method_source(name: str) -> str:
    """One method as written in evidence_method.py, un-indented."""
    source = METHOD_SOURCE_FILE.read_text()
    marker = f"def {name}(self) -> None:"
    if marker not in source:
        raise Refused(f"{METHOD_SOURCE_FILE} no longer defines {name}")
    body = source[source.index(marker) :]
    for other in METHOD_NAMES:
        cut = f"\n\ndef {other}(self) -> None:"
        if other != name and cut in body:
            body = body[: body.index(cut)]
    return body.strip("\n")


def _is_self_call(node: ast.AST, name: str) -> bool:
    """A call of the form ``self.<name>(...)``, receiver included.

    Matching on the attribute alone would let another object's method stand in
    for ours: `other._finalize_moe()` immediately before the report would
    satisfy the adjacency rule while the REAL finalization still ran
    afterwards, so the report would describe half-built layers.
    """
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == name
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "self"
    )


def _target_class(tree: ast.Module) -> ast.ClassDef | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and any(
            isinstance(child, ast.FunctionDef) and child.name == "load_weights"
            for child in node.body
        ):
            return node
    return None


def inspect(text: str) -> tuple[str, str]:
    """(state, reason) decided by PARSING the file, not by substring search.

    Both injected methods must be present exactly once, in the instrumented
    class, byte-identical to evidence_method.py, and their calls must BRACKET
    `self._finalize_moe()`: capture immediately before it, report immediately
    after it and before the draft-loaded summary. That ordering is the
    contract, not an accident -- finalization drops the parameters the capture
    reads, and reporting after it is what makes a reported stage one that
    finalized successfully.
    """
    mentions = {name: text.count(name) for name in METHOD_NAMES}
    if not any(mentions.values()):
        return CLEAN, "no instrumentation present"

    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return PARTIAL, f"the file does not parse ({exc})"

    target_class = _target_class(tree)
    if target_class is None:
        return PARTIAL, "no class defining load_weights was found"

    for name in METHOD_NAMES:
        defs = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == name
        ]
        if len(defs) != 1:
            return PARTIAL, f"{len(defs)} definitions of {name} (expected 1)"
        if defs[0] not in target_class.body:
            return PARTIAL, f"{name} is not a method of the instrumented class"
        # ast.get_source_segment starts at `def`, so decorators sit OUTSIDE the
        # slice compared below: an added @staticmethod would leave the body
        # byte-identical while breaking every `self.<name>()` call site.
        if defs[0].decorator_list:
            decorators = ", ".join(
                ast.unparse(d) if hasattr(ast, "unparse") else "<decorator>"
                for d in defs[0].decorator_list
            )
            return (
                PARTIAL,
                f"{name} carries decorator(s) @{decorators}; this mod injects a "
                "plain method and the calls assume one",
            )
        # get_source_segment starts at the `def` keyword, so the first line
        # carries no indentation while the rest do; pad it back before
        # dedenting or the common prefix is empty and nothing is stripped.
        segment = ast.get_source_segment(text, defs[0]) or ""
        padded = " " * defs[0].col_offset + segment
        if textwrap.dedent(padded).strip("\n") != expected_method_source(name):
            return (
                PARTIAL,
                f"the injected {name} differs from evidence_method.py (stale, "
                "edited, or with content appended to its body)",
            )

    load_weights = next(
        child
        for child in target_class.body
        if isinstance(child, ast.FunctionDef) and child.name == "load_weights"
    )

    def _self_call_indices(name: str) -> list[int]:
        return [
            index
            for index, stmt in enumerate(load_weights.body)
            if isinstance(stmt, ast.Expr) and _is_self_call(stmt.value, name)
        ]

    def _self_call_index(name: str) -> int | None:
        found = _self_call_indices(name)
        return found[0] if found else None

    for name in METHOD_NAMES:
        calls = [
            node for node in ast.walk(load_weights) if _is_self_call(node, name)
        ]
        if len(calls) != 1:
            return PARTIAL, f"{len(calls)} calls to {name} in load_weights (expected 1)"
        if _self_call_index(name) is None:
            return (
                PARTIAL,
                f"the call to {name} is nested inside load_weights rather than a "
                "statement of its body",
            )

    # Count EVERY finalization, nested ones included. Scanning only the direct
    # body statements would miss a `self._finalize_moe()` inside an `if` after
    # the report: adjacency would still hold around the first call while the
    # run finalized a second time, after the geometry had already been read.
    all_finalize_calls = [
        node for node in ast.walk(load_weights) if _is_self_call(node, "_finalize_moe")
    ]
    if not all_finalize_calls:
        return PARTIAL, "load_weights no longer calls _finalize_moe()"
    if len(all_finalize_calls) != 1:
        return (
            PARTIAL,
            f"load_weights calls self._finalize_moe() {len(all_finalize_calls)} "
            "times anywhere in its body (expected exactly 1); the capture/report "
            "bracket is only meaningful around a single finalization",
        )

    finalize_indices = _self_call_indices("_finalize_moe")
    if len(finalize_indices) != 1:
        return (
            PARTIAL,
            "the single self._finalize_moe() is nested inside load_weights "
            "rather than a statement of its body, so nothing can bracket it",
        )
    finalize_index = finalize_indices[0]
    capture_index = _self_call_index(CAPTURE_NAME)
    report_index = _self_call_index(METHOD_NAME)

    if capture_index != finalize_index - 1:
        return (
            PARTIAL,
            f"the capture is at statement {capture_index}, not immediately "
            f"before _finalize_moe() at {finalize_index}; finalization drops "
            "the parameters it reads",
        )
    if report_index != finalize_index + 1:
        return (
            PARTIAL,
            f"the report is at statement {report_index}, not immediately after "
            f"_finalize_moe() at {finalize_index}",
        )

    for line, label in ((CAPTURE_LINE, "capture"), (CALL_LINE, "report")):
        if text.count(line) != 1:
            return (
                PARTIAL,
                f"the {label} call line appears {text.count(line)} times at the "
                "exact expected indentation (expected 1)",
            )

    summary_index = next(
        (
            index
            for index, stmt in enumerate(load_weights.body)
            if any(
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and "DSpark draft model loaded" in node.value
                for node in ast.walk(stmt)
            )
        ),
        None,
    )
    if summary_index is None:
        return PARTIAL, "load_weights no longer emits the draft-loaded summary"
    if report_index >= summary_index:
        return (
            PARTIAL,
            f"the report is at statement {report_index}, not before the "
            f"draft-loaded summary at {summary_index}",
        )

    # Definition + single call for each, and nothing else may name them.
    for name in METHOD_NAMES:
        if mentions[name] != 2:
            return (
                PARTIAL,
                f"{name} is mentioned {mentions[name]} times (expected exactly "
                "2: the definition and its single call)",
            )
    return PATCHED, "both methods and their calls are exactly as written here"


def classify(text: str) -> str:
    return inspect(text)[0]


def describe_partial(text: str) -> str:
    return inspect(text)[1]


def apply(text: str) -> str:
    if text.count(ANCHOR) != 1:
        raise Refused(
            f"anchor {ANCHOR.strip()!r} appears {text.count(ANCHOR)} times; "
            "refusing to guess -- re-derive this mod against the current runtime"
        )
    if CLASS_ANCHOR not in text or INSERT_BEFORE not in text:
        raise Refused(
            "the class layout this mod targets is not present; re-derive it "
            "against the current runtime"
        )

    patched = text.replace(ANCHOR, CAPTURE_LINE + ANCHOR + CALL_LINE, 1)
    anchor_idx = patched.index(CLASS_ANCHOR)
    end_idx = patched.index(INSERT_BEFORE, anchor_idx)
    patched = patched[:end_idx] + method_text() + patched[end_idx:]

    if classify(patched) != PATCHED:
        raise Refused(
            "the patched result is not the expected complete post-state: "
            + describe_partial(patched)
        )
    try:
        compile(patched, "<patched dspark.py>", "exec")
    except SyntaxError as exc:
        raise Refused(f"patched result does not compile: {exc}") from exc
    return patched


def write_atomically(path: Path, text: str) -> None:
    """Same-directory temp file + os.replace, so no partial file is observable."""
    handle = tempfile.NamedTemporaryFile(
        "w",
        dir=str(path.parent),
        prefix=path.name + ".",
        suffix=".tmp",
        delete=False,
    )
    tmp = Path(handle.name)
    try:
        with handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, path.stat().st_mode & 0o777)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def target_file(root: Path) -> Path:
    path = root / "nvidia" / "dspark.py"
    if not path.is_file():
        raise Refused(f"not found: {path}")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="vllm/models/deepseek_v4 directory")
    parser.add_argument(
        "--check",
        action="store_true",
        help="report the state and change nothing",
    )
    args = parser.parse_args(argv)

    try:
        path = target_file(args.root)
        text = path.read_text()
        state = classify(text)

        if args.check:
            print(f"{PREFIX} {path}: {state}")
            if state == PARTIAL:
                print(
                    f"{PREFIX} refusing: {describe_partial(text)}",
                    file=sys.stderr,
                )
                return 1
            return 0

        if state == PATCHED:
            print(f"{PREFIX} already applied; nothing to do")
            return 0
        if state == PARTIAL:
            raise Refused(
                "file is partially or differently instrumented "
                f"({describe_partial(text)}); restore it before applying"
            )

        write_atomically(path, apply(text))
        print(f"{PREFIX} instrumented {path}")
        return 0
    except Refused as exc:
        print(f"{PREFIX} {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
