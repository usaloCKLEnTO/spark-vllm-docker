#!/usr/bin/env python3
"""Make the DSpark draft state its own resolved quantization, per stage.

The 0731 runtime resolves the draft's expert quantization but never says so.
`DeepseekV4FP8Config.get_quant_method` picks `Mxfp4MoEMethod` or
`ModelOptNvFp4FusedMoE` per layer and logs nothing, and every nearby message is
`logger.info_once`, so the target's identical lines suppress the draft's. The
result is a log in which the draft's path is simply absent -- unprovable either
way, which is exactly the state the evidence gate must refuse.

This mod injects ONE read-only reporting pass at the end of the draft's own
`load_weights`, where the model being described is unambiguously the draft. The
injected code lives in `evidence_method.py` as real importable source, so the
tests exercise what actually gets injected rather than a copy of it.

It reads already-constructed attributes and formats strings. It selects no
kernel, changes no dtype, and moves no weight -- DSpark behaviour is identical
with and without it.

Idempotence is decided on the COMPLETE post-state, not a marker substring: the
exact call line must appear exactly once AND the full method text must be
present. Anything else -- a stale variant, a partial application, the name in a
comment -- is reported as PARTIAL and refused rather than mistaken for done.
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
import os
import sys
import tempfile
from pathlib import Path

PREFIX = "[dspark-draft-quant-evidence]"
METHOD_NAME = "_log_draft_quant_evidence"
CALL_LINE = f"        self.{METHOD_NAME}()\n"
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

    marker = f"def {METHOD_NAME}(self) -> None:"
    if marker not in source:
        raise Refused(f"{METHOD_SOURCE_FILE} no longer defines {METHOD_NAME}")

    body = source[source.index(marker) :].rstrip("\n") + "\n"
    indented = "".join(
        ("    " + line if line.strip() else line.lstrip(" ")) + "\n"
        for line in body.splitlines()
    )
    return "\n" + indented


def classify(text: str) -> str:
    """CLEAN, PATCHED, or PARTIAL -- decided on the complete post-state."""
    expected_method = method_text()
    calls = text.count(CALL_LINE)
    has_method = expected_method in text
    mentions = METHOD_NAME in text

    if calls == 1 and has_method:
        # Exactly the state this patcher produces.
        return PATCHED
    if not mentions and calls == 0:
        return CLEAN
    return PARTIAL


def describe_partial(text: str) -> str:
    calls = text.count(CALL_LINE)
    has_method = method_text() in text
    bits = []
    if calls == 0:
        bits.append("the call is missing")
    elif calls > 1:
        bits.append(f"the call appears {calls} times")
    if not has_method:
        bits.append(
            "the injected method is absent or differs from evidence_method.py"
        )
    if not bits:
        bits.append("the file mentions the method in an unexpected shape")
    return "; ".join(bits)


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

    patched = text.replace(ANCHOR, ANCHOR + CALL_LINE, 1)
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
