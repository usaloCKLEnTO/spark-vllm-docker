#!/usr/bin/env python3
"""Port vLLM's DeepSeek-V4 0731 reasoning-effort correction onto a pinned runtime.

Upstream fix: vllm-project/vllm@77434861904a9f01ea4818fe9f0c7b2a5c05686e
("[Frontend] DeepSeek V4 0731 reasoning effort prompts & mappings", PR #50580).

The B12X image lineage was built from vLLM 30038602b71395f481ef4a6edfe4fcf8551d9c15,
which predates that commit. On that runtime `low`/`medium`/unknown collapse to
`high`, `high` renders no preamble at all, `max` and `xhigh` render the *high*
text, and the official `max` form does not exist.

This patcher rewrites `vllm/tokenizers/deepseek_v4.py` and
`vllm/tokenizers/deepseek_v4_encoding.py` in place, carrying the Python half of
that commit. It fails closed: if either file does not match the exact pre-fix
shape, it refuses rather than guessing.

One deliberate deviation from upstream, and only one. Upstream's public
`apply_chat_template` still ends its effort mapping with a catch-all
`else: reasoning_effort = "high"`, so an unrecognised external value such as
`ultra` is silently *escalated* to `high` before it ever reaches
`encode_messages`, where the official-level assertion lives. The checkpoint
contract this mod exists to satisfy requires an invalid effort string to be
rejected, never silently escalated, so the catch-all is replaced with an
explicit whitelist and a `ValueError`. The official `none`/`minimal`/`low`/
`medium`/`high`/`max` mappings are byte-identical to upstream's; the deviation
is confined to what upstream does with everything else.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PREFIX = "fix-deepseek-v4-0731-reasoning-effort"

# --------------------------------------------------------------------------
# vllm/tokenizers/deepseek_v4_encoding.py
# --------------------------------------------------------------------------

ENCODING_PROMPTS_ANCHOR = r'''REASONING_EFFORT_MAX = (
    "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n"
    "You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\n"
    "Explicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n"
)'''

ENCODING_PROMPTS_REPLACEMENT = r'''REASONING_EFFORT_PROMPTS: Dict[str, str] = {
    "low": "",
    "high": (
        "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n"
        "You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\n"
        "Explicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n"
    ),
    "max": (
        "Reasoning Effort: Beyond maximum — exhaustive, relentless, and uncompromising.\n"
        "You MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: exhaustively decompose the problem into its most fundamental components, trace every causal chain to its root, and resolve the underlying cause rather than any surface symptom.\n"
        "Do not stop reasoning until you have independently verified the solution from multiple angles and are certain that no assumption remains unchecked and no error remains undiscovered.\n\n"
    ),
}
DEFAULT_REASONING_EFFORT = "low"'''

ENCODING_RENDER_ANCHOR = (
    "    # Reasoning effort prefix (only at index 0 in thinking mode with max effort)\n"
    "    assert reasoning_effort in ['max', None, 'high'], "
    'f"Invalid reasoning effort: {reasoning_effort}"\n'
    "    if index == 0 and thinking_mode == \"thinking\" and reasoning_effort == 'max':\n"
    "        prompt += REASONING_EFFORT_MAX\n"
)

ENCODING_RENDER_REPLACEMENT = (
    "    reasoning_effort = reasoning_effort or DEFAULT_REASONING_EFFORT\n"
    "    assert reasoning_effort in REASONING_EFFORT_PROMPTS, (\n"
    '        f"Invalid reasoning effort: {reasoning_effort}, expected one of "\n'
    '        f"{list(REASONING_EFFORT_PROMPTS)}"\n'
    "    )\n"
    '    if index == 0 and thinking_mode == "thinking":\n'
    "        prompt += REASONING_EFFORT_PROMPTS[reasoning_effort]\n"
)

DOCSTRING_ANCHOR = (
    "        reasoning_effort: Optional reasoning effort level "
    '("max", "high", or None).\n'
)

# The same docstring line appears twice, once per public entry point. Upstream
# gives each its own wording, so they are replaced in source order.
DOCSTRING_REPLACEMENTS = (
    (
        '        reasoning_effort: Reasoning effort level, one of "low", "high", "max".\n'
        '            None is treated as "low".\n'
    ),
    (
        '        reasoning_effort: Reasoning effort level, one of "low", "high", "max".\n'
        '            Only takes effect in thinking mode. None is treated as "low".\n'
    ),
)

# --------------------------------------------------------------------------
# vllm/tokenizers/deepseek_v4.py
# --------------------------------------------------------------------------

TOKENIZER_THINKING_ANCHOR = (
    '            thinking = kwargs.get("thinking", False)\n'
    '            enable_thinking = kwargs.get("enable_thinking", False)\n'
    "            thinking = thinking or enable_thinking\n"
    '            thinking_mode = "thinking" if thinking else "chat"\n'
)

TOKENIZER_THINKING_REPLACEMENT = (
    '            thinking = kwargs.get("thinking")\n'
    '            enable_thinking = kwargs.get("enable_thinking")\n'
    "            thinking_enabled = bool(thinking) or bool(enable_thinking)\n"
    '            if "thinking" not in kwargs and "enable_thinking" not in kwargs:\n'
    "                thinking_enabled = True\n"
    '            thinking_mode = "thinking" if thinking_enabled else "chat"\n'
)

TOKENIZER_EFFORT_ANCHOR = (
    "            if not isinstance(reasoning_effort, str):\n"
    "                reasoning_effort = None\n"
    '            elif reasoning_effort == "none":\n'
    '                thinking_mode = "chat"\n'
    "                reasoning_effort = None\n"
    '            elif reasoning_effort in ("max", "xhigh"):\n'
    '                reasoning_effort = "max"\n'
    "            else:\n"
    '                reasoning_effort = "high"\n'
)

# Upstream's own catch-all tail, kept here as the exact text the deviation
# replaces. `tests/test_deepseek_v4_reasoning_effort.py` re-derives the expected
# patched file as `upstream.replace(UPSTREAM_ESCALATION_TAIL, ...)`, so this is
# the single documented difference and any other edit still fails the suite.
TOKENIZER_ESCALATION_TAIL = (
    "            else:\n"
    '                reasoning_effort = "high"\n'
)

TOKENIZER_REJECTION_TAIL = (
    '            elif reasoning_effort == "high":\n'
    '                reasoning_effort = "high"\n'
    "            else:\n"
    "                raise ValueError(\n"
    '                    f"Invalid reasoning effort: {reasoning_effort}, expected "\n'
    "                    \"one of ['none', 'minimal', 'low', 'medium', 'high', 'max']\"\n"
    "                )\n"
)

TOKENIZER_EFFORT_REPLACEMENT = (
    "            if not isinstance(reasoning_effort, str):\n"
    '                reasoning_effort = "high" if thinking_enabled else None\n'
    '            elif reasoning_effort == "none":\n'
    '                thinking_mode = "chat"\n'
    "                reasoning_effort = None\n"
    '            elif reasoning_effort == "max":\n'
    '                reasoning_effort = "max"\n'
    '            elif reasoning_effort in ("low", "minimal", "medium"):\n'
    '                reasoning_effort = "low"\n'
) + TOKENIZER_REJECTION_TAIL

# Post-state fingerprints. The patched encoder is byte-identical to upstream's
# and the patched wrapper differs from it only by the rejection tail, so
# idempotency is detected structurally rather than with an injected marker.
ENCODING_PATCHED_MARKERS = (
    "REASONING_EFFORT_PROMPTS",
    "DEFAULT_REASONING_EFFORT",
    "prompt += REASONING_EFFORT_PROMPTS[reasoning_effort]",
)
TOKENIZER_PATCHED_MARKERS = (
    "thinking_enabled",
    'elif reasoning_effort in ("low", "minimal", "medium"):',
    "raise ValueError(",
)

TARGETS = ("deepseek_v4.py", "deepseek_v4_encoding.py")


class Refused(Exception):
    """The runtime does not have the shape this mod was reviewed against."""


def _replace_once(text: str, anchor: str, replacement: str, what: str) -> str:
    count = text.count(anchor)
    if count != 1:
        raise Refused(f"expected exactly one {what}; found {count}")
    return text.replace(anchor, replacement, 1)


def patch_encoding(text: str) -> str:
    if all(marker in text for marker in ENCODING_PATCHED_MARKERS):
        if "REASONING_EFFORT_MAX" in text:
            raise Refused(
                "deepseek_v4_encoding.py is half-patched: the fixed prompt table "
                "and the pre-fix REASONING_EFFORT_MAX constant both exist"
            )
        compile(text, "<patched deepseek_v4_encoding.py>", "exec")
        return text

    patched = _replace_once(
        text,
        ENCODING_PROMPTS_ANCHOR,
        ENCODING_PROMPTS_REPLACEMENT,
        "REASONING_EFFORT_MAX prompt constant",
    )
    patched = _replace_once(
        patched,
        ENCODING_RENDER_ANCHOR,
        ENCODING_RENDER_REPLACEMENT,
        "reasoning-effort prefix block in render_message()",
    )

    docstrings = patched.count(DOCSTRING_ANCHOR)
    if docstrings != len(DOCSTRING_REPLACEMENTS):
        raise Refused(
            f"expected {len(DOCSTRING_REPLACEMENTS)} reasoning_effort docstring "
            f"lines; found {docstrings}"
        )
    for replacement in DOCSTRING_REPLACEMENTS:
        patched = patched.replace(DOCSTRING_ANCHOR, replacement, 1)

    if "REASONING_EFFORT_MAX" in patched:
        raise Refused("REASONING_EFFORT_MAX still referenced after patching")
    compile(patched, "<patched deepseek_v4_encoding.py>", "exec")
    return patched


def patch_tokenizer(text: str) -> str:
    if all(marker in text for marker in TOKENIZER_PATCHED_MARKERS):
        if TOKENIZER_ESCALATION_TAIL in text:
            raise Refused(
                "deepseek_v4.py is half-patched: the strict rejection branch and "
                "the silent-escalation catch-all both exist"
            )
        compile(text, "<patched deepseek_v4.py>", "exec")
        return text

    patched = _replace_once(
        text,
        TOKENIZER_THINKING_ANCHOR,
        TOKENIZER_THINKING_REPLACEMENT,
        "thinking-mode resolution block in apply_chat_template()",
    )
    patched = _replace_once(
        patched,
        TOKENIZER_EFFORT_ANCHOR,
        TOKENIZER_EFFORT_REPLACEMENT,
        "reasoning-effort mapping block in apply_chat_template()",
    )
    # An unrecognised effort must never reach encode_messages pre-normalised
    # to `high`; that is the escalation the checkpoint contract forbids.
    if TOKENIZER_ESCALATION_TAIL in patched:
        raise Refused(
            "silent-escalation catch-all still present after patching deepseek_v4.py"
        )
    compile(patched, "<patched deepseek_v4.py>", "exec")
    return patched


PATCHERS = {
    "deepseek_v4.py": patch_tokenizer,
    "deepseek_v4_encoding.py": patch_encoding,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "tokenizers_dir",
        type=Path,
        help="vLLM tokenizers package directory holding deepseek_v4*.py",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate compatibility without writing",
    )
    args = parser.parse_args()

    plans = []
    for name in TARGETS:
        target = args.tokenizers_dir / name
        if not target.is_file():
            print(f"[{PREFIX} ERROR] target not found: {target}", file=sys.stderr)
            return 1
        original = target.read_text()
        try:
            patched = PATCHERS[name](original)
        except (Refused, SyntaxError) as exc:
            print(
                f"[{PREFIX} ERROR] refusing to patch {target}: {exc}",
                file=sys.stderr,
            )
            return 1
        plans.append((target, original, patched))

    if args.check:
        for target, original, patched in plans:
            state = "already patched" if patched == original else "compatible"
            print(f"[{PREFIX}] {target} is {state}.")
        return 0

    # Both files were validated before anything is written, so a refusal on the
    # second file cannot leave the runtime half-patched.
    for target, original, patched in plans:
        if patched == original:
            print(f"[{PREFIX}] {target} is already patched; skipping.")
            continue
        temporary = target.with_suffix(target.suffix + f".{PREFIX}.tmp")
        temporary.write_text(patched)
        temporary.replace(target)
        print(f"[{PREFIX}] Patched {target}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
