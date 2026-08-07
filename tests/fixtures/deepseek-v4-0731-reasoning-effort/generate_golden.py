#!/usr/bin/env python3
"""Regenerate the golden prompt fixtures from the checkpoint's own encoder.

The goldens in `golden/` are produced by `encoding/encoding_dsv4.py` as
published in the pinned `deepseek-ai/DeepSeek-V4-Flash-0731` revision — the
official encoder, not this repository's opinion of it. They are checked in so
`tests/test_deepseek_v4_reasoning_effort.py` can run offline.

Usage (requires network, only when re-pinning the checkpoint revision):

    ./generate_golden.py --encoder /path/to/encoding_dsv4.py

Download the encoder from the pinned revision recorded in PROVENANCE.md:

    curl -sSLO \\
      https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/raw/<rev>/encoding/encoding_dsv4.py
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

FIXTURE_DIR = Path(__file__).resolve().parent
GOLDEN_DIR = FIXTURE_DIR / "golden"

# One shared conversation across every case, so the only variable is the
# reasoning-effort contract itself. No prior assistant turn carries reasoning,
# which keeps the case set free of the `reasoning` / `reasoning_content` key
# rename that otherwise separates the checkpoint encoder from vLLM's copy.
MESSAGES = [{"role": "user", "content": "Hello"}]

CASES = {
    "thinking-low": {"thinking_mode": "thinking", "reasoning_effort": "low"},
    "thinking-high": {"thinking_mode": "thinking", "reasoning_effort": "high"},
    "thinking-max": {"thinking_mode": "thinking", "reasoning_effort": "max"},
    "thinking-default-none": {"thinking_mode": "thinking", "reasoning_effort": None},
    "chat-none": {"thinking_mode": "chat", "reasoning_effort": None},
}


def load_encoder(path: Path):
    spec = importlib.util.spec_from_file_location("encoding_dsv4", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--encoder",
        type=Path,
        required=True,
        help="path to the checkpoint's encoding/encoding_dsv4.py",
    )
    args = parser.parse_args()

    encoder = load_encoder(args.encoder)
    GOLDEN_DIR.mkdir(exist_ok=True)

    for name, kwargs in CASES.items():
        prompt = encoder.encode_messages(list(MESSAGES), **kwargs)
        (GOLDEN_DIR / f"{name}.txt").write_text(prompt)

    (GOLDEN_DIR / "cases.json").write_text(
        json.dumps({"messages": MESSAGES, "cases": CASES}, indent=2) + "\n"
    )

    digest = hashlib.sha256(args.encoder.read_bytes()).hexdigest()
    print(f"regenerated {len(CASES)} goldens from encoder sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
