#!/usr/bin/env python3
"""Fail-closed startup evidence gate for DeepSeek-V4-Flash-0731 DSpark.

The 0731 checkpoint carries its own DSpark draft stages. A community deployment
found two ways for that to go wrong while the server still starts cleanly and
answers requests -- 1-4% acceptance and 12-18 tok/s, with no error anywhere:

  1. the draft inherits the TARGET's ModelOpt NVFP4 quantization path instead
     of resolving to its own native path;
  2. the shared-expert `w1`/`w3` mappings are missing, so a stage loads its
     routed experts and silently skips its shared ones.

Upstream vLLM PR #49133 closed without merging, so neither failure announces
itself. This gate turns both into a startup assertion: it requires POSITIVE
evidence for every item and exits non-zero when any of it is absent, so a log
that simply never mentions a stage fails exactly like one that mentions it
wrongly. It reads a log and reports; it patches nothing.

Ownership: this file exists only on the candidate recipe's pinned fork commit.
The preview profile pins a different commit that does not contain it, so the
gate cannot reach a preview relaunch.

Exit codes:
    0  every required piece of evidence is present and correct
    1  evidence missing or wrong (the log is not proof of the intended path)
    2  usage error

Usage:
    docker logs <vllm container> 2>&1 | tools/check-dspark-startup-evidence.py
    tools/check-dspark-startup-evidence.py --log startup.log --json
    tools/check-dspark-startup-evidence.py --log startup.log --contract my.yaml

The default contract below matches the log vocabulary these two defects are
reported with. `--contract` overrides any part of it against an observed log
without touching this script -- see tools/README.md.

A runtime need not word its evidence the way the default contract guesses. When
it does not, retarget the contract; the gate stays fail-closed either way. The
observed 0731 candidate is covered by `dspark-evidence-0731.yaml`, whose
`draft_param_count` carries the per-stage expert coverage that this build's log
reports only as a total -- see tools/derive-dspark-param-count.py for how that
number is derived from the checkpoint, and never hand-pick it.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PREFIX = "dspark-startup-evidence"

DEFAULT_CONTRACT: dict = {
    # Lines that report the RESOLVED draft/speculative quantization. The
    # captured `value` group is what the draft actually ended up on.
    "draft_quant_patterns": [
        r"(?i)\bdraft\b[^\n]*?\bquant(?:ization)?[\"'\]}\s]*[:=]\s*"
        r"[\"']?(?P<value>[A-Za-z0-9_.+-]+)",
        r"(?i)\bspeculative\b[^\n]*?\bquant(?:ization)?[\"'\]}\s]*[:=]\s*"
        r"[\"']?(?P<value>[A-Za-z0-9_.+-]+)",
        r"(?i)\bdspark\b[^\n]*?\bquant(?:ization)?[\"'\]}\s]*[:=]\s*"
        r"[\"']?(?P<value>[A-Za-z0-9_.+-]+)",
    ],
    # The checkpoint's own draft path. Anything else is not the intended path.
    "native_draft_quant": ["mxfp4", "fp8"],
    # The target's path. Seeing any of these on the draft IS defect (2).
    "target_inherited_quant": ["nvfp4", "modelopt", "modelopt_fp4", "modelopt_nvfp4"],
    # Every DSpark stage the 0731 checkpoint ships.
    "mtp_stages": ["mtp.0", "mtp.1", "mtp.2"],
    # Both expert families must be confirmed for every stage. `shared` is the
    # one that silently disappears when the w1/w3 mappings are missing.
    "expert_families": {
        "routed": r"(?i)routed[ _-]?experts?",
        "shared": r"(?i)shared[ _-]?experts?",
    },
    # Named lines that MUST appear at least once. Absence fails.
    "required_evidence": {},
    # Named patterns that must appear ZERO times -- the defect signatures.
    # These never stand alone: a forbidden pattern is a veto over positive
    # evidence, not a substitute for it.
    "forbidden_evidence": {},
    # When a build reports per-stage expert coverage only as a total, that
    # total is the coverage evidence. `pattern` must capture `value`;
    # `expected` is the count a fully-loaded draft produces. Absence of the
    # line, or any other count, fails.
    "draft_param_count": None,
}

CONTRACT_KEYS = frozenset(DEFAULT_CONTRACT)


class ContractError(Exception):
    """The supplied contract cannot be used as written."""


def load_contract(path: Path | None) -> dict:
    """Start from the default contract and apply an override file over it."""
    contract = json.loads(json.dumps(DEFAULT_CONTRACT))  # deep copy, no deps
    if path is None:
        return contract

    try:
        raw = path.read_text()
    except OSError as exc:
        raise ContractError(f"cannot read contract {path}: {exc}") from exc

    try:
        import yaml  # noqa: PLC0415 -- optional, only when --contract is used

        override = yaml.safe_load(raw)
    except ImportError:
        try:
            override = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ContractError(
                f"{path} is not JSON and PyYAML is unavailable for YAML: {exc}"
            ) from exc
    except Exception as exc:  # yaml.YAMLError, without importing yaml to name it
        raise ContractError(f"cannot parse contract {path}: {exc}") from exc

    if not isinstance(override, dict):
        raise ContractError(f"contract {path} must be a mapping")
    unknown = sorted(set(override) - CONTRACT_KEYS)
    if unknown:
        raise ContractError(
            f"contract {path} has unknown key(s) {', '.join(unknown)}; "
            f"expected any of {', '.join(sorted(CONTRACT_KEYS))}"
        )
    contract.update(override)
    return contract


def compile_patterns(contract: dict) -> tuple[list, dict]:
    try:
        quant = [re.compile(p) for p in contract["draft_quant_patterns"]]
        families = {
            name: re.compile(pattern)
            for name, pattern in contract["expert_families"].items()
        }
        for pattern in contract["required_evidence"].values():
            re.compile(pattern)
        for pattern in contract["forbidden_evidence"].values():
            re.compile(pattern)
    except re.error as exc:
        raise ContractError(f"invalid regex in contract: {exc}") from exc
    for pattern in quant:
        if "value" not in pattern.groupindex:
            raise ContractError(
                f"draft_quant_pattern {pattern.pattern!r} has no (?P<value>...) group"
            )
    if not quant:
        raise ContractError("draft_quant_patterns is empty; nothing would be checked")
    if not families:
        raise ContractError("expert_families is empty; nothing would be checked")

    count = contract["draft_param_count"]
    if count is not None:
        if not isinstance(count, dict) or {"pattern", "expected"} - set(count):
            raise ContractError(
                "draft_param_count must be a mapping with 'pattern' and 'expected'"
            )
        try:
            compiled = re.compile(count["pattern"])
        except re.error as exc:
            raise ContractError(f"invalid draft_param_count regex: {exc}") from exc
        if "value" not in compiled.groupindex:
            raise ContractError(
                "draft_param_count.pattern has no (?P<value>...) group"
            )

    # Per-stage coverage may come from per-stage lines OR from an exact total,
    # but it may not simply vanish: emptying the stage list without supplying a
    # count would silently drop the expert-coverage half of the gate.
    if not contract["mtp_stages"] and count is None:
        raise ContractError(
            "mtp_stages is empty and no draft_param_count is set; expert coverage "
            "would not be checked at all"
        )
    return quant, families


def check_draft_quantization(lines: list[str], contract: dict, patterns: list) -> dict:
    """Defect (2): the draft must resolve to its native path, not the target's."""
    native = {v.lower() for v in contract["native_draft_quant"]}
    inherited = {v.lower() for v in contract["target_inherited_quant"]}

    observed: list[dict] = []
    for line in lines:
        for pattern in patterns:
            match = pattern.search(line)
            if match is None:
                continue
            # A single-line config dump prints the speculative group and the
            # TARGET's own fields side by side:
            #   ... SpeculativeConfig(method='dspark', ...), quantization=X, ...
            # An anchor like `dspark` would otherwise reach past the closing
            # paren and report X as the draft's. Leaving the group the anchor
            # opened means this match is not draft-scoped evidence.
            span = line[match.start() : match.start("value")]
            if ")" in span:
                continue
            observed.append({"value": match.group("value"), "line": line.strip()})
            break

    if not observed:
        return {
            "name": "draft_quantization",
            "ok": False,
            "reason": "no resolved draft quantization reported in the log at all",
            "observed": [],
        }

    wrong = [
        item
        for item in observed
        if item["value"].lower() in inherited or item["value"].lower() not in native
    ]
    if wrong:
        return {
            "name": "draft_quantization",
            "ok": False,
            "reason": (
                "draft resolved to "
                + ", ".join(sorted({item['value'] for item in wrong}))
                + f"; expected one of {', '.join(sorted(native))} and never "
                + f"{', '.join(sorted(inherited))}"
            ),
            "observed": observed,
        }

    return {
        "name": "draft_quantization",
        "ok": True,
        "reason": (
            "draft resolved to "
            + ", ".join(sorted({item["value"] for item in observed}))
            + " (native path)"
        ),
        "observed": observed,
    }


def check_expert_families(lines: list[str], contract: dict, families: dict) -> list:
    """Defect (1): every stage must confirm every expert family."""
    results = []
    for stage in contract["mtp_stages"]:
        stage_lines = [line for line in lines if stage in line]
        for family, pattern in families.items():
            evidence = [line.strip() for line in stage_lines if pattern.search(line)]
            results.append(
                {
                    "name": f"{stage}:{family}_experts",
                    "ok": bool(evidence),
                    "reason": (
                        f"{len(evidence)} confirming line(s)"
                        if evidence
                        else (
                            f"no line confirms the {family} expert family for {stage}"
                            + ("" if stage_lines else f" ({stage} is absent entirely)")
                        )
                    ),
                    "observed": evidence[:3],
                }
            )
    return results


def check_required_evidence(lines: list[str], contract: dict) -> list:
    """Named lines that must be present. Absence is failure, as everywhere."""
    results = []
    for name, pattern in contract["required_evidence"].items():
        compiled = re.compile(pattern)
        evidence = [line.strip() for line in lines if compiled.search(line)]
        results.append(
            {
                "name": f"required:{name}",
                "ok": bool(evidence),
                "reason": (
                    f"{len(evidence)} confirming line(s)"
                    if evidence
                    else f"no line provides the required evidence {name!r}"
                ),
                "observed": evidence[:3],
            }
        )
    return results


def check_forbidden_evidence(lines: list[str], contract: dict) -> list:
    """Defect signatures that must not appear anywhere in the log."""
    results = []
    for name, pattern in contract["forbidden_evidence"].items():
        compiled = re.compile(pattern)
        hits = [line.strip() for line in lines if compiled.search(line)]
        results.append(
            {
                "name": f"forbidden:{name}",
                "ok": not hits,
                "reason": (
                    f"absent, as required ({name})"
                    if not hits
                    else f"{len(hits)} line(s) match the forbidden signature {name!r}"
                ),
                "observed": hits[:3],
            }
        )
    return results


def check_draft_param_count(lines: list[str], contract: dict) -> list:
    """Exact loaded-parameter total: this build's per-stage coverage evidence.

    Dropping either expert family from any stage changes this number, so an
    exact match is positive evidence that every stage loaded both families.
    """
    spec = contract["draft_param_count"]
    if spec is None:
        return []
    compiled = re.compile(spec["pattern"])
    expected = int(spec["expected"])

    observed = []
    for line in lines:
        match = compiled.search(line)
        if match:
            observed.append({"value": int(match.group("value")), "line": line.strip()})

    if not observed:
        return [
            {
                "name": "draft_param_count",
                "ok": False,
                "reason": (
                    "the draft never reported a loaded-parameter total; expected "
                    f"{expected}"
                ),
                "observed": [],
            }
        ]
    wrong = sorted({item["value"] for item in observed if item["value"] != expected})
    return [
        {
            "name": "draft_param_count",
            "ok": not wrong,
            "reason": (
                f"every report is {expected} params (full routed+shared coverage)"
                if not wrong
                else (
                    f"loaded {', '.join(str(v) for v in wrong)} params, expected "
                    f"{expected}; a short count is an expert family that did not load"
                )
            ),
            "observed": [item["line"] for item in observed][:3],
        }
    ]


def evaluate(text: str, contract: dict) -> dict:
    quant_patterns, families = compile_patterns(contract)
    lines = text.splitlines()
    checks = [check_draft_quantization(lines, contract, quant_patterns)]
    checks.extend(check_expert_families(lines, contract, families))
    checks.extend(check_draft_param_count(lines, contract))
    checks.extend(check_required_evidence(lines, contract))
    checks.extend(check_forbidden_evidence(lines, contract))
    return {
        "ok": all(check["ok"] for check in checks),
        "log_lines": len(lines),
        "checks": checks,
    }


def read_log(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    try:
        return Path(path).read_text(errors="replace")
    except OSError as exc:
        raise ContractError(f"cannot read log {path}: {exc}") from exc


def report(verdict: dict) -> None:
    for check in verdict["checks"]:
        status = "OK  " if check["ok"] else "FAIL"
        print(f"[{PREFIX} {status}] {check['name']}: {check['reason']}")
    if verdict["ok"]:
        print(f"[{PREFIX}] DSpark is on its intended path; all evidence present.")
    else:
        failed = [c["name"] for c in verdict["checks"] if not c["ok"]]
        print(
            f"[{PREFIX} ERROR] missing or wrong evidence: {', '.join(failed)}. "
            "This is the signature of the two known silent slow paths; do not "
            "accept the run.",
            file=sys.stderr,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--log",
        default="-",
        help="vLLM startup log to read, or '-' for stdin (default: stdin)",
    )
    parser.add_argument(
        "--contract",
        type=Path,
        help="YAML/JSON file overriding parts of the built-in evidence contract",
    )
    parser.add_argument(
        "--json", action="store_true", help="emit the verdict as JSON on stdout"
    )
    args = parser.parse_args(argv)

    try:
        contract = load_contract(args.contract)
        verdict = evaluate(read_log(args.log), contract)
    except ContractError as exc:
        print(f"[{PREFIX} ERROR] {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(verdict, indent=2))
    else:
        report(verdict)
    return 0 if verdict["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
