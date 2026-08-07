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
observed 0731 candidate is covered by two contracts, because a TP peer's log
carries no engine config:

    dspark-evidence-0731-engine.yaml   APIServer/EngineCore node
    dspark-evidence-0731-worker.yaml   Worker_TP<n> peer

Their `draft_param_count` carries the per-stage expert coverage that this build
reports only as a total. Derive that number with
tools/derive-dspark-param-count.py against the checkpoint; never hand-pick it,
and never copy it between contracts by hand -- tests/fixtures pins it.

Draft-scoping is enforced, not assumed: a quantization match must reach its
value through a `draft_scope_markers` token without leaving the parenthesised
group it started in. A field the engine prints about the TARGET can therefore
never satisfy the draft check, however native its value looks.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PREFIX = "dspark-startup-evidence"

# The ONLY terms that may establish draft scope. A contract may narrow this set
# -- the shipped ones use {dspark, draft} -- but may not widen it. Without that
# rule an override could nominate a field name such as `quantization` as its
# own "marker" and a target-only line would satisfy the draft check, which is
# precisely the mis-attribution this gate exists to refuse.
APPROVED_DRAFT_SCOPE_MARKERS = ("draft", "dspark", "speculative", "speculator")


def _is_identifier_continuation(char: str) -> bool:
    """True when `char` may continue a Python identifier.

    Regex boundaries are the wrong tool here. `\\w` excludes combining marks
    (Mn) and connector punctuation (Pc) other than `_`, yet both continue an
    identifier. Written unambiguously as escapes, "draft\\u0308_quantization"
    -- the literal marker `draft` followed by U+0308 COMBINING DIAERESIS -- and
    "draft\\u203fquantization" (U+203F UNDERTIE) are valid identifiers, and a
    `\\w` boundary called the marker bounded in both while it was still
    embedded in a larger name.

    The sequence must be DECOMPOSED to demonstrate this. A precomposed
    character such as U+1E97 is itself a `\\w` character and does not even
    contain the literal `draft`, so it illustrates nothing.

    Asking whether appending the character keeps a valid identifier valid uses
    the same rule Python does, and needs no category table of our own.
    """
    return ("a" + char).isidentifier()


def _marker_finder(markers):
    """Build a predicate: does the text contain a marker as a WHOLE token?

    Candidate occurrences are located case-insensitively, then accepted only
    when neither neighbour continues an identifier. Genuine separators --
    space, punctuation, string edges -- do not, so real markers still match.
    """
    alternation = "|".join(re.escape(m) for m in sorted(markers, key=len, reverse=True))
    pattern = re.compile(f"(?:{alternation})", re.I)

    def contains_marker(text: str) -> bool:
        for match in pattern.finditer(text):
            start, end = match.span()
            if start and _is_identifier_continuation(text[start - 1]):
                continue
            if end < len(text) and _is_identifier_continuation(text[end]):
                continue
            return True
        return False

    return contains_marker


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
    # A quantization match only counts as the DRAFT's when one of these
    # appears between the start of the match and the captured value. Without
    # it, a bare `quantization=` pattern would report the TARGET's field as the
    # draft's -- the gate would pass having never read draft-scoped evidence.
    "draft_scope_markers": ["draft", "dspark", "speculative", "speculator"],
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
    # Values that mean "the runtime did not tell us". Never acceptable as a
    # resolved method.
    "unresolved_values": ["UNKNOWN", "ABSENT"],
    # The strong per-stage form. `expert_families` only asks that a stage be
    # MENTIONED alongside a family word; this asks that the stage actually
    # REPORT a resolved method for that family. Without it a log can name every
    # stage, report a method for one of them, and pass.
    #
    #   pattern       -- `{stage}` and `{family}` are substituted literally
    #                    (not str.format, so regex braces stay safe); must
    #                    capture `value`.
    #   native_family -- the family whose method must additionally be a
    #                    `native_draft_quant` value on EVERY stage. The other
    #                    families need only a resolved, non-unresolved method.
    "per_stage_method": None,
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
    validate_types(contract, path)
    return contract


# key -> ("list-of-str" | "map-of-str" | "count" ), checked before any regex is
# compiled so a malformed contract is a documented exit 2, never a traceback.
_TYPE_RULES = {
    "draft_quant_patterns": "list-of-str",
    "draft_scope_markers": "list-of-str",
    "native_draft_quant": "list-of-str",
    "target_inherited_quant": "list-of-str",
    "mtp_stages": "list-of-str",
    "expert_families": "map-of-str",
    "required_evidence": "map-of-str",
    "forbidden_evidence": "map-of-str",
    "draft_param_count": "count",
    "unresolved_values": "list-of-str",
    "per_stage_method": "per-stage-method",
}


def validate_types(contract: dict, path: Path | None) -> None:
    """Every container and value must have the shape the checks assume."""
    where = f"contract {path}" if path is not None else "the built-in contract"
    for key, rule in _TYPE_RULES.items():
        value = contract[key]
        if rule == "list-of-str":
            if not isinstance(value, list):
                raise ContractError(f"{where}: {key} must be a list, got {type(value).__name__}")
            for item in value:
                if not isinstance(item, str):
                    raise ContractError(
                        f"{where}: every {key} entry must be a string, got "
                        f"{type(item).__name__} ({item!r})"
                    )
        elif rule == "map-of-str":
            if not isinstance(value, dict):
                raise ContractError(f"{where}: {key} must be a mapping, got {type(value).__name__}")
            for name, pattern in value.items():
                if not isinstance(name, str) or not isinstance(pattern, str):
                    raise ContractError(
                        f"{where}: {key} must map string names to string patterns; "
                        f"got {name!r}: {pattern!r}"
                    )
        elif rule == "count":
            if value is None:
                continue
            if not isinstance(value, dict):
                raise ContractError(
                    f"{where}: draft_param_count must be a mapping or null, got "
                    f"{type(value).__name__}"
                )
            missing = {"pattern", "expected"} - set(value)
            if missing:
                raise ContractError(
                    f"{where}: draft_param_count is missing "
                    f"{', '.join(sorted(missing))}"
                )
            if not isinstance(value["pattern"], str):
                raise ContractError(
                    f"{where}: draft_param_count.pattern must be a string, got "
                    f"{type(value['pattern']).__name__}"
                )
            # bool is an int subclass; a True here is a mistake, not a count.
            if isinstance(value["expected"], bool) or not isinstance(
                value["expected"], int
            ):
                raise ContractError(
                    f"{where}: draft_param_count.expected must be an integer, got "
                    f"{type(value['expected']).__name__} ({value['expected']!r})"
                )
            if value["expected"] < 1:
                raise ContractError(
                    f"{where}: draft_param_count.expected must be positive, got "
                    f"{value['expected']}"
                )

        elif rule == "per-stage-method":
            if value is None:
                continue
            if not isinstance(value, dict):
                raise ContractError(
                    f"{where}: per_stage_method must be a mapping or null, got "
                    f"{type(value).__name__}"
                )
            if "pattern" not in value:
                raise ContractError(f"{where}: per_stage_method is missing pattern")
            if not isinstance(value["pattern"], str):
                raise ContractError(
                    f"{where}: per_stage_method.pattern must be a string, got "
                    f"{type(value['pattern']).__name__}"
                )
            for token in ("{stage}", "{family}"):
                if token not in value["pattern"]:
                    raise ContractError(
                        f"{where}: per_stage_method.pattern has no {token} "
                        "placeholder, so it would not be per-stage at all"
                    )
            # Compile it HERE, with the placeholders filled the way the check
            # fills them, so a bad regex or a missing capture group is a
            # documented usage error rather than a traceback mid-run.
            probe = (
                value["pattern"]
                .replace("{stage}", re.escape("mtp.0"))
                .replace("{family}", re.escape("routed"))
            )
            try:
                compiled = re.compile(probe)
            except re.error as exc:
                raise ContractError(
                    f"{where}: per_stage_method.pattern is not a valid regex: {exc}"
                ) from exc
            if "value" not in compiled.groupindex:
                raise ContractError(
                    f"{where}: per_stage_method.pattern has no (?P<value>...) "
                    "group, so no method could be read from a matching line"
                )
            fields = value.get("native_field_patterns")
            if fields is not None:
                if not isinstance(fields, dict):
                    raise ContractError(
                        f"{where}: per_stage_method.native_field_patterns must be "
                        f"a mapping, got {type(fields).__name__}"
                    )
                if not value.get("native_family"):
                    raise ContractError(
                        f"{where}: per_stage_method.native_field_patterns is set "
                        "but native_family is not, so the fields would never be "
                        "asserted against any family"
                    )
                for field_name, field_pattern in fields.items():
                    if not isinstance(field_name, str) or not isinstance(
                        field_pattern, str
                    ):
                        raise ContractError(
                            f"{where}: per_stage_method.native_field_patterns must "
                            "map string names to string patterns; got "
                            f"{field_name!r}: {field_pattern!r}"
                        )
                    try:
                        re.compile(field_pattern)
                    except re.error as exc:
                        raise ContractError(
                            f"{where}: per_stage_method.native_field_patterns"
                            f"[{field_name!r}] is not a valid regex: {exc}"
                        ) from exc

            family = value.get("native_family")
            if family is not None and not isinstance(family, str):
                raise ContractError(
                    f"{where}: per_stage_method.native_family must be a string "
                    f"or absent, got {type(family).__name__}"
                )
            if family is not None and family not in contract["expert_families"]:
                raise ContractError(
                    f"{where}: per_stage_method.native_family {family!r} is not "
                    f"one of expert_families ({', '.join(contract['expert_families'])})"
                )

    if not contract["unresolved_values"]:
        raise ContractError(
            f"{where}: unresolved_values is empty; an UNKNOWN method would then "
            "count as resolved evidence"
        )
    if not contract["draft_scope_markers"]:
        raise ContractError(
            f"{where}: draft_scope_markers is empty; any quantization field would "
            "then count as the draft's"
        )
    approved = {m.lower() for m in APPROVED_DRAFT_SCOPE_MARKERS}
    unapproved = sorted(
        {m for m in contract["draft_scope_markers"] if m.lower() not in approved}
    )
    if unapproved:
        raise ContractError(
            f"{where}: draft_scope_markers may narrow the approved set but not "
            f"widen it; {', '.join(repr(m) for m in unapproved)} "
            f"{'is' if len(unapproved) == 1 else 'are'} not among "
            f"{', '.join(APPROVED_DRAFT_SCOPE_MARKERS)}. A field name is not a "
            "draft-scope term: nominating one would let a target-only line "
            "satisfy the draft check."
        )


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
    markers = [m.lower() for m in contract["draft_scope_markers"]]
    contains_marker = _marker_finder(markers)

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
            # The value must be reached THROUGH a draft-scope marker. A field
            # the engine prints about the target is not evidence about the
            # draft, however native its value looks.
            if not contains_marker(span):
                continue
            # An optional capture group matches while capturing nothing; that
            # is not a reported value, so it must not count as one.
            if not match.group("value"):
                continue
            observed.append({"value": match.group("value"), "line": line.strip()})
            break

    if not observed:
        return {
            "name": "draft_quantization",
            "ok": False,
            "reason": (
                "no DRAFT-SCOPED resolved quantization reported in the log at all "
                f"(a match must reach its value through one of: {', '.join(markers)})"
            ),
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
        if not match:
            continue
        captured = match.group("value")
        # Optional/empty capture, or a group that admits non-digits: neither is
        # a reported total, and neither may raise out of here.
        if not captured or not captured.isdigit():
            continue
        observed.append({"value": int(captured), "line": line.strip()})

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


def check_per_stage_method(lines: list[str], contract: dict) -> list:
    """Every stage must REPORT a resolved method for every expert family.

    `check_expert_families` only proves a stage was mentioned next to a family
    word. That is satisfied by a line carrying no method at all, so a log could
    report one stage properly and merely name the rest. This closes that: each
    stage/family pair must produce a method, it must not be an unresolved
    placeholder, and on the native family it must be a native value on EVERY
    stage -- not just somewhere in the log.
    """
    spec = contract["per_stage_method"]
    if spec is None:
        return []

    unresolved = {v.lower() for v in contract["unresolved_values"]}
    native = {v.lower() for v in contract["native_draft_quant"]}
    inherited = {v.lower() for v in contract["target_inherited_quant"]}
    native_family = spec.get("native_family")

    results = []
    for stage in contract["mtp_stages"]:
        for family in contract["expert_families"]:
            pattern = re.compile(
                spec["pattern"]
                .replace("{stage}", re.escape(stage))
                .replace("{family}", re.escape(family))
            )
            values = []
            matched_lines = []
            empty_captures = 0
            for line in lines:
                match = pattern.search(line)
                if not match:
                    continue
                matched_lines.append(line)
                captured = match.group("value")
                # An optional or zero-width capture group matches while
                # capturing nothing. That is a line with no method on it, not a
                # resolved method -- count it as missing rather than letting a
                # None reach the comparisons below.
                if not captured:
                    empty_captures += 1
                    continue
                values.append(captured)

            name = f"{stage}:{family}_method"
            if not values and empty_captures:
                results.append(
                    {
                        "name": name,
                        "ok": False,
                        "reason": (
                            f"{stage} matched {empty_captures} {family} line(s) that "
                            "captured no method; the pattern's (?P<value>...) group "
                            "is optional or can match empty"
                        ),
                        "observed": [],
                    }
                )
                continue
            if not values:
                results.append(
                    {
                        "name": name,
                        "ok": False,
                        "reason": (
                            f"{stage} reports no resolved method for the {family} "
                            "expert family"
                        ),
                        "observed": [],
                    }
                )
                continue

            bad = sorted({v for v in values if v.lower() in unresolved})
            if bad:
                results.append(
                    {
                        "name": name,
                        "ok": False,
                        "reason": (
                            f"{stage} reports {', '.join(bad)} for the {family} "
                            "expert family; the runtime did not resolve it"
                        ),
                        "observed": values[:3],
                    }
                )
                continue

            if family == native_family:
                # Structured geometry, asserted on the SAME line and on EVERY
                # stage. A single global match would let mtp.0 carry mtp.1 and
                # mtp.2.
                missing_field = None
                for field, field_pattern in (spec.get("native_field_patterns") or {}).items():
                    compiled_field = re.compile(field_pattern)
                    if not all(compiled_field.search(line) for line in matched_lines):
                        missing_field = field
                        break
                if missing_field is not None:
                    results.append(
                        {
                            "name": name,
                            "ok": False,
                            "reason": (
                                f"{stage} does not report the required "
                                f"{missing_field!r} evidence for the {family} "
                                "expert family on every reporting line"
                            ),
                            "observed": [ln.strip() for ln in matched_lines][:3],
                        }
                    )
                    continue

                wrong = sorted(
                    {
                        v
                        for v in values
                        if v.lower() in inherited or v.lower() not in native
                    }
                )
                if wrong:
                    results.append(
                        {
                            "name": name,
                            "ok": False,
                            "reason": (
                                f"{stage} resolved the {family} experts to "
                                f"{', '.join(wrong)}; expected one of "
                                f"{', '.join(sorted(native))}"
                            ),
                            "observed": values[:3],
                        }
                    )
                    continue

            results.append(
                {
                    "name": name,
                    "ok": True,
                    "reason": f"resolved to {', '.join(sorted(set(values)))}",
                    "observed": values[:3],
                }
            )
    return results


def evaluate(text: str, contract: dict) -> dict:
    quant_patterns, families = compile_patterns(contract)
    lines = text.splitlines()
    checks = [check_draft_quantization(lines, contract, quant_patterns)]
    checks.extend(check_expert_families(lines, contract, families))
    checks.extend(check_per_stage_method(lines, contract))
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
