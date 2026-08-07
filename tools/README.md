# tools/

Candidate-lane helpers that are not runtime mods. Nothing here is applied to a
container image; these are read-only checks run against a live deployment.

## `check-dspark-startup-evidence.py`

A fail-closed startup evidence gate for `deepseek-ai/DeepSeek-V4-Flash-0731`
DSpark. It answers one question — *is DSpark actually on its intended path?* —
and answers it from the startup log rather than from a healthy `/health`.

### Why it exists

Both known DSpark failures on this checkpoint are **silent**. The server starts,
loads, serves, and looks fine; the only symptoms are 1–4% acceptance and 12–18
tok/s:

1. **Missing shared-expert `w1`/`w3` mappings** — a stage loads its routed
   experts and quietly skips its shared ones.
2. **Draft quantization inheriting the target's ModelOpt NVFP4 path** instead of
   resolving to the checkpoint's native path.

Upstream vLLM PR #49133 closed without merging, so nothing in the runtime warns
about either. This gate turns both into an assertion.

### What it requires

Positive evidence for every item — absence fails exactly like a wrong value, so
a log that simply never mentions `mtp.2` cannot pass:

| Check | Passes only when |
| --- | --- |
| `draft_quantization` | the resolved draft quantization is reported **and** is a native value (`mxfp4`, `fp8`) and never a target-inherited one (`nvfp4`, `modelopt*`) |
| `mtp.{0,1,2}:routed_experts` | some line confirms the routed expert family for that stage |
| `mtp.{0,1,2}:shared_experts` | some line confirms the shared expert family for that stage |
| `draft_param_count` | the draft reports a loaded-parameter total **and** it is exactly the expected one (optional; see below) |
| `required:<name>` | at least one line matches that named pattern |
| `forbidden:<name>` | **no** line matches that named pattern |
| `<stage>:<family>_method` | that stage REPORTS a resolved method for that family — not an `unresolved_values` placeholder, and on `native_family` a native value on **every** stage |

`expert_families` only proves a stage was *mentioned* next to a family word,
which a line carrying no method at all satisfies. `per_stage_method` is the
strong form: without it a log can report one stage properly and merely name
the rest. Its pattern is compiled at contract-load time with `{stage}` and
`{family}` substituted, so a bad regex or a missing `(?P<value>…)` group is a
usage error rather than a traceback mid-run.

A `forbidden:` clause is a veto, never evidence. Absence of a bad line cannot
carry a log on its own — the positive clauses still have to be satisfied, so an
empty log fails no matter how clean it looks.

Exit codes: `0` all evidence present and correct, `1` evidence missing or
wrong, `2` usage error (unreadable log, unusable contract).

### Reading a single-line config dump

A vLLM engine prints the speculative group and the target's own fields on one
line:

```
... speculative_config=SpeculativeConfig(method='dspark', ...), quantization=X, ...
```

An anchor such as `dspark` would otherwise reach past the closing paren and
report `X` — a **target** field — as the draft's resolved path, a false OK for
evidence the gate never read. A quantization match whose span leaves the group
its anchor opened is discarded. To read a field on such a line deliberately,
anchor the pattern on the field itself (`\bquantization=(?P<value>…)`).

### Using it

```bash
docker logs vllm_node 2>&1 | tools/check-dspark-startup-evidence.py
tools/check-dspark-startup-evidence.py --log startup.log --json
```

The default contract matches the log vocabulary these two defects are reported
with. If the runtime words a line differently, retarget the contract instead of
editing the script — the gate stays fail-closed either way:

```bash
tools/check-dspark-startup-evidence.py --contract observed.yaml --log startup.log
```

```yaml
# observed.yaml — any subset of the built-in contract keys
draft_quant_patterns:
  - "(?i)dspark draft dtype[:=]\\s*(?P<value>[A-Za-z0-9_.+-]+)"
mtp_stages: [mtp.0, mtp.1, mtp.2]
```

An override cannot weaken the gate into a no-op: an empty `expert_families` or
`draft_quant_patterns`, an unknown key, a quantization pattern with no
`(?P<value>…)` group, or an emptied `mtp_stages` with no `draft_param_count` to
replace it, is a usage error — not a pass.

### Draft-scoping is enforced, not assumed

A quantization match only counts as the draft's when it reaches its value
through a `draft_scope_markers` token **without** leaving the parenthesised
group it started in.

The marker vocabulary is fixed: `draft`, `dspark`, `speculative`, `speculator`.
A contract may NARROW that set — the shipped ones use `dspark` and `draft` — but
may not widen it, and an unapproved value is a usage error. Otherwise an
override could nominate a field name such as `quantization` as its own
"marker", and a target-only line would satisfy the draft check. Markers match as whole
tokens, so `draft` is not satisfied inside `redraft_config` or
`draftsman_quantization`.

That boundary is decided by Python identifier semantics, not by a regex class.
`\w` excludes combining marks and connector punctuation other than `_`, yet
both continue an identifier. Written unambiguously as escapes:

| Identifier | Trailing character | `\w`? | Continues an identifier? |
| --- | --- | --- | --- |
| `draft\u0308_quantization` | U+0308 COMBINING DIAERESIS (Mn) | no | **yes** |
| `draft\u203fquantization` | U+203F UNDERTIE (Pc) | no | **yes** |

A `\w` boundary called the marker bounded in both, while it was still embedded
in a larger name. The sequence must be **decomposed** to show this: a
precomposed character such as U+1E97 is itself a `\w` character and does not
even contain the literal `draft`, so it demonstrates nothing.

A neighbouring character disqualifies the match when appending it to a valid
identifier keeps it valid; genuine separators (space, punctuation, string
edges) do not.
Both halves are load-bearing, and the second was learned the hard way:

- Without the paren rule, a `dspark` anchor reads past `SpeculativeConfig(...)`
  into the target's `quantization=` field.
- Without the marker rule, anchoring directly on `quantization=` shortens the
  span past the paren and reads that same target field anyway.

Either way the gate would report a value it never read as the draft's. Both are
refused, and emptying `draft_scope_markers` is a usage error rather than a way
around it.

### The shipped 0731 contracts

**On a STOCK, uninstrumented image**, the candidate build
(`v0.1.dev19023+g30038602b`, B12X sparkinfer) does not use the vocabulary the
default contract guesses: it prints no per-stage `mtp.N` expert lines, and
`logger.info_once` collapses the draft's quantization lines into the target's,
so the draft never gets its own.

That is a statement about the stock image, not about the deployment these
contracts describe. With `mods/dspark-draft-quant-evidence` applied — which
both contracts require — the draft DOES emit a per-stage line for each expert
family, carrying the resolved method, the resolved experts path, and the
packing geometry. The contracts read those lines; they do not work around their
absence.

Two contracts cover the deployment, and it is evidenced only when **both**
pass, each on its own node:

| Contract | Node | Reads |
| --- | --- | --- |
| `dspark-evidence-0731-engine.yaml` | APIServer/EngineCore (head) | resolved engine config + the worker-scoped lines |
| `dspark-evidence-0731-worker.yaml` | `Worker_TP<n>` peer | worker-scoped lines only |

```bash
ssh <head>   'docker logs vllm_node 2>&1' | \
  tools/check-dspark-startup-evidence.py --contract tools/dspark-evidence-0731-engine.yaml
ssh <peer>   'docker logs vllm_node 2>&1' | \
  tools/check-dspark-startup-evidence.py --contract tools/dspark-evidence-0731-worker.yaml
```

The worker contract is not a relaxed copy: a peer log has no engine config in
it, so the engine contract fails against one *correctly* rather than passing on
a subset. Each TP rank loads its own draft and reports its own per-stage
quantization and parameter total, so every DSpark clause is asserted in full on
both nodes.

**Both contracts require `mods/dspark-draft-quant-evidence`.** A stock 0731
image resolves the draft's quantization without logging it, so against one the
contracts fail on `draft_quantization` and `required:draft_quant_reported`.
That is the correct result, not a gap to paper over — the draft's path is
genuinely unproven on an uninstrumented image, and the engine's own
`quantization=` field is the target's, not the draft's.

## `derive-dspark-param-count.py`

Where the shipped contracts' `draft_param_count: 97` comes from — so it is
derived, not hand-picked.

This build reports per-stage expert coverage only as a total
(`DSpark draft model loaded: N params`). That total is usable as coverage
evidence precisely because losing an expert family changes it. The script
replays the destination-name mapping in `dspark.py::load_weights` over the
checkpoint's safetensors **headers** — no tensor bytes, no GPU, no effect on a
running server — and prints the healthy total beside the counterfactuals:

```bash
tools/derive-dspark-param-count.py /path/to/snapshots/<revision>
```

```
  mtp.0: routed=4 shared=4 params
  mtp.1: routed=4 shared=4 params
  mtp.2: routed=4 shared=4 params
expected_param_count              : 97
counterfactuals (these must differ, or the count proves nothing):
  missing shared w1/w3 mappings   : 91
  missing routed expert mapping   : 85
```

It exits non-zero if any routed weight matches no expert mapping, or if a
defect would *not* change the total — because then the count would prove
nothing and must not be used as coverage evidence. Re-run it and update the
contracts whenever the checkpoint revision changes.

### Scope

It reads and reports. It patches nothing, and it is deliberately not wired into
`launch-cluster.sh` or any recipe — DSpark's behaviour is not modified here,
only evidenced.

### Tests

```bash
python3 -m unittest tests.test_dspark_startup_evidence -v
```

Fully offline: synthetic logs cover the passing case and every missing-or-wrong
class, asserting the exit code, because that is what a launch procedure keys on.
