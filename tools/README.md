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

Exit codes: `0` all evidence present and correct, `1` evidence missing or
wrong, `2` usage error (unreadable log, unusable contract).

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
`draft_quant_patterns`, an unknown key, or a quantization pattern with no
`(?P<value>…)` group is a usage error, not a pass.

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
