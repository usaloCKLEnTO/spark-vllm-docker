# DSpark draft quantization evidence

Makes the DSpark draft state its own resolved quantization, per `mtp` stage.

## What is wrong without it

The 0731 runtime resolves the draft's expert quantization and then never says
what it chose. `DeepseekV4FP8Config.get_quant_method` picks between the native
`Mxfp4MoEMethod` and the target-inherited `ModelOptNvFp4FusedMoE` for every
`RoutedExperts` layer, and logs nothing either way. Every nearby message —
`Using B12xExperts`, `expert_dtype resolved to 'fp4'`, the B12X quant-mode
warning — is `logger.info_once`, so the target's identical lines fire first and
suppress the draft's.

The result is a startup log in which the draft's path is simply **absent**. It
cannot be confirmed and it cannot be refuted, which is precisely the state the
evidence gate exists to refuse. There is no honest way to close that gap by
reading harder: the engine's own `quantization=` field sits *outside*
`SpeculativeConfig(...)` and describes the target, so treating it as the
draft's is a mis-attribution, not evidence.

That matters because this is exactly where the known slow path lives. Upstream
vLLM PR #49133 — the draft inheriting the target's ModelOpt NVFP4 path — closed
without merging, and its symptom is 1–4% acceptance with no error anywhere.

## What it changes

Two read-only passes inside the draft's own `load_weights`, in
`vllm/models/deepseek_v4/nvidia/dspark.py`, where the model being described is
unambiguously the draft:

```
self._capture_draft_quant_evidence()   # snapshot, before finalization
self._finalize_moe()
self._log_draft_quant_evidence()       # report, after it
```

**Why two.** `DeepseekV4MegaMoEExperts.finalize_weights()` transforms the
loader-side parameters into MegaMoE views and then drops them —
`self.w13_weight = None; self.w13_weight_scale = None`. Nothing after
`_finalize_moe()` can read the packing geometry, so a single pass placed there
reports `UNKNOWN` on every stage and the gate refuses the run. Reporting must
still happen *after* finalization, so that a reported stage is one that
finalized successfully. The capture therefore snapshots the geometry as
immutable strings — text only, no tensors and no references that could keep
freed storage alive — and the report emits that snapshot.

The patcher enforces the bracket: capture immediately before
`self._finalize_moe()`, report immediately after it and before the
draft-loaded summary. For each stage it prints the resolved quantization
method of both expert families:

```
DSpark draft stage mtp.0 routed_experts quantization: method=DeepseekV4MegaMoEExperts scale_kind=block scale_block=32 weight_dtype=torch.uint8 scale_dtype=torch.uint8 draft_quantization=deepseek_v4_fp8 expert_dtype=fp4 moe_quant_algo=<none> scale_fmt=ue8m0
DSpark draft stage mtp.0 shared_experts quantization: method=Fp8LinearMethod
```

It reads already-constructed attributes and formats strings. It selects no
kernel, changes no dtype, allocates nothing, and moves no weight — DSpark
behaviour is identical with and without it.

`method=` names the implementation the runtime actually built for that layer,
and the geometry beside it proves what that implementation is doing.
`moe_quant_algo` is the switch that would select `ModelOptNvFp4FusedMoE`; the
checkpoint sets none, and that absence is what keeps the native path, so it is
reported as `<none>` rather than a bare `moe_quant_algo=` that would read like
a parse failure.

Anything it cannot resolve is reported as `UNKNOWN` (or `ABSENT` for a missing
module) rather than guessed, and both shipped contracts forbid those tokens —
so a runtime this mod does not understand fails the gate instead of quietly
passing it.

### Where the values come from

Verified against the reviewed runtime class, not assumed. Two attributes that
looked obvious do not exist: there is no `self.quant_config` on
`DSparkDeepseekV4ForCausalLM`, and `DeepseekV4MegaMoEExperts` — a plain
`nn.Module` that never goes through `get_quant_method` — carries no
`quant_method` at all. Both were read by earlier revisions, and both produced
`UNKNOWN`, which the contracts forbid; the second failed a real instrumented
run. Where no `quant_method` exists the module's own type IS the resolved
implementation, and the geometry below is what pins it.

| Field | Source |
| --- | --- |
| `method` | `…ffn.experts` / `.shared_experts` → `.quant_method`, falling back to the module's own type where none exists (see below) |
| `draft_quantization` | `self.draft_model_config.quantization` — the draft's own `ModelConfig` |
| `expert_dtype` | `self.config.expert_dtype`, the same `getattr(..., "fp4")` default `load_weights` uses |
| `moe_quant_algo`, `scale_fmt` | `self.config.quantization_config`, the dict `DeepseekV4FP8Config` reads |
| `scale_kind`, `scale_block`, `weight_dtype`, `scale_dtype` | the routed experts' OWN `w13_weight` / `w13_weight_scale` |

### Why the geometry is the real evidence

`method=` names the implementation, but a name is only as good as the contract
listing it. The packing geometry is read straight off the draft's parameters
and separates the two paths on arithmetic:

| | block | weight | scale |
| --- | --- | --- | --- |
| **MXFP4** (native) | 32 | uint8, two FP4 per byte | uint8 (E8M0) |
| NVFP4 (the defect) | 16 | uint8 | FP8-E4M3 **plus a global scale** |

`scale_block` is reported ONLY when `w13_weight` unpacks to an exact multiple
of the scale width and both are positive. A floor division would have turned a
nonsense scale width of 223 into a respectable-looking 32; that now reports
`UNKNOWN`, which both contracts forbid.

Both contracts assert `scale_kind=block`, `scale_block=32`,
`weight_dtype=torch.uint8` and `scale_dtype=torch.uint8` **per routed stage**.
A single global match would let `mtp.0` vouch for `mtp.1` and `mtp.2`.

Each field is delimited by whitespace or end-of-line at **both** ends, so
neither `320` nor a suffixed `32-evil` satisfies `scale_block=32`, and
`evil-scale_block=32` does not either. A negative lookahead on word characters
is not enough — `-`, `:` and `,` are not word characters.

`Mxfp4MoEMethod` is deliberately NOT listed as a native value: a
quant_method-backed module has no `w13_*` parameters, so it could never satisfy
the geometry — advertising it would promise a passing form that cannot exist.
A build taking that path needs its own contract, re-derived against what it
actually prints.

The injected code lives in `evidence_method.py` as real importable source, so
`tests/test_dspark_draft_quant_evidence_mod.py` drives the exact code that gets
injected — at the real 0731 shape, pinned by
`tests/fixtures/dspark-draft-config-0731.json` — and asserts the emitted lines
satisfy both shipped contracts.

## Applying it safely

Idempotence is decided on the **complete post-state**, never a substring.
Both methods must be present exactly once, be members of the instrumented
class, carry **no decorators**, match `evidence_method.py` byte for byte, and
have exactly one call each — with the calls bracketing a **single**
`self._finalize_moe()` in the required order.

Two of those look redundant and are not. `ast.get_source_segment` starts at the
`def` keyword, so a decorator sits *outside* the compared slice: an added
`@staticmethod` leaves the body byte-identical while breaking every
`self.<name>()` call site. And the bracket only means something around one
finalization — a second `self._finalize_moe()` elsewhere in `load_weights`
would leave the pair straddling the first while the run finalized again
afterwards.

That count is taken over the whole function, not its top-level statements.
A nested call —

```python
self._log_draft_quant_evidence()
if loaded_params:
    self._finalize_moe()      # invisible to a direct-statement scan
```

— leaves the direct count at one, so adjacency still holds around the first
call while the run finalizes a second time, after the geometry has been read.
The single finalization must also BE a direct body statement; if the only one
is nested, there is nothing for the pair to bracket. A
stale variant, a half-application, a reordered pair, or the name in a comment
reports `PARTIAL` and is refused rather than mistaken for done. The result is
compiled before anything is written, and the write is an atomic same-directory
replace, so a refused or failed apply leaves the file byte-identical.

## Why it is a mod and not a tool

`tools/` holds read-only checks run against a live deployment. This one has to
run *inside* the runtime to see the draft's constructed layers, so it is a
patch to the installed package like any other mod.

## Applying it

```bash
mods/dspark-draft-quant-evidence/run.sh
```

The patcher is idempotent and refuses to guess: if its anchor
(`self._finalize_moe()`) is missing, or appears more than once, it exits
non-zero and asks to be re-derived rather than force-applying against a runtime
that has moved.

```bash
# report only, change nothing
mods/dspark-draft-quant-evidence/patch_draft_quant_evidence.py --check \
  /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4
```

## Consumers

Both `tools/dspark-evidence-0731-{engine,worker}.yaml` **require** the lines
this mod emits. Against a stock image they fail on `draft_quantization` and
`required:draft_quant_reported` — the correct result, because the draft's path
really is unproven there.
