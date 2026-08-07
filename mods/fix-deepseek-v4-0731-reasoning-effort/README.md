# DeepSeek-V4-Flash-0731 reasoning-effort encoding fix

This mod makes `reasoning_effort` behave the way the official
`deepseek-ai/DeepSeek-V4-Flash-0731` checkpoint defines it, on a B12X runtime
that was built before upstream vLLM fixed it.

## What is wrong without it

The B12X image lineage was built from vLLM
`30038602b71395f481ef4a6edfe4fcf8551d9c15` (2026-07-30). On that runtime:

- `low`, `minimal`, `medium`, and any unrecognised string collapse to `high` —
  silently, in the public wrapper, before any validation runs.
- `high` is accepted but injects **no** effort preamble at all.
- `max` and `xhigh` inject the *high* text.
- The official `max` prompt does not exist in the runtime.

The API accepts all three levels, so the failure is silent: three different
requests render two different prompts, neither of which is what the checkpoint
specifies.

## What it changes

It ports the Python half of
`vllm-project/vllm@77434861904a9f01ea4818fe9f0c7b2a5c05686e` — "[Frontend]
DeepSeek V4 0731 reasoning effort prompts & mappings", PR #50580, merged
2026-08-04 — onto the installed package, rewriting two files:

- `vllm/tokenizers/deepseek_v4_encoding.py` — replaces the single
  `REASONING_EFFORT_MAX` constant with the official `REASONING_EFFORT_PROMPTS`
  table (`low` empty, `high`, `max`), defaults `None` to `low`, and asserts on
  anything outside that set.
- `vllm/tokenizers/deepseek_v4.py` — maps `low`/`minimal`/`medium` to `low`,
  `max` to `max`, `high` to `high`, `none` to thinking-off, and defaults to
  thinking mode when the caller passes no `thinking` kwarg.

### The one deliberate deviation from upstream

Upstream ends that mapping with a catch-all — `else: reasoning_effort = "high"`
— so an unrecognised value such as `ultra` is **silently escalated to `high`**
in the public `apply_chat_template` wrapper, before the encoder's official-level
assertion can ever see it. The checkpoint contract this mod exists to satisfy
requires the opposite: *"invalid effort strings are rejected or normalized
safely, never silently escalated."*

So this mod replaces that catch-all with an explicit whitelist and a
`ValueError`. The accepted public set is exactly
`none`, `minimal`, `low`, `medium`, `high`, `max`; every one of them keeps
upstream's own mapping and renders the official prompt form byte-for-byte.
Anything else — including `xhigh`, `HIGH`, and the empty string — is refused.

Nothing else differs. `tests/test_deepseek_v4_reasoning_effort.py` compares the
patched encoder byte-for-byte against the upstream post-fix source, and compares
the patched wrapper against upstream's text with that single substitution
applied — so any *other* edit fails the suite. The same suite executes the
public wrapper (with the third-party imports stubbed) to prove the rejection
happens on the served path, not only at the encoding layer.

Upstream's `rust/src/chat/src/renderer/deepseek_v4/` half of that commit is
compiled into the wheel and is out of reach of a runtime mod. It is not needed
here: `--tokenizer-mode deepseek_v4` selects the pure-Python path these two
files implement.

## Applying it

The `deepseek-v4-flash-0731` recipe carries it, so a normal recipe launch needs
nothing extra. Standalone:

```bash
./launch-cluster.sh \
  --apply-mod mods/fix-deepseek-v4-0731-reasoning-effort \
  exec \
  vllm serve deepseek-ai/DeepSeek-V4-Flash-0731 \
    --tokenizer-mode deepseek_v4 \
    ...
```

The patcher is idempotent and fails closed: it validates both files before
writing either, and refuses a runtime whose sources do not match the reviewed
pre-fix shape rather than guessing at a patch.

Set `VLLM_SITE_PACKAGES` if vLLM is not at
`/usr/local/lib/python3.12/dist-packages`.

## Verifying it

```bash
python3 -m unittest tests.test_deepseek_v4_reasoning_effort -v
```

Runs offline. Fixture provenance — the pinned vLLM commits and the checkpoint
revision the goldens come from — is recorded in
`tests/fixtures/deepseek-v4-0731-reasoning-effort/PROVENANCE.md`.

A live server should render three distinct prompts for the same messages:

```bash
for effort in low high max; do
  curl -s localhost:8000/tokenize -H 'Content-Type: application/json' -d "{
    \"model\": \"deepseek-ai/DeepSeek-V4-Flash-0731\",
    \"messages\": [{\"role\": \"user\", \"content\": \"Hello\"}],
    \"chat_template_kwargs\": {\"thinking\": true, \"reasoning_effort\": \"$effort\"}
  }"
done
```
