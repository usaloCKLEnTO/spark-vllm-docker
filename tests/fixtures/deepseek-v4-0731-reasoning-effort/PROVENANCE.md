# Fixture provenance — DeepSeek-V4-Flash-0731 reasoning effort

Every fixture here is a verbatim copy of a pinned upstream artifact. Nothing in
this directory is hand-written except `generate_golden.py` and this file.

## `vllm-30038602/` — the runtime the mod patches

The two files the mod rewrites, taken unmodified from the vLLM commit the B12X
image lineage was built from:

| File | Source |
| --- | --- |
| `deepseek_v4.py` | `vllm-project/vllm@30038602b71395f481ef4a6edfe4fcf8551d9c15:vllm/tokenizers/deepseek_v4.py` |
| `deepseek_v4_encoding.py` | `vllm-project/vllm@30038602b71395f481ef4a6edfe4fcf8551d9c15:vllm/tokenizers/deepseek_v4_encoding.py` |

```
sha256  b710debe021e80cbc9935ca37a11df9133bbc50f2d4807470d2de372f0054e20  deepseek_v4.py
sha256  20eb61abe97be7607fd12e2b929faef91743cd2699ad9a4e032b54237d137694  deepseek_v4_encoding.py
```

Commit `30038602` is dated 2026-07-30. The upstream reasoning-effort correction
landed later, in `vllm-project/vllm@77434861904a9f01ea4818fe9f0c7b2a5c05686e`
("[Frontend] DeepSeek V4 0731 reasoning effort prompts & mappings", PR #50580,
2026-08-04), so this lineage predates it. Both fixture files are byte-identical
to the pre-image of that commit's diff — no other change touched them in
between, which is why the mod reproduces the upstream correction exactly rather
than approximating it.

## `vllm-77434861/` — upstream's post-fix sources, used as the fidelity baseline

The mod is **not** byte-identical to these files, and the difference is
deliberate and singular. `deepseek_v4_encoding.py` is reproduced exactly.
`deepseek_v4.py` is reproduced exactly except for upstream's catch-all tail in
`apply_chat_template`:

```python
            else:
                reasoning_effort = "high"
```

Upstream keeps that branch, so an unrecognised external effort — `ultra`,
`xhigh`, `HIGH`, `""` — is rewritten to `high` in the public wrapper *before*
`encode_messages`' `assert reasoning_effort in REASONING_EFFORT_PROMPTS` can
refuse it. That is a silent escalation, and the checkpoint contract the goldens
below come from forbids it. The mod therefore substitutes an explicit `high`
branch plus a `ValueError` for that tail and changes nothing else.

`TestUpstreamFidelity` encodes this honestly: it re-derives the whole expected
`deepseek_v4.py` as upstream's text with that one substitution applied, so the
deviation is pinned in the test rather than merely described here, and any
additional edit still fails.

## `golden/` — the official prompt forms

Rendered by `encoding/encoding_dsv4.py` as published in the pinned checkpoint
revision, via `generate_golden.py`:

- repo: `deepseek-ai/DeepSeek-V4-Flash-0731`
- revision: `9e165c30e2704aec5d9d593cce3eebd58bbef1cb`
- `encoding/encoding_dsv4.py` sha256:
  `abc0d26120250dda0ae077dc64aa28836026e61e970854aaeb792445e6a0dde6`

The checkpoint's `REASONING_EFFORT_PROMPTS` table and `DEFAULT_REASONING_EFFORT`
are byte-identical to the ones vLLM `77434861` introduces. The goldens are
therefore the checkpoint's own output, and a passing test means the patched
runtime agrees with the checkpoint rather than with this repository.
