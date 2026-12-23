# External draft-model exploration for Qwen3-Next (#215)

**Spec:** #199 · **Ticket:** #215 · **Date:** 2026-12-23
**Machine:** Apple M1 Mac mini (8-core GPU), 16 GB unified memory, AC power, lid
open, no low-power mode.
**Branch:** `ticket/215-external-draft-qwen3next` off `integration/spec-199-work`
(`92bee6a`).
**Target:** `Qwen_Qwen3-Next-80B-A3B-Instruct-IQ4_XS.gguf` (42.8 GB, arch
`qwen3next`, tokenizer `gpt2` + pre `qwen2`, vocab 151936).

Qwen3-Next has no MTP/`nextn` head in its GGUF (spec #198), so speculative
decode can only come from an **external** draft model. This ticket evaluates
draft candidates for tokenizer/vocabulary compatibility, measures draft
acceptance on real prompts where a compatible candidate exists, and records a
verdict. End-to-end decode delta is **not measured** - the reason is below.

## Verdict: DEFER

- **Compatibility is not the blocker.** A Qwen2.5-class 0.5B draft shares the
  target's tokenizer (`gpt2`/`qwen2`), its 151936-token vocabulary, and
  151932/151936 identical token ids (100.00%; the four differences are
  151665-151668, which the target fills with `<tool_response>`,
  `</tool_response>`, ` thinking`, `</think>` and the draft leaves as padding).
- **Acceptance is real but prompt-dependent.** Measured greedy acceptance on
  three real prompts was **45.8% / 83.3% / 54.2%** (mean 61.1%, median 54.2%)
  with Qwen2.5-0.5B-Instruct as the draft.
- **It is deferred, not adopted,** because this engine has **no external-draft
  path** for `qwen3next`: the only `--draft-model` seam is the Gemma-4
  `gemma4-assistant` MTP path (a draft that cross-attends the target KV and
  writes no KV of its own), and `Qwen3NextTraits::load_extra` is a no-op /
  `run_mtp_decode` returns false. There is also no `qwen2` runner to execute
  the draft, and Qwen3-Next's GatedDeltaNet state needs snapshot/rollback on a
  rejected draft. Building that path is a separate, larger project; this
  ticket's evidence says it is worth scoping, not that it is proven.
- **Reject** would be wrong: compatibility is effectively exact and measured
  acceptance is high enough to be interesting. **Adopt** would be wrong: the
  e2e delta is unmeasured and there is nothing to adopt yet.

## Candidate compatibility

Read from GGUF metadata (`tokenizer.ggml.*`). "Identical ids" compares the
token string at each shared id against the target's token list.

| Candidate (local path unless noted) | arch | tokenizer | vocab | identical ids vs target | compatible? |
| --- | --- | --- | ---: | ---: | --- |
| Qwen2.5-0.5B-Instruct Q4_K_M (downloaded for measurement) | `qwen2` | `gpt2`/`qwen2` | 151936 | **151932 / 151936 (100.00%)** | **yes** (4 special ids differ) |
| Qwen3.5-4B-UD-Q4_K_XL | `qwen35` | `gpt2`/`qwen35` | 248320 | 281 / 151936 (0.18%) | no |
| Qwen3.6-35B-A3B-IQ4_XS | `qwen35moe` | `gpt2`/`qwen35` | 248320 | 281 / 151936 (0.18%) | no |
| Qwen4-35B-A3B-UD-IQ4_NL | `qwen4exp` | `gpt2`/`qwen4` | 248320 | 281 / 151936 (0.18%) | no |
| LFM3-Omni-2B-Q4_K_M | `lfm3` | `gpt2`/`lfm2` | 128000 | 8 / 128000 (0.01%) | no |
| gemma-4-12b-it-UD-Q5_K_XL | `gemma4` | `gemma4` | 262144 | 0 / 151936 (0.00%) | no |
| mtp-gemma-4-12b-it | `gemma4-assistant` | `gemma4` | 262144 | 0 / 151936 (0.00%) | no |

**No locally available candidate is vocabulary-compatible.** Every local model
is a newer Qwen generation (248320-token `qwen35`/`qwen4` vocab), an LFM, or a
Gemma. The compatible candidate is a Qwen2.5/Qwen3-generation 0.5B-class draft,
which is not in `/Users/justin/models/gguf`; only its 491 MB Q4_K_M GGUF was
downloaded for the acceptance measurement.

## Draft acceptance (measured)

Method: the target generated a greedy continuation with
`m1infer bench --temperature 0` (prompt + generated token ids are printed by the
bench path). The draft then scored each target prefix teacher-forced - one
llama.cpp `/completion` request per position with `temperature 0`, `top_k 1`,
`cache_prompt` - and its top-1 token was compared with the target's actual next
token. For greedy speculative decoding this is exactly the verifier's accept
test. 48 positions per prompt. The draft ran under `llama-server` from
`/Users/justin/llama-nightly` because m1infer has no `qwen2` runner; the
tokenizer is shared, so the token ids are the same in both engines.

| Prompt | acceptance | k=1 | k=2 | k=3 | k=4 tokens/round |
| --- | ---: | ---: | ---: | ---: | ---: |
| Agent explain (54-token prompt) | 22/48 = **45.8%** | 1.500 | 1.714 | 1.714 | **1.778** |
| Python merge function (30-token prompt) | 40/48 = **83.3%** | 1.846 | 2.400 | 3.000 | **3.692** |
| MoE routing summary (31-token prompt) | 26/48 = **54.2%** | 1.500 | 1.714 | 2.000 | **2.000** |

`tokens/round` is the simulated greedy round yield (accepted drafts + one
corrected/bonus token), not a speedup.

Draft cost: Qwen2.5-0.5B decoded **64.9 tok/s** (15.4 ms/token) on the same
machine. The target decoded at **5.20 / 5.13 / 5.11 tok/s** in these runs
(192-196 ms/token), i.e. one draft token is ~8% of one target token.

## End-to-end decode delta: not measured

The existing speculative seam cannot run this pair:

- `--draft-model` (and models.json `draft_model`) feeds
  `Gemma4AssistantRunner`, which requires a `gemma4-assistant` draft that
  cross-attends the target's shared KV and writes no KV of its own
  (`src/core/gemma4_mtp.cpp`, `src/service/real_engine.cpp`).
- `Qwen3NextTraits` inherits `Qwen35Traits`, whose `load_extra` is empty and
  whose `run_mtp_decode` returns false (`real_engine.cpp:205-212`); the
  `qwen3next` family has no draft hook.
- A Qwen2.5 draft needs its own KV cache and a `qwen2` runner, neither of which
  m1infer has. Verification also has to batch k+1 rows through the target and
  roll back both the paged KV tail and the GatedDeltaNet recurrent state on a
  rejection (the grouped-optimistic-decode work needed SSM snapshots for the
  same reason).

Arithmetic envelope, **clearly not a measurement**. With tokens/round `T`, a
target token at 194 ms, four draft steps at 15.4 ms each, and an unknown verify
cost `V` per round, speedup = `T * 194 / (V + 61.6)`:

| verify cost assumption | agent | code | MoE summary | mean |
| --- | ---: | ---: | ---: | ---: |
| V = 1x decode (194 ms) | 1.35x | 2.80x | 1.52x | 1.89x |
| V = 1.5x decode (292 ms) | 0.98x | 2.03x | 1.10x | 1.37x |
| break-even V (speedup = 1) | 284 ms (1.46x) | 656 ms (3.37x) | 327 ms (1.68x) | 422 ms (2.17x) |

The crux is `V`: a 5-row verify on this Expert-Streamed MoE touches the union of
the experts routed by 5 tokens (512 experts, top-10 per token), so its I/O can
exceed one decode's, and the 0.85 decode hit rate may not hold. The
agent-prompt case only wins if verify stays under ~1.5 decode tokens; the
code-prompt case has a lot of margin. That trade-off needs the real path.

## Contention

Target runs were serial and completed at 1-minute load **1.56-1.84** (below the
2.0 Quiet Run ceiling), no thermal or performance warning from `pmset -g therm`,
swap 133.88 MiB used. Decode (5.11-5.20 tok/s) is within ~3% of the recorded
5.26 baseline, so the runs are consistent with the bucket close-out. The
llama-server draft process (0.5B) was resident during the second and third
target runs but idle while they ran.

## Reproduce

```bash
BIN=/private/var/folders/j3/wvnr2lkd35sgp6yzn_fl772m0000gn/T/opencode/ticket-215-build/src/cli/m1infer
M=/Users/justin/models/gguf/Qwen3-Next-80B-A3B-Instruct-IQ4_XS/Qwen_Qwen3-Next-80B-A3B-Instruct-IQ4_XS.gguf
D=/private/var/folders/j3/wvnr2lkd35sgp6yzn_fl772m0000gn/T/opencode/qwen25-draft/qwen2.5-0.5b-instruct-q4_k_m.gguf

# Target greedy continuation (prints prompt_token_ids / generated_token_ids)
$BIN bench --model "$M" --temperature 0 --prompt "$PROMPT" --max-tokens 48

# Draft server, then score each prefix and compare top-1 with the target ids
/Users/justin/llama-nightly/llama-server -m "$D" -ngl 99 -c 4096 --port 18080

# Metadata / vocabulary compatibility (uses the `gguf` Python package)
python3 - <<'EOF'
from gguf import GGUFReader
# for each model: tokens = GGUFReader(path).fields["tokenizer.ggml.tokens"].contents()
# compare token strings at shared ids; read tokenizer.ggml.model / .pre too
EOF
```

## What would move this off DEFER

1. An external-draft speculative path for the paged families: draft runner +
   draft KV, batched target verify, KV/SSM rollback, behind a default-off flag.
2. A `qwen2`-family draft runner in m1infer (or any compatible 0.5B-class
   draft), so the draft is not an out-of-engine dependency.
3. Then measure on the same prompts: acceptance (expected to reproduce
   46-83%), verify cost `V`, and end-to-end decode tok/s vs the
   non-speculative path. The break-even table above is the go/no-go input.
