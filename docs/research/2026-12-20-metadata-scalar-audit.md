# Metadata scalar audit across the four v1 models (#128)

Part of spec #107. This note is the deliverable for #128: every GGUF metadata
scalar that enters the math is listed per model with its GGUF value, the value
`llama.cpp` actually uses, m1infer's value, and a match status.

Reference source: `ggml-org/llama.cpp` at commit `88405c1af` (the commit cited
by the spec's performance-paths research). It was cloned into a temp directory
outside this repo; no third-party source is vendored here. Citations below are
`file:line` in that tree.

m1infer values are read from the code paths named in the tables, not from a
running model. Metadata was read from the local GGUFs with the `gguf` Python
package (fields only; no weights loaded, no inference).

> Machine-quiet rule: no model was loaded for inference, no `m1infer bench` or
> `serve` was run, and no benchmark was executed for this audit. Parity
> before/after on real weights is therefore **not measured** here; the static
> values are exact and the one behavioral fix is covered by a Tier-1 config
> regression test.

## Files audited

| Model | Architecture | GGUF |
| --- | --- | --- |
| Qwen3.5-4B | `qwen35` | `Qwen3.5-4B-UD-Q4_K_XL.gguf` |
| Qwen3.6-35B-A3B | `qwen35moe` | `Qwen3.6-35B-A3B-IQ4_XS/Qwen_Qwen3.6-35B-A3B-IQ4_XS.gguf` |
| Gemma-4-12b | `gemma4` | `gemma-4-12b-it-UD-Q5_K_XL.gguf` |
| Gemma-4-26B-A4B | `gemma4` (MoE) | `gemma-4-26B-A4B-it-UD-IQ4_NL.gguf` |

## How llama.cpp derives the shared scalars

- `n_embd_head_k` / `n_embd_head_v`: default `n_embd/n_head`, overridden by
  `attention.key_length` / `attention.value_length`
  (`src/llama-model.cpp:1769`, `:1772`; SWA variants `:1794`, `:1795`).
- `n_rot`: default `n_embd_head_k`, overridden by `rope.dimension_count`
  (`src/llama-model.cpp:1777`; SWA `:1798`).
- RoPE base: `rope.freq_base` (`src/llama-model.cpp:1733`); the SWA base comes
  from `rope.freq_base_swa` (`src/models/gemma4.cpp:20`).
- RMS epsilon: `attention.layer_norm_rms_epsilon`
  (`src/models/qwen35.cpp:5`, `src/models/qwen35moe.cpp:7`,
  `src/models/gemma4.cpp:23`).
- Head counts and experts: `src/llama-model.cpp:1714` (heads), `:1722`
  (KV heads), `:1647` (experts), `:1649` (experts used), `:1713` (FFN width).

## Qwen3.5-4B (`qwen35`, dense)

| Scalar | GGUF | llama.cpp effective | m1infer effective | Status |
| --- | --- | --- | --- | --- |
| layers | 32 | 32 (`n_layer() = n_layer_all - nextn`) | 32 (`Qwen35Config::from_gguf`) | match |
| d_model | 2560 | 2560 | 2560 | match |
| FFN width | 9216 | 9216 | 9216 (`d_ff`) | match |
| Q heads | 16 | 16 | 16 | match |
| KV heads | 4 | 4 | 4 | match |
| head dim K / V | 256 / 256 | 256 / 256 (`llama-model.cpp:1769-1772`) | 256 (`d_head = key_length`; V uses the same, equal here) | match |
| rope theta | 10000000.0 | 10000000.0 | 10000000.0 | match |
| rope rotated dims | 64 | 64 (`n_rot_full`) | 64 (`rope_rot_dim`) | match |
| rope freq scale | absent | 1.0 (`rope_freq_scale_train`) | 1.0 (passed to `encode_rope`) | match |
| rope sections | [11,11,10,0] | M-RoPE/IMRoPE (`llama-model.cpp:4028-4034`) | plain NeoX over 64 dims | match for text: IMROPE keeps NeoX ordering (`ggml-cpu/ops.cpp:6570-6576`) and text positions expand to `[p,p,p,0]` (`llama-graph.cpp:280-295`) with section 3 empty |
| attention scale | n/a | `1/sqrt(n_embd_head_v) = 1/16 = 0.0625` (`src/models/qwen35.cpp:349`) | `1/sqrt(d_head) = 1/16` (`src/metal/paged_attention.mm:43-45`, `attn_scale` default 0) | match |
| RMS eps (all norms) | 1e-6 | 1e-6 | 1e-6 | match |
| GDN L2 eps | n/a (from RMS eps) | 1e-6: `build_gdn_l2_norm(... f_norm_rms_eps)` (`src/models/models.h:14`, `qwen35.cpp:472`) | **1e-12** (kernel default; `ssm_config()` did not override) | **MISMATCH (fixed)** |
| GDN q scale | n/a | `1/sqrt(head_v_dim=128)` (`ggml/src/ggml-metal/kernels/gated_delta_net.metal:41`) | `1/sqrt(d_head=128)` (`src/metal/gated_delta_net.mm:164-166`) | match |
| GDN gated-norm eps | n/a | 1e-6 (`f_norm_rms_eps`) | 1e-6 (`norm_eps = rms_norm_eps`) | match |
| GDN gate activation | n/a | SiLU (`qwen35.cpp:290-293`) | SiLU (`GdnGateActivation::Silu`) | match |
| GDN `A` form | n/a | direct `ssm_a` (A_NOSCAN, `qwen35.cpp:100`) | direct (`ssm_a_is_log = false`) | match |
| SSM conv kernel | 4 | 4 | 4 | match |
| SSM state size | 128 | 128 | 128 | match |
| SSM group count | 16 | 16 | 16 | match |
| SSM time-step rank | 32 | 32 | 32 | match |
| SSM inner size | 4096 | 4096 (`ssm_d_inner`) | 4096 (derived `n_v_heads*d_head = 32*128`) | match |
| full-attn interval | 4 | 4 (`qwen35.cpp:17-21`) | 4 (`(layer+1)%4==0`) | match |
| embedding scale | n/a | 1.0 (`build_inp_embd` default, `llama-graph.h:1336`) | 1.0 (no scale after lookup) | match |
| final softcap | absent | none applied by the qwen35 graph | none | match |
| activation | n/a | SwiGLU (`LLM_FFN_SILU`, `qwen35.cpp:509-514`) | SwiGLU (`src/core/qwen35_runner.cpp:432`) | match |
| norm placement | n/a | pre-attn norm, post-attn norm before FFN, residual after FFN (`qwen35.cpp:176-215`) | same (`src/core/qwen35_runner.cpp:279-440`) | match |
| expert top-k norm | n/a | n/a (dense) | n/a | n/a |
| KV quant type | n/a | runtime (`-ctk/-ctv`; benchmark uses Q8_0) | runtime, default Q8_0 | match for the benchmarked configuration |

## Qwen3.6-35B-A3B (`qwen35moe`)

| Scalar | GGUF | llama.cpp effective | m1infer effective | Status |
| --- | --- | --- | --- | --- |
| layers | 41 + nextn 1 | 40 active (`n_layer()`, `hparams.cpp:362-364`) | 40 (`block_count - nextn_predict_layers`) | match |
| d_model | 2048 | 2048 | 2048 | match |
| Q heads | 16 | 16 | 16 | match |
| KV heads | 2 | 2 | 2 | match |
| head dim K / V | 256 / 256 | 256 / 256 | 256 (same) | match |
| rope theta / dims | 1e7 / 64 | 1e7 / 64 | 1e7 / 64 | match |
| attention scale | n/a | 1/16 (`qwen35moe.cpp:334`) | 1/16 | match |
| RMS eps | 1e-6 | 1e-6 | 1e-6 | match |
| GDN L2 eps | n/a | 1e-6 (`models.h:14`, `qwen35moe.cpp:445`) | **1e-12** | **MISMATCH (fixed with the Qwen3.5 config)** |
| GDN q scale / norm eps / activation / A form | n/a | as Qwen3.5 | as Qwen3.5 | match |
| SSM conv/state/group/rank/inner | 4/128/16/32/4096 | same | same | match |
| experts | 256 | 256 | 256 | match |
| experts used | 8 | 8 | 8 (`top_k_experts`) | match |
| expert FFN | 512 | 512 (`n_ff_exp`) | 512 (`expert_ff`) | match |
| shared-expert FFN | 512 | 512 (`n_ff_shexp`) | 512 (`shared_ff`) | match |
| top-k normalization | n/a | renormalize (`norm_w=true`, `qwen35moe.cpp:489`; `llama-graph.cpp:2550-2570`) | renormalize (`src/core/qwen35moe_runner.cpp:571-575`) | match |
| expert weight scale | absent | 0.0 → no-op (`llama-graph.cpp:2572-2575`) | no scale | match |
| router gating | n/a | softmax over all experts (`llama-graph.cpp:2453-2457`) | softmax over all experts | match |
| shared-expert gate | n/a | sigmoid (`qwen35moe.cpp:508-520`) | sigmoid (`src/core/qwen35moe_runner.cpp:425`) | match |
| activation | n/a | SiLU experts + shared (`qwen35moe.cpp:489`, `:496`) | SwiGLU (`qwen35moe_runner.cpp:595`, `:421`) | match |
| embedding scale | n/a | 1.0 | 1.0 | match |
| final softcap | absent | none | none | match |
| KV quant type | n/a | runtime (Q8_0 in the benchmark) | runtime, default Q8_0 | match |

## Gemma-4-12b (`gemma4`, dense)

| Scalar | GGUF | llama.cpp effective | m1infer effective | Status |
| --- | --- | --- | --- | --- |
| layers | 48 | 48 | 48 | match |
| d_model | 3840 | 3840 | 3840 | match |
| FFN width | 15360 | 15360 | 15360 | match |
| Q heads | 16 | 16 | 16 | match |
| KV heads | per-layer array (8 on SWA, 1 global) | same array (`llama-model.cpp:1722`) | same array (`n_kv_heads_per_layer`) | match |
| SWA pattern | 5×true, 1×false | same (`gemma4.cpp:6`) | same | match |
| head dim SWA / global | 256 / 512 | 256 / 512 (`llama-model.cpp:1769`, `:1794`) | 256 / 512 | match |
| value dim SWA / global | 256 / 512 | 256 / 512 | 256 / 512 | match |
| rope theta SWA / global | 1e4 / 1e6 | 1e4 (`gemma4.cpp:20`) / 1e6 (`llama-model.cpp:1733`) | same | match |
| rope rotated dims SWA / global | 256 / 512 | 256 / 512 (`n_rot_swa` / `n_rot_full`) | 256 / 512 | match |
| `rope_freqs.weight` | [256] F32 | applied on global layers (`gemma4.cpp:101-104`, `llama-model.cpp:3044-3055`; divisor in `ggml-cpu/ops.cpp:6341`) | applied on global layers (`src/core/gemma4_runner.cpp:347-356`) | match |
| attention scale | n/a | **1.0** (`gemma4.cpp:12`) | **1.0** (`src/core/gemma4_runner.hpp:108`) | match |
| RMS eps (all norms) | 1e-6 | 1e-6 | 1e-6 | match |
| sliding window | 1024 | 1024 (`gemma4.cpp:22`) | 1024 | match |
| final softcap | 30.0 | 30.0 (`gemma4.cpp:27`, applied `:503-506`) | 30.0 (`gemma4_runner.cpp:946-952`) | match |
| shared KV layers | 0 | 0 (`gemma4.cpp:9`) | 0 (throws if non-zero) | match |
| per-layer embedding | 0 | 0 (`gemma4.cpp:24`) | 0 (throws if non-zero) | match |
| embedding scale | n/a | `sqrt(n_embd)` (`gemma4.cpp:199`) | `sqrt(d_model)` (`gemma4_runner.cpp:922-925`) | match |
| activation | n/a | GeGLU (`LLM_FFN_GELU`, `gemma4.cpp:380`, `:429`) | GeGLU tanh (`gemma4_runner.cpp:385`) | match |
| norm placement | n/a | pre-attn, post-attn sandwich, post-FFN sandwich (`gemma4.cpp:283-435`) | same (`gemma4_runner.cpp:327-400`) | match |
| V handling on global layers | no `attn_v` tensor | `V = K`, unweighted RMS norm (`gemma4.cpp:321-334`) | same (`gemma4_runner.cpp:335-341`) | match |
| layer output scale | tensor [1] per layer | multiplied after residual (`gemma4.cpp:466-468`) | same (`gemma4_runner.cpp:394-399`) | match |
| KV quant type | n/a | runtime (Q8_0 in the benchmark) | runtime, default Q8_0 | match |

## Gemma-4-26B-A4B (`gemma4`, Expert-Streamed MoE)

| Scalar | GGUF | llama.cpp effective | m1infer effective | Status |
| --- | --- | --- | --- | --- |
| layers / d_model | 30 / 2816 | 30 / 2816 | 30 / 2816 | match |
| dense FFN | 2112 | 2112 | 2112 (`d_ff`) | match |
| experts / used | 128 / 8 | 128 / 8 | 128 / 8 | match |
| expert FFN | 704 | 704 (`n_ff_exp`) | 704 (`expert_ff`) | match |
| KV heads | array (8 SWA, 2 global) | same | same | match |
| SWA pattern / window | 5:1 / 1024 | same | same | match |
| head dim / rope dim | 512 global, 256 SWA | same | same | match |
| rope theta / freq factors | 1e6 / 1e4; `rope_freqs` [256] | as Gemma-4-12b | as Gemma-4-12b | match |
| attention scale | n/a | 1.0 | 1.0 | match |
| RMS eps | 1e-6 | 1e-6 | 1e-6 | match |
| final softcap | 30.0 | 30.0 | 30.0 (`gemma4moe_runner.cpp:314-318`) | match |
| router input | n/a | `rms_norm(attn_out) * (1/sqrt(d)) * ffn_gate_inp.scale` (`gemma4.cpp:394-397`) | `rms_norm(attn_out, ffn_gate_inp.scale)` then logits `* 1/sqrt(d)` (`gemma4moe_runner.cpp:677-684`) | match (same product) |
| router gating | n/a | softmax | softmax | match |
| top-k normalization | n/a | renormalize (`norm_w=true`, `gemma4.cpp:406`) | renormalize (`gemma4moe_runner.cpp:590-592`) | match |
| expert weight scale | n/a | 1.0 → no-op (`gemma4.cpp:407`) | no scale | match |
| expert down scale | per-expert tensor [128] | applied through the weight scale on `ffn_down_exps` | applied in the MoE kernel (`ffn_down_exps.scale`) | match |
| activation | n/a | GeGLU (`gemma4.cpp:406`) | GeGLU (`gemma4moe_runner.cpp:612`) | match |
| embedding scale | n/a | `sqrt(n_embd)` | `sqrt(d_model)` (`gemma4moe_runner.cpp:510-519`) | match |
| KV quant type | n/a | runtime (Q8_0) | runtime, default Q8_0 | match |

## Mismatches

| Model(s) | Scalar | llama.cpp | m1infer (before) | Disposition |
| --- | --- | --- | --- | --- |
| Qwen3.5-4B, Qwen3.6-35B-A3B | GatedDeltaNet Q/K L2 epsilon | 1e-6 (`f_norm_rms_eps`) | 1e-12 (kernel default) | **Fixed**: `Qwen35Config::ssm_config()` sets `l2_eps = rms_norm_eps`; pinned by the Tier-1 case `Qwen35Config GatedDeltaNet L2 epsilon follows llama.cpp's RMS epsilon` in `tests/test_qwen35_runner.cpp`. |

Totals: **4 models audited, 1 real mismatch** (one shared Qwen GDN scalar,
affecting two models). No Gemma mismatch.

The numerical effect is tiny for ordinary activations (`sqrt(sum + 1e-6)` vs
`sqrt(sum + 1e-12)`), but it is the wrong reference epsilon and it is exactly
the kind of one-line metadata/constant error #128 exists to rule out.

## Notes, non-mismatches and latent risks

- **Attention scale is per family, not assumed**: Qwen uses
  `1/sqrt(n_embd_head_v)`, Gemma uses `1.0`. Both match. m1infer's Qwen scale is
  derived from `key_length`; it agrees only because `key_length ==
  value_length` for both Qwen models (256). A future model with different K/V
  head dims would need the V dim.
- **`attention.value_length` is not read by m1infer**; it uses `d_head` for K
  and V. Values are equal for all four models, so this is a match today.
- **M-RoPE sections** (`rope.dimension_sections`) are not read; for text-only
  positions the IMROPE layout is NeoX-equivalent (see the Qwen3.5 row).
- **`ssm.inner_size`** is not read; it is derived as
  `time_step_rank * state_size`, which equals the GGUF 4096 for both Qwen
  models.
- **Latent default divergence**: `Gemma4Config::final_logit_softcapping`
  falls back to 0.0 when the key is absent, while llama.cpp's hparam default is
  30.0. Both audited GGUFs carry the key (30.0), so this is not active.
- **qwen4exp is out of scope.** Its `Qwen4ExpConfig::ssm_config()` still uses
  the kernel's 1e-12 L2 default even though llama.cpp's qwen4exp graph also
  passes `f_norm_rms_eps` (`src/models/qwen4exp.cpp:1320`). Worth a follow-up
  when qwen4exp returns to scope.
- **KV quant type** is a runtime choice, not GGUF metadata. The parity
  harness runs both sides with Q8_0 (`-ctk q8_0 -ctv q8_0`), which is also
  m1infer's default; llama.cpp's own default would be F16.

## Verification

- `test_qwen35_runner`: 13/13 cases, 115/115 assertions pass (includes the new
  L2-epsilon case).
- Parity on real weights: **not run** (machine-quiet rule). The
  first-diverging-stage bisect for the affected models belongs to #108/#109.
