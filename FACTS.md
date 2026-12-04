# FACTS.md: Serving GLM-5.3 on Modal, with proxies and honest labels

Single source of truth for this study. The repo, the website, the slide deck and the companion
book all draw from this file and must not contradict it. A number that is not here, and not in a
run manifest, does not go into any surface.

Facts were fetched on **2026-12-04** unless a row says otherwise. Prices and versions move, so
re-check the ones marked for run day (section 2.1 and section 4) before any paid run.

---

## 0. The honesty rule (read first, applies to every surface)

The study runs from a laptop and rents GPUs by the second on Modal, within a small free credit.
That budget buys every study in full on cheap proxy models, plus one hard-capped GLM-5.3 session.
It does not buy GLM-5.3 numbers at full statistical rigour. So every number on every surface
carries exactly one of five labels, and a row never claims more than its label allows.

| Label | Meaning |
|---|---|
| REF | A figure from a cited primary source, carried with its URL. We cite it; we did not produce it. |
| MEASURE | A value produced by a run of the harness. MEASURE means carries a run ID (`run-<id>`). A MEASURE row with no run yet says `pending` and gives the command that will produce it. |
| CALC | Arithmetic on pinned facts, shown as arithmetic. It is not a measurement. |
| MODEL | Simulator output. It names the simulator version and the run IDs it was calibrated on, and it is always shown with its validation error against held-out measured points, or marked `pending` until that validation exists. |
| PROXY | Measured on a stand-in model (GLM-4.7-Flash or Qwen3.6), not on GLM-5.3. A PROXY value carries a run ID (or `pending`) and names the proxy model. PROXY results are never presented as GLM-5.3 results. |

In words:

- **REF** rows are model-card facts, datasheet numbers, prices and tool versions.
- **MEASURE** means carries a run ID. A serving metric such as p95 TTFT, p99 latency, success
  rate, goodput or the concurrency ceiling has a value only when a manifest produced it. Until
  then the row says `pending`. A published result number is rendered from a run manifest, never
  typed by hand.
- **CALC** is used for weight-memory sizing, per-token KV bytes and rate-times-hours costs. Where a
  quantity needs a detail we have not pinned, it becomes a MEASURE row rather than a guess.
- **MODEL** output names the simulator version and the run IDs it was calibrated on, shows its
  validation error (or `pending`), and is never mixed with measurements in one cell.
- **PROXY** results may transfer to GLM-5.3 only at short contexts (2k tokens or fewer), and only
  through the anchor session (WP-25) or a MODEL row shown with its validation error; otherwise a
  transfer is a hypothesis. Long-context findings stay proxy-only. A PROXY value names the proxy model it was measured on and carries a
  run ID (or `pending`); without one it is not printed.

A results table may mix labels, one label per row. It may never show a PROXY, MODEL or
`pending` value as if it were a GLM-5.3 measurement. Failed and aborted runs keep their manifests
and are reported.

Two smaller disciplines that a sharp reader checks:

- **Sparsity caveat on GPU FLOPS.** NVIDIA's headline Tensor Core TFLOPS often include 2:4
  structured sparsity. Dense throughput, which is what dense LLM inference actually uses, is half
  the headline number. Both are recorded in section 2 where the source gives them.
- **MoE resident-weight caveat.** GLM-5.3 activates about 40B parameters per token, but all 753B
  parameters live in GPU memory at once. Sizing uses the total count, not the active count.

---

## 1. The model: GLM-5.3

| Property | Value | Label | Source |
|---|---|---|---|
| Model id | `zai-org/GLM-5.3`, architecture `glm_moe_dsa` (`GlmMoeDsaForCausalLM`) | REF | [HF: zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) · [config.json](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json) |
| Developer | Z.ai | REF | [HF: zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) |
| Release | August 2026 | REF | [artificialanalysis.ai/models/glm-5-3](https://artificialanalysis.ai/models/glm-5-3) |
| Total parameters | 753B (753,329,940,480 in the Hub's safetensors parameter summary) | REF | [HF: zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) |
| Active parameters per token | ~40B (Mixture-of-Experts). The vLLM recipe says "~743B (39B active)"; this study uses the Hub's 753B and Artificial Analysis's ~40B, and flags the recipe's rounder, lower figures as a discrepancy it did not resolve | REF | [artificialanalysis.ai/models/glm-5-3](https://artificialanalysis.ai/models/glm-5-3) · [recipes.vllm.ai/zai-org/GLM-5.3](https://recipes.vllm.ai/zai-org/GLM-5.3) |
| Experts | 256 routed, 8 active per token, plus 1 shared | REF | [config.json](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json) |
| Context window | 1,048,576 positions (`max_position_embeddings`); "1M tokens" | REF | [config.json](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json) · [artificialanalysis.ai/models/glm-5-3](https://artificialanalysis.ai/models/glm-5-3) |
| Weight precision | Natively FP8 (`e4m3`, 128 × 128 block scales, dynamic activations); embeddings and `lm_head` stay unconverted. Tensor census from the Hub's safetensors parameter summary (elements, not bytes): 751,226,191,872 F8_E4M3, 2,103,729,152 BF16, 19,456 F32. The summary's F32 count omits the `*weight_scale_inv` block scales (section 3) | REF | [HF: zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) (Hub API: https://huggingface.co/api/models/zai-org/GLM-5.3) · [config.json](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json) |
| Layers | 78 | REF | [config.json](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json) |
| Attention | Multi-head latent attention (`kv_lora_rank` 512, `qk_rope_head_dim` 64) with a sparse-attention indexer (`index_head_dim` 128, `index_n_heads` 32, `index_topk` 2048). 21 of the 78 layers run their own indexer (`full`: layers 0, 1, 2, then every fourth layer from 6 to 74); the other 57 share one (`index_topk_freq` 4) | REF | [config.json](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json) |
| Multi-token prediction (MTP) | One MTP layer (`num_nextn_predict_layers` 1); the vLLM recipe enables it with `--speculative-config.method mtp` | REF | [config.json](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json) · [recipes.vllm.ai/zai-org/GLM-5.3](https://recipes.vllm.ai/zai-org/GLM-5.3) |
| Thinking | Always on (the vLLM recipe: the generation prompt opens a `<think>` block unconditionally). Only `reasoning_effort` is controllable: `low`, `high` or `max`; it defaults to `max` if omitted or set to any other value (the model card) | REF | [recipes.vllm.ai/zai-org/GLM-5.3](https://recipes.vllm.ai/zai-org/GLM-5.3) (always on) · [HF: zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) (effort levels) |
| Chat-template flag | `clear_thinking` defaults to `false`; the card recommends `true` for chat | REF | [HF: zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) |
| Licence | MIT-like licence (Z.AI copyright) with a security-review clause for very large model-as-a-service operators; it does not restrict publishing benchmarks. The grant names "publish" among the permitted acts. The clause is triggered when the licensee or any of its affiliates operates a Model as a Service business and the aggregate revenue of the licensee and its affiliates exceeds 10 billion US dollars over any consecutive 12 months; the licensee must then pass Z.AI's security review before using the software or its derivatives for any commercial purpose | REF | [GLM-5.3 LICENSE](https://huggingface.co/zai-org/GLM-5.3/blob/main/LICENSE) |

Note on provenance: the Hugging Face card does not state the active-parameter count, the maximum
output length or the MTP acceptance length for GLM-5.3. The first comes from Artificial Analysis
(the vLLM recipe gives a slightly different figure, see the row above); the other two are under
"Facts not yet pinned" below. The card's `163,840`-token figure is the generation limit of its own
evaluation runs, not a model limit.

### GLM-5.2 (superseded; rows kept for continuity, all REF)

Artificial Analysis marks GLM-5.2 deprecated and superseded by GLM-5.3 (REF, [source](https://artificialanalysis.ai/models/glm-5-2)). These rows were pinned
before the target moved and stay as labelled references; nothing in the study is served on them.
An earlier "maximum output tokens" row was an evaluation generation setting, not a model limit,
and is dropped for the same reason section 7 refuses that kind of evidence.

| Property | Value (GLM-5.2 REF) | Label | Source |
|---|---|---|---|
| Release date | 2026-06-13 | REF | [morphllm.com/glm-5-2](https://www.morphllm.com/glm-5-2) |
| Total parameters | 753B (one aggregator paraphrased 744B; the card figure is used) | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| Active parameters / token | ~40B (Mixture-of-Experts) | REF | [artificialanalysis.ai/models/glm-5-2](https://artificialanalysis.ai/models/glm-5-2) |
| Context window | 1,000,000 tokens | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| Licence | MIT, no regional limits (as pinned earlier; the GLM-5.3 licence in section 1 is the one that applies to this study) | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| Attention | Sparse attention with IndexShare (one indexer reused across every four sparse-attention layers) | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| Speculative decoding | Improved MTP layer, acceptance length up to +20% | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |

### Proxy models and quantised variants

Cheap stand-ins carry the studies; each result measured on one is labelled PROXY. Weight sizes are
the sums of the `.safetensors` files in each repository's file listing.

| Model | Precision | Weights on disk | Licence | Role | Label | Source |
|---|---|---|---|---|---|---|
| `zai-org/GLM-4.7-Flash` | BF16 | 62,444,175,504 B (58.16 GiB); about 31B parameters, a "30B-A3B" MoE; context window 202,752 positions (`max_position_embeddings` in config.json, `model_type` `glm4_moe_lite`); 1×H200 | MIT | Primary proxy; shares GLM-5.3's `tokenizer.json` byte for byte (SHA-256 `19e77364…`). The chat template and the reasoning-parser name differ (see note) | REF | [HF: zai-org/GLM-4.7-Flash](https://huggingface.co/zai-org/GLM-4.7-Flash) · [tokenizer.json](https://huggingface.co/zai-org/GLM-4.7-Flash/blob/main/tokenizer.json) · [GLM-5.3 tokenizer.json](https://huggingface.co/zai-org/GLM-5.3/blob/main/tokenizer.json) · [config.json](https://huggingface.co/zai-org/GLM-4.7-Flash/blob/main/config.json) |
| `zai-org/GLM-5.3-Flash` | Native FP8 (`quantization_config` e4m3, dynamic activations); model_type `glm5_next` (`Glm5NextForConditionalGeneration`) | 328,337,455,672 B (305.79 GiB); 321,323,031,390 parameters in the Hub summary (the summary omits the F32 block scales, as for GLM-5.3) | MIT | Related model, **not the 1-GPU proxy**: its weights exceed one H200's memory (section 3 CALC). Listed because the vLLM recipe and PR #62424 cover it alongside GLM-5.3 | REF | [HF: zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) · [Hub API](https://huggingface.co/api/models/zai-org/GLM-5.3-Flash?blobs=true) |
| `Qwen/Qwen3.6-35B-A3B-FP8` | FP8 (some BF16 tensors) | 37,463,662,160 B (34.89 GiB); 35B total, 3B active | Apache-2.0 | Secondary proxy: second capacity curve and the weight-precision study | REF | [HF: Qwen/Qwen3.6-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8) |
| `nvidia/Qwen3.6-35B-A3B-NVFP4` | Mixed precision (`quant_algo` `MIXED_PRECISION` in config.json, `--quantization modelopt`). Per its `quantized_layers`: the MoE experts and shared experts are `W4A16_NVFP4` (4-bit weights, group size 16, weight-only), the attention projections are FP8, and `lm_head` is also `W4A16_NVFP4`; `mtp*` is excluded. The card says only MoE linear operators are quantized and lists Hopper and Blackwell; the config covers more modules than the card says, and its `config_groups` list 4-bit input activations for the NVFP4 group while `quantized_layers` says `W4A16`, so the activation precision actually used is a WP-21 MEASURE item. WP-21 must record the quantized modules from the loaded model | 23,424,338,320 B (21.82 GiB) | Apache-2.0 | NVFP4 arm of the weight-precision study | REF | [HF: nvidia/Qwen3.6-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4) · [config.json](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4/raw/main/config.json) |
| `Inferact/GLM-5.3-NVFP4` | NVFP4 (ModelOpt); base `zai-org/GLM-5.3-BF16` | 464,822,832,448 B (432.90 GiB) | "other" on the card (text not on the page) | GLM-5.3 NVFP4 checkpoint named for vLLM; GLM-scale precision work is parked | REF | [HF: Inferact/GLM-5.3-NVFP4](https://huggingface.co/Inferact/GLM-5.3-NVFP4) |
| `nvidia/GLM-5.3-NVFP4` | NVFP4 (ModelOpt) | 464,143,549,144 B (432.27 GiB) | NVIDIA Open Model Agreement, with the GLM-5.3 licence as additional information (card front matter `license: other`) | Alternative GLM-5.3 NVFP4 checkpoint. **SGLang-only**: its model card lists SGLang as the only supported runtime engine (and as the acceleration engine), on NVIDIA Blackwell with a B300 test machine; it is not a vLLM checkpoint | REF | [HF: nvidia/GLM-5.3-NVFP4](https://huggingface.co/nvidia/GLM-5.3-NVFP4) |

Notes:
- GLM-4.7-Flash's own card gives the vLLM flags `--tool-call-parser glm47` and
  `--reasoning-parser glm45`, and MTP with `num_speculative_tokens 1`; the GLM-5.3 recipe uses
  `glm47` for both parsers. "Same tokenizer and parsers" therefore holds for the tokenizer file and
  the tool-call parser only. Reasoning-parser equivalence is not assumed (see "Facts not yet
  pinned").
- The `Qwen3.6` linear-attention hybrid behaves differently from GLM for prefix caching and KV, so
  it is used only for the weight-precision study and a second capacity curve.

### 1.1 Published quality benchmarks (all REF: we cite, we did not run them)

These describe model quality, not serving performance. They belong on a surface only as context
for "what is being served", never as a claim about our serving runs.

GLM-5.3, from its own model card (a subset of the card's table; the card also compares other
vendors' models):

| Benchmark | GLM-5.3 score | Label | Source |
|---|---|---|---|
| Terminal Bench 2.1 | 88.2 | REF | [HF: zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) |
| DeepSWE (v1.1) | 66.9 | REF | [HF: zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) |
| FrontierSWE | 78.1 | REF | [HF: zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) |
| CyberGym | 84.5 | REF | [HF: zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) |
| Toolathlon Verified | 73.0 | REF | [HF: zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) |
| HLE w/ Tools | 62.5 | REF | [HF: zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) |

GLM-5.2 scores (superseded; REF as pinned earlier):

| Benchmark | GLM-5.2 score (REF) | Label | Source |
|---|---|---|---|
| Humanity's Last Exam (HLE) | 40.5 | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| HLE (with tools) | 54.7 | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| AIME 2026 | 99.2 | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| GPQA-Diamond | 91.2 | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| SWE-bench Pro | 62.1 | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| Terminal-Bench 2.1 (Terminus-2) | 81.0 | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| FrontierSWE | 74.4 | REF | [morphllm.com/glm-5-2](https://www.morphllm.com/glm-5-2) |

Note (REF, GLM-5.3 card): its own GLM-5.2 column gives Terminal Bench 2.1 as 81.0 and HLE w/ Tools as
54.7, matching the two rows above. It gives FrontierSWE as 67.5 against 74.4 here; the evaluations
were run at different dates by different parties, so the two are not interchangeable.

### 1.2 Hosted API pricing (REF, provider-dependent)

We serve the open weights ourselves. A hosted endpoint is only the cost baseline against which
the self-hosted cost per million SLO-compliant output tokens is compared. The analysis will read
`data/hosted_prices.json` (the same values as the GLM-5.3 rows of this table, with `source`, `retrieved_at` and the
input/output mix as fields; the loader is WP-07); a test checks that each price in the file agrees
with a row of this table. Until WP-07, `analysis/cost_per_goodput.py` still carries the older
hosted-price constants of the previous model generation. Those are not FACTS numbers and must not be published. All prices are
US dollars per million tokens, retrieved 2026-12-04. Quantisation and tier come from the
OpenRouter endpoints listing (REF, [openrouter.ai/api/v1/models/z-ai/glm-5.3/endpoints](https://openrouter.ai/api/v1/models/z-ai/glm-5.3/endpoints))
and are recorded in the row names: hosted rows are not all the same precision as the FP8 weights
this study serves.

| Item | Input | Output | Label | Source |
|---|---|---|---|---|
| Z.ai first-party list price, GLM-5.3 | $1.40 | $4.40 | REF | [artificialanalysis.ai/models/glm-5-3](https://artificialanalysis.ai/models/glm-5-3) |
| OpenRouter listing, lowest output price, GLM-5.3 (Relace, fp4) | $0.0698 | $1.32 | REF | [openrouter.ai/z-ai/glm-5.3](https://openrouter.ai/z-ai/glm-5.3) |
| OpenRouter listing, highest output price, GLM-5.3 (Baseten fast tier, fp8; the same $2.10 / $6.60 is listed for the Parasail fp4 and Fireworks fast tiers) | $2.10 | $6.60 | REF | [openrouter.ai/z-ai/glm-5.3](https://openrouter.ai/z-ai/glm-5.3) |
| OpenRouter listing, Z.AI endpoint, GLM-5.3 (fp8) | $1.40 | $4.40 | REF | [openrouter.ai/.../endpoints](https://openrouter.ai/api/v1/models/z-ai/glm-5.3/endpoints) |
| Z.ai first-party list price, GLM-5.2 (superseded) | $1.40 | $4.40 | REF | [artificialanalysis.ai/models/glm-5-2](https://artificialanalysis.ai/models/glm-5-2) |

| Item | Value | Label | Arithmetic and source |
|---|---|---|---|
| Blended price at the reference mix, Z.ai list price | $2.40 per million TOTAL tokens (input plus output) | CALC | (512 × 1.40 + 256 × 4.40) / 768 = 2.40, the 512-in / 256-out request of section 5.1; mix stored in `data/hosted_prices.json` |
| Hosted cost per million OUTPUT tokens at the reference mix, Z.ai list price | $7.20 per million output tokens | CALC | 2 × 1.40 + 4.40 = 7.20: every output token comes with 512 / 256 = 2 input tokens, so one million output tokens carry two million input tokens (equivalently 2.40 × 768 / 256 = 7.20). Valid only at this mix and with no cache hits |
| Cache-read price, GLM-5.3, Z.AI endpoint on OpenRouter | $0.26 per million input tokens | REF | The endpoint's `input_cache_read` field; [openrouter.ai/.../endpoints](https://openrouter.ai/api/v1/models/z-ai/glm-5.3/endpoints). Other endpoints list other cache-read prices |
| Cache-read price implied by Artificial Analysis | about $0.27 per million | CALC | 1.40 × (1 − 0.81) = 0.266: Artificial Analysis states an 81% cache discount and no dollar figure ([artificialanalysis.ai/models/glm-5-3](https://artificialanalysis.ai/models/glm-5-3)). It differs slightly from the cited $0.26 (0.266 against 0.26); the cited figure is the one to use |

**Like with like.** The study's unit is cost per million **output** tokens (section 5). The $2.40
blend is per million **total** tokens, so it must not be set against a self-hosted cost per million
output tokens. The cost loader (WP-07) compares the self-hosted figure with the $7.20 row (or with
a price recomputed the same way for another mix), never with $2.40. The $7.20 is also like-with-like
only against the **primary token basis** (all generated tokens, section 5): hosted providers bill
reasoning tokens as output tokens, so a cost per million *visible* tokens only must not be set
against it.

Notes:
- The OpenRouter page lists many providers and variants; a provider can appear more than once, and
  the page says more prices exist than it lists. The low and high rows above are the extremes of the
  listing as fetched, not a market range.
- Replaced figures: an earlier version of this file gave a "median" of $1.40 / $4.40 and OpenRouter
  GLM-5.2 (REF) input and output price ranges. The $1.40 / $4.40 pair is Z.ai's own list price (many
  providers charge the same), not a median, and the ranges do not reproduce from today's listing,
  so they are dropped rather than carried forward.
- The mix is a token-share assumption (512 input, 256 output), not a measurement. The cache-hit
  share is taken as zero.

---

## 2. The hardware (REF: NVIDIA datasheets)

Headline Tensor Core TFLOPS on NVIDIA pages often include 2:4 sparsity. Dense inference uses the
dense figure, which is half. Both columns are recorded where the source gives them, so a surface
never quietly uses the larger one. Memory sizes are decimal GB as NVIDIA lists them.

| GPU | Memory | Bandwidth | FP16/BF16 TC (sparse / dense) | FP8 TC (sparse / dense) | NVLink | Label | Source |
|---|---|---|---|---|---|---|---|
| L4 | 24 GB | 300 GB/s | 242 / ~121 TFLOPS | 485 / ~242 TFLOPS | none listed (PCIe Gen4 x16, 64 GB/s) | REF | [nvidia.com/.../l4](https://www.nvidia.com/en-us/data-center/l4/) |
| L40S | 48 GB GDDR6 with ECC | 864 GB/s | 733 / 362.05 TFLOPS | 1,466 / 733 TFLOPS | no | REF | [nvidia.com/.../l40s](https://www.nvidia.com/en-us/data-center/l40s/) |
| RTX PRO 6000 Blackwell Server Edition | 96 GB GDDR7 with ECC | 1,597 GB/s | 1 PFLOPS (sparse or dense not stated by the page) | 2 PFLOPS (sparse or dense not stated by the page) | none listed | REF | [nvidia.com/.../rtx-pro-6000-blackwell-server-edition](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/) |
| H100 SXM5 | 80 GB HBM3 | 3.35 TB/s | 1,979 / ~990 TFLOPS | 3,958 / ~1,979 TFLOPS | 900 GB/s | REF | [nvidia.com/.../h100](https://www.nvidia.com/en-us/data-center/h100/) |
| H200 SXM | 141 GB HBM3e | 4.8 TB/s | 1,979 / ~990 TFLOPS | 3,958 / ~1,979 TFLOPS | 900 GB/s | REF | [nvidia.com/.../h200](https://www.nvidia.com/en-us/data-center/h200/) |
| B200 (DGX / HGX B200, per GPU) | 180 GB HBM3e | 8 TB/s | 4.5 / ~2.25 PFLOPS | 9 / ~4.5 PFLOPS | 1.8 TB/s per GPU (14.4 TB/s aggregate over 8 GPUs) | REF | [nvidia.com/.../dgx-b200](https://www.nvidia.com/en-us/data-center/dgx-b200/) · [nvidia.com/.../hgx](https://www.nvidia.com/en-us/data-center/hgx/) |

B300 is listed by NVIDIA only for the 8-GPU system, so it gets its own table:

| 8-GPU system | Total GPU memory | FP8 TC | FP4 TC (sparse / dense) | FP16/BF16 TC | GPU-to-GPU NVLink | Label | Source |
|---|---|---|---|---|---|---|---|
| HGX / DGX B300 | 2.1 TB | 72 PFLOPS as listed (the DGX page footnote marks it sparse; dense is half) | 144 / 108 PFLOPS | 36 PFLOPS as listed (sparse basis) | 1.8 TB/s | REF | [nvidia.com/.../dgx-b300](https://www.nvidia.com/en-us/data-center/dgx-b300/) · [nvidia.com/.../hgx](https://www.nvidia.com/en-us/data-center/hgx/) |

Notes:
- The L4 dense figures are the page's own footnote rule applied (the card says its numbers are
  shown with sparsity and are one-half lower without); the page does not print the dense values.
- H200 has the same compute silicon as H100; the gain is memory capacity (141 vs 80 GB) and
  bandwidth (4.8 vs 3.35 TB/s), which is what a memory-bound decode step feels.
- The B200 per-GPU figures are the 8-GPU system figures divided by 8: the DGX B200 page lists
  1,440 GB, 64 TB/s HBM3e bandwidth and 72 PFLOPS FP8 (sparse); the HGX B200 column lists 36 PFLOPS
  FP16/BF16 and 14.4 TB/s total NVLink with 1.8 TB/s GPU-to-GPU, and its footnote says the Tensor
  Core figures are sparse and dense is half. So FP16/BF16 is 36 / 8 = 4.5 PFLOPS sparse and about
  2.25 dense per GPU, and 36 PFLOPS sparse is 18 PFLOPS dense on 8 GPUs. HGX and DGX B200 are
  listed separately by NVIDIA; the pages are read together here and the basis is stated per figure.
- B200 (DGX B200) additionally lists FP4 at 18 / ~9 PFLOPS per GPU (sparse / dense). Some
  stand-alone B200 SKUs are listed at up to 192 GB; we pin the DGX B200 figure (180 GB) and flag the
  variance. The HGX page lists 1.4 TB for the 8-GPU B200 system, which agrees with 8 × 180 GB.
- The NVIDIA B300 pages do not list per-GPU memory or bandwidth. Only the 2.1 TB system total is
  pinned; per-GPU values are under "Facts not yet pinned".
- The RTX PRO 6000 page gives no sparse/dense footnote, so its numbers are not converted.

### 2.1 Modal rates (REF; re-check on run day)

Retrieved 2026-12-04 from [modal.com/pricing](https://modal.com/pricing). Modal lists per-second
rates; the hourly figure is the per-second rate times 3,600, rounded. Modal's rates can change at
any time: **re-read the pricing page before every paid run**, because `make preflight` checks the
live price.

| Resource | Rate as listed | Per hour | Label | Source |
|---|---|---|---|---|
| H200 | $0.001386 per GPU-second | $4.99 | REF | [modal.com/pricing](https://modal.com/pricing) |
| B200 | $0.002081 per GPU-second | $7.49 | REF | [modal.com/pricing](https://modal.com/pricing) |
| B300 | $0.002497 per GPU-second | $8.99 | REF | [modal.com/pricing](https://modal.com/pricing) |
| L40S | $0.000553 per GPU-second | $1.99 | REF | [modal.com/pricing](https://modal.com/pricing) |
| L4 | $0.000206 per GPU-second | $0.74 | REF | [modal.com/pricing](https://modal.com/pricing) |
| CPU | $0.0000131 per physical core-second (a core is 2 vCPU); minimum 0.125 core per container | $0.047 per core-hour | REF | [modal.com/pricing](https://modal.com/pricing) |
| RAM | $0.00000222 per GiB-second; minimum 128 MiB per container | $0.008 per GiB-hour | REF | [modal.com/pricing](https://modal.com/pricing) |

| Term | Value | Label | Source |
|---|---|---|---|
| CPU and RAM billing | Charged on whichever is higher, the amount requested or the amount used: max(request, usage) | REF | [modal.com/pricing](https://modal.com/pricing) |
| Starter plan | $0 base fee plus compute; $30 per month of free credit (it refreshes); 10 concurrent GPUs; 250 containers; 1-day log retention | REF | [modal.com/pricing](https://modal.com/pricing) |
| Volume storage | $0.09 per GiB-month; 1 TiB per month included free (the page lists this under resource costs, not as a Starter-only term) | REF | [modal.com/pricing](https://modal.com/pricing) |
| 1 × H200 node rate | $4.99 per hour | CALC | 0.001386 × 3,600 = 4.9896, rounded |
| 8 × H200 node rate (the GLM-5.3 anchor tier) | about $39.92 per hour | CALC | 8 × 4.99 |
| 8 × B200 node rate | about $59.92 per hour | CALC | 8 × 7.49 |

**Preemption.** Modal's pricing page says that Functions are subject to preemption by default and
that "while interruptions are rare, they can happen"; non-preemptible execution is billed at 3× the
list price (the page applies the multiplier to CPU and memory, and its plan table lists
non-preemptible execution at 3× base prices); the GPU rates above are the page's standard rates
for Functions (REF, [modal.com/pricing](https://modal.com/pricing), fetched 2026-12-04). A preemption in the
middle of a paid run wastes the credit already spent and breaks a replicate (the replicate must be
discarded and rerun, see the replication unit in `docs/research-plan.md`). The max-bill arithmetic
in `make preflight` must therefore allow for at least one lost run per tier, and a preempted run
keeps its manifest and raw records as a reported failure.

The study's budget is at most $30 per Modal account per month, about $100 in total. The ledger
(`docs/budget/ledger.csv`) records every real spend; these rates only price the plan.

---

## 3. Weight-memory and KV sizing (CALC: arithmetic from pinned facts)

All experts are resident, so memory follows the 753B total, not the 40B active. File sizes are
the sums of the `.safetensors` files in each repository (decimal bytes); GiB = bytes / 2^30.

| Quantity | Value | Label | Arithmetic and source |
|---|---|---|---|
| GLM-5.3 FP8 checkpoint, as shipped | 755,632,050,320 B = 703.74 GiB (~704 GiB) | REF | Sum of the safetensors files in [the file listing](https://huggingface.co/zai-org/GLM-5.3/tree/main) |
| Shard headers and block scales, read from the 141 shard files | 59,044 F32 `*weight_scale_inv` tensors totalling 183,412,416 B; 14,909,904 B of shard headers (an 8-byte length plus the JSON header, 141 files) | REF | Read with HTTP Range requests on all 141 headers on 2026-12-04 (one example, [model-00041](https://huggingface.co/zai-org/GLM-5.3/blob/main/model-00041-of-00141.safetensors): 426 such tensors, 1,308,672 B, header 107,368 B). The Hub API listing is [here](https://huggingface.co/api/models/zai-org/GLM-5.3?blobs=true) |
| The same, from the Hub's tensor census (elements) | 755,433,728,000 B = 703.55 GiB | CALC | 751,226,191,872 × 1 + 2,103,729,152 × 2 + 19,456 × 4. The Hub's F32 count (19,456) leaves out the block scales |
| Reconciling the census with the file sum | 198,322,320 B (0.026% of the file sum), fully accounted for | CALC | 755,632,050,320 − 755,433,728,000 = 198,322,320 = 183,412,416 (F32 block scales) + 14,909,904 (shard headers). Cross-check: one 4-byte scale per 128 × 128 block is 751,226,191,872 / 4,096 = 183,404,832 B, within 0.004% of the measured scale bytes. The headers alone are about 0.002% |
| GLM-5.3 NVFP4 checkpoint (`Inferact/GLM-5.3-NVFP4`) | 464,822,832,448 B = 432.90 GiB (~433 GiB); the `nvidia/` variant 432.27 GiB | REF | Sum of safetensors in [the file listing](https://huggingface.co/Inferact/GLM-5.3-NVFP4/tree/main) |
| Naive 4-bit arithmetic | 376.7 GB = 350.8 GiB | CALC | 753,329,940,480 × 0.5 byte. Lower than the shipped 432.90 GiB because some tensors stay BF16 and the block scales are extra; the gap is not decomposed here |
| GLM-5.3 BF16 | 1,506,659,880,960 B = 1.507 TB = 1,403.2 GiB (~1.5 TB); weights only | CALC | 753,329,940,480 × 2 bytes. The engine-level statement is the vLLM recipe's: BF16 weights are served from `zai-org/GLM-5.3-BF16` and "need multi-node deployment" ([recipes.vllm.ai/zai-org/GLM-5.3](https://recipes.vllm.ai/zai-org/GLM-5.3)), which counts KV cache and activations that this weights-only arithmetic does not |
| GLM-4.7-Flash BF16 | 62.44 GB = 58.15 GiB, which is approximately the 58.16 GiB file sum | CALC | 31,221,485,568 BF16 parameters × 2 bytes = 62,442,971,136 B = 58.15 GiB; the file sum 62,444,175,504 B = 58.16 GiB is larger by 1,204,368 B (file headers and a few F32 scalars) |
| GLM-5.3-Flash FP8 weights against one H200 | 328,337,455,672 B (328.3 GB) against 141 GB; does not fit on one H200 | CALC | 328.34 / 141 = 2.33, so at least 3 H200s for weights alone; GLM-5.3-Flash is therefore not the 1-GPU proxy (sizes from the file listing, [HF: zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)) |

Node fit, weights only (decimal GB; KV cache, activations and framework overhead are additional,
and the real KV budget is a MEASURE):

| Node | Aggregate VRAM | FP8 (755.6 GB) | BF16 (1,506.7 GB) | NVFP4 (464.8 GB) | Label |
|---|---|---|---|---|---|
| 8 × H100 | 640 GB (8 × 80) | does not fit (short by 115.6 GB) | does not fit | fits by memory, 175.2 GB left; not a supported path, since the recipe marks NVFP4 Blackwell-only | CALC |
| 8 × H200 | 1,128 GB (8 × 141) | fits, 372.4 GB left | does not fit (short by 378.7 GB) | fits by memory, 663.2 GB left; Blackwell-only for the recipe's NVFP4 path, so not run on H200 | CALC |
| 8 × B200 | 1,440 GB (8 × 180) | fits, 684.4 GB left | does not fit (short by 66.7 GB) | fits, 975.2 GB left | CALC |
| 8 × B300 | 2.1 TB (NVIDIA system figure) | fits | fits: 2.1 − 1.5067 = 0.59 TB left before overheads | fits | CALC |

So BF16 GLM-5.3 fits by weights only on an 8 × B300 system, not on H200 or B200 nodes, and the
vLLM recipe says BF16 needs multi-node deployment (see the BF16 row above). The NVFP4 column is
arithmetic on memory: the recipe marks NVFP4 as Blackwell-only
([recipes.vllm.ai/zai-org/GLM-5.3](https://recipes.vllm.ai/zai-org/GLM-5.3)), so "fits" on H100 or
H200 is not a supported configuration. The anchor tier is 8 × H200 with the native FP8 checkpoint.

Per-token KV cache for GLM-5.3 (bytes per token, per sequence; arithmetic on `config.json`):

| Quantity | Value | Label | Arithmetic |
|---|---|---|---|
| Latent KV values per token | 44,928 | CALC | (`kv_lora_rank` 512 + `qk_rope_head_dim` 64) = 576 per layer × 78 layers |
| Latent KV bytes per token, BF16 / FP8 cache | 89,856 B (87.75 KiB) / 44,928 B (43.9 KiB) | CALC | 44,928 × 2 bytes / 44,928 × 1 byte |
| Indexer key values per token | 2,688 | CALC | `index_head_dim` 128 × 21 layers that run their own indexer (the other 57 layers share one) |
| Indexer bytes per token, BF16 / FP8 | 5,376 B / 2,688 B | CALC | 2,688 × 2 bytes / 2,688 × 1 byte |
| Total KV bytes per token, BF16 / FP8 | 95,232 B (93.0 KiB) / 47,616 B (46.5 KiB) | CALC | 89,856 + 5,376 / 44,928 + 2,688 |
| KV bytes per token as logged by the serving engine | pending | MEASURE | Read from the vLLM startup log and `/metrics` in WP-24/WP-25; compare to the two totals above and report any gap. The indexer's real dtype, any quantisation scales, and the MTP layer's own cache are not assumed |

Note: the ROADMAP gives this figure as "576 × 78 layers plus the indexer" without a number for the
indexer. The indexer term above uses only the 21 layers that run their own indexer, per
`indexer_types` in `config.json`; if the engine allocates an indexer cache on all 78 layers, the
MEASURE row will show it.

---

## 4. The serving stack (REF: tools and versions)

Versions below were read on 2026-12-04. The version actually used is recorded in each run's
manifest; the digest of the engine image is pinned in WP-08 (proxy images) and WP-24 (the
GLM-5.3 recipe build), and never floats.

| Component | Role in this study | Version | Label | Source |
|---|---|---|---|---|
| vLLM | Inference engine: PagedAttention, continuous batching, speculative decoding, OpenAI-compatible `vllm serve` | **v0.34.0 or later (first release containing PR #62424).** The recipe requires a build containing native GLM5Next support, vllm-project/vllm#62424 (native GLM-5.3 chat rendering for the Rust frontend), and says its minimum version alone does not include it. The PR merged 2026-10-30 (merge commit d14f72c); v0.34.0 (PyPI upload 2026-11-16, the latest) contains it, v0.33.0 (2026-11-02) and earlier do not (`gh api repos/vllm-project/vllm/compare/<merge-sha>...<tag>`: for v0.34.0 the tag is ahead by 745 commits and behind by 0, so it contains the merge commit; for v0.33.0 the merge commit has 326 commits the tag lacks, so v0.33.0 does not contain it). Image digest pinned later (below) | REF | [github.com/vllm-project/vllm/pull/62424](https://github.com/vllm-project/vllm/pull/62424) · [recipes.vllm.ai/zai-org/GLM-5.3](https://recipes.vllm.ai/zai-org/GLM-5.3) · [pypi.org/project/vllm](https://pypi.org/project/vllm/) |
| vLLM, earlier version history | The recipe's stated minimum is "vLLM >= 0.29.0" (PyPI upload 2026-09-09). That is the recipe's generic floor, not enough for `glm5_next`; kept here as history only | 0.29.0 (history only) | REF | [recipes.vllm.ai/zai-org/GLM-5.3](https://recipes.vllm.ai/zai-org/GLM-5.3) · [pypi.org/project/vllm](https://pypi.org/project/vllm/) |
| vLLM image digest | One `vllm/vllm-openai@sha256:…` digest across L4, H200 and B200 | pending (pinned in WP-08 and WP-24) | MEASURE | Recorded in each run manifest next to the Modal image id |
| Tokenizer mode | `--tokenizer-mode glm5_next` (older builds that do not know it fall back to `auto`) | as recipe | REF | [recipes.vllm.ai/zai-org/GLM-5.3](https://recipes.vllm.ai/zai-org/GLM-5.3) |
| Rust frontend | `VLLM_USE_RUST_FRONTEND=1` selects native GLM5Next chat rendering; `0` uses the Hugging Face renderer | as recipe | REF | [recipes.vllm.ai/zai-org/GLM-5.3](https://recipes.vllm.ai/zai-org/GLM-5.3) |
| GLM-5.3 serve flags | `--tensor-parallel-size 8 --tool-call-parser glm47 --reasoning-parser glm47 --enable-auto-tool-choice --kv-cache-dtype fp8_e4m3` (the recipe's 8 × B300 block; its H200 example uses `--kv-cache-dtype fp8`) | as recipe | REF | [recipes.vllm.ai/zai-org/GLM-5.3](https://recipes.vllm.ai/zai-org/GLM-5.3) |
| GLM-5.3 MTP flags | `--speculative-config.method mtp --speculative-config.num_speculative_tokens 5` in the recipe's FP8 examples; optional, not part of the base block | as recipe | REF | [recipes.vllm.ai/zai-org/GLM-5.3](https://recipes.vllm.ai/zai-org/GLM-5.3) |
| Recipe-reported MTP acceptance length | Mean acceptance length 2.77 on 8 × AMD MI325X (a ~500-token greedy generation, `vllm/vllm-openai-rocm:v0.29.0`, 5 tokens drafted per step) and 3.19 on 8 × AMD MI350X (a 512-token greedy generation, same image and settings). The recipe's own single-run, AMD-hardware numbers: not an NVIDIA H200 result, not a distribution over a workload, and not a value for this study | as recipe | REF | [recipes.vllm.ai/zai-org/GLM-5.3](https://recipes.vllm.ai/zai-org/GLM-5.3) |
| GLM-4.7-Flash serve flags | `--tool-call-parser glm47 --reasoning-parser glm45`, MTP with `num_speculative_tokens 1` | as model card | REF | [HF: zai-org/GLM-4.7-Flash](https://huggingface.co/zai-org/GLM-4.7-Flash) |
| NVFP4 on vLLM | The recipe's NVFP4 command for `Inferact/GLM-5.3-NVFP4` is `vllm serve` with `--tokenizer-mode glm5_next --tensor-parallel-size 8 --enable-expert-parallel --reasoning-parser glm47 --tool-call-parser glm47 --enable-auto-tool-choice --kv-cache-dtype fp8_e4m3`, and the recipe marks the NVFP4 variant Blackwell-only (B200/B300). Only the MoE expert linears are NVFP4; shared experts, attention, embeddings and the early dense layers stay BF16. Qwen3.6 NVFP4 uses `--quantization modelopt` | as recipe and model card | REF | [recipes.vllm.ai/zai-org/GLM-5.3](https://recipes.vllm.ai/zai-org/GLM-5.3) · [HF: nvidia/Qwen3.6-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4) |
| NVFP4 on SGLang | The model card of `nvidia/GLM-5.3-NVFP4` lists SGLang as its only supported runtime engine, so that checkpoint is SGLang-only. This sources the ROADMAP's statement that NVIDIA's GLM-5.3 NVFP4 checkpoint is SGLang-only | as model card | REF | [HF: nvidia/GLM-5.3-NVFP4](https://huggingface.co/nvidia/GLM-5.3-NVFP4) |
| — tensor parallel | `--tensor-parallel-size N` splits layers across GPUs in a node | n/a | REF | [docs.vllm.ai/.../parallelism_scaling](https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html) |
| — pipeline parallel | `--pipeline-parallel-size M` splits layers across nodes | n/a | REF | [docs.vllm.ai/.../parallelism_scaling](https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html) |
| GuideLLM | Independent load generation and SLO evaluation for the reproduction of a near-knee point: full TTFT, ITL and end-to-end distributions; profiles synchronous, concurrent, throughput, constant, poisson, sweep | PyPI latest 0.8.1 (2026-10-08); the version used is pinned in the lock file in WP-14 and recorded in the manifest | REF | [github.com/vllm-project/guidellm](https://github.com/vllm-project/guidellm) · [pypi.org/project/guidellm](https://pypi.org/project/guidellm/) |
| KServe | Kubernetes model-serving: `LLMInferenceService` (v0.16+) with an OpenAI-compatible API; validated reference design, not the paid-run path | latest stable v0.21.0 (2026-09-25); a v0.22.0-rc0 pre-release exists (2026-11-28) | REF | [github.com/kserve/kserve/releases](https://github.com/kserve/kserve/releases) |
| KEDA | Event-driven autoscaling: monitors an event source and feeds Kubernetes and the HPA; can scale a deployment to zero and activate it when events arrive. Its Prometheus scaler scales on the result of a Prometheus query, which is the route to queue-depth and KV-pressure metrics. Reference design | v2.21.1 (2026-11-15) | REF | [keda.sh/.../scaling-deployments](https://keda.sh/docs/latest/concepts/scaling-deployments/) · [keda.sh/.../prometheus](https://keda.sh/docs/latest/scalers/prometheus/) · [github.com/kedacore/keda/releases](https://github.com/kedacore/keda/releases) |
| Kubernetes HPA | Native 1→N autoscaler on CPU, memory or custom metrics | part of Kubernetes; the version follows the cluster | REF | [kubernetes.io/.../horizontal-pod-autoscale](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/) |
| Ray Serve | Ray Serve LLM: multi-node, multi-model serving with an OpenAI-compatible API, prefill-decode disaggregation and prefix-aware routing, with vLLM and SGLang backends. Reference design | Ray 2.60.1 (PyPI upload 2026-11-23) | REF | [docs.ray.io/.../serve/llm](https://docs.ray.io/en/latest/serve/llm/index.html) · [pypi.org/project/ray](https://pypi.org/project/ray/) |
| llm-d | Distributed-inference layer (disaggregated prefill/decode, prefix-cache-aware routing) used with KServe and vLLM | v1.0.0 (2026-10-20) | REF | [github.com/llm-d/llm-d/releases](https://github.com/llm-d/llm-d/releases) · [llm-d.ai/blog/production-grade-llm-inference-at-scale-kserve-llm-d-vllm](https://llm-d.ai/blog/production-grade-llm-inference-at-scale-kserve-llm-d-vllm) (a vendor blog, secondary to the release page) |
| Prometheus + Grafana | Metrics store and dashboards; vLLM exposes `/metrics` (`vllm:num_requests_waiting`, KV-cache usage) | n/a | REF | [docs.vllm.ai](https://docs.vllm.ai/en/latest/) |

The gateway (FastAPI, with Envoy as a reference front) is project code, not a cited component. Paid
runs use a bounded Modal function with vLLM as a subprocess; they do not use an autoscaled server.

---

## 5. Metrics and SLO definitions

The vocabulary every surface uses. TTFT, ITL, latency percentiles, goodput, success rate, the
full-SLO ceiling and the best-cost point are **MEASURE** quantities: defined here, produced by the
harness, never given a value in this file. WP-04 implements these definitions; this file defines
them, and the harness must agree with it.

- **TTFT, three variants.** GLM-5.3 always thinks, so "first token" is ambiguous.
  - *TTFT (first-token)*: request send to the first generated token of any kind, reasoning or
    visible (the first streamed delta that carries a token).
  - *TTFT-reasoning*: request send to the first reasoning token (the `reasoning_content` delta).
  - *TTFT-visible*: request send to the first visible answer token (the `content` delta). With
    thinking always on, this includes the whole reasoning phase, so it is not the number a user
    feels as "did it start".
- **Which TTFT the SLO binds to.** The SLO term `ttft_p95_ms` (section 5.1, `loadtest/slo.yaml`)
  binds to **TTFT (first-token)**. TTFT-reasoning and TTFT-visible are reported separately beside
  it and are never silently substituted for it. A preregistration may bind a term to another
  variant only by declaring it. A 2 s target bound to TTFT-visible could fail even at low load, because
  the reasoning phase alone can exceed it.
- **Inter-chunk latency versus inter-token latency (ITL).** Inter-chunk latency is the gap between
  successive streamed chunks as the client receives them. Inter-token latency is the gap between
  successive output tokens. With speculative decoding (MTP) one chunk can carry several tokens, so
  inter-chunk latency overstates ITL. The harness records chunk times and per-chunk token counts and
  reports both; the estimator for ITL is fixed in WP-04.
- **End-to-end latency.** Send to last token. Reported as p50 / p95 / p99.
- **Throughput.** Output tokens per second (and requests per second) the system completes.
- **Goodput.** Requests that complete *within the SLO*, as a fraction of requests offered. This is
  the metric the study argues for over raw throughput: a server can raise tokens per second while
  goodput falls, because the extra requests miss their deadline.
- **A good request.** A request whose outcome is `ok` (the WP-04 outcome taxonomy) and that stayed
  within both latency bounds. A request that produced no visible answer is not good, except for a
  fixed-length workload (`ignore_eos`, flagged `expect_length_stop`), where `finish_reason=length`
  at the requested token count is the intended outcome and visible content is not required.
- **Success rate.** The fraction of offered requests that return a valid, complete response. The
  429 rule: A 429 response (shed or rate-limited) counts in the offered denominator as a failed
  request; success among admitted requests is reported alongside it. A dropped, errored, truncated
  or timed-out request is a failure too. Shed, rate-limited, errored, timed-out and truncated
  outcomes are counted separately so none hides in another.
- **Percentile population (default).** Latency percentiles are computed over requests *sent inside
  the measurement window* (warm-up and drain excluded; a request belongs to the window by its send
  time, and one that finishes during the drain still counts) that were *admitted*, and within those
  over **completed (`ok`) requests plus timeouts censored at the timeout value**. Errored (5xx),
  upstream-truncated and empty-visible-answer requests are **excluded from the latency
  percentiles**, because their fast failure times would pull the p99 down. They are still counted
  as failures in the success rate and in goodput, and each is reported separately with its count.
  Shed and rate-limited (429) requests are likewise excluded from the latency percentiles but
  counted in the outcome table and in the offered denominator. Timeouts are **censored at the
  timeout value**: the timeout value is imputed as their latency, so a percentile that falls in the
  censored tail is reported as a lower bound, not as a measured latency. The timeout used for
  censoring is a **whole-request deadline** that WP-04 enforces (send to last byte, however many
  chunks arrive in between), and it must exceed every latency bound it censors against (20 s here).
  The starter client's 120 s value is passed to `httpx` as a per-operation timeout (connect, read,
  write and pool), so a stream that keeps trickling tokens never times out under it: it is not a
  whole-request deadline. A preregistration records the whole-request timeout it runs with, and may
  override the population only by declaring the override in its "Percentile population" section.
- **Full-SLO ceiling (contiguous).** The highest offered level at which every SLO term passes, where
  every lower level in the sweep also passes. A pass above a failing level does not count. Pass or
  fail is decided on unrounded values.
- **Best-cost point.** The lowest cost per million SLO-compliant output tokens among the measured
  levels at which every SLO term passes. It is not required to be contiguous with the ceiling, so it
  can sit above the first failing level, and it is reported separately from the contiguous full-SLO
  ceiling; reports name both and say when they differ. It is undefined (no finite value) when no
  level passes or when the good-token rate is zero. This is the definition WP-04 implements (step
  10 of its brief, `best_cost_point`).
- **Cost per million SLO-compliant output tokens.** Rate-times-hours cost of the run (CALC, from
  section 2.1) divided by the SLO-compliant output tokens it produced (MEASURE), in millions.
  *Primary metric:* the output tokens counted are **all generated output tokens, visible plus
  reasoning, as reported by the engine's usage, of good requests**. *Secondary metric:* the same
  cost divided by the **visible** tokens of good requests only. Both are reported, each labelled
  with its token basis. This is a predeclared default; the choice is decided 2026-12-04 (#61). Zero counted tokens gives no
  finite cost, never a division by zero.
- **Implementation notes (WP-04).** The harness implements the definitions above. Where it adds a
  rule they do not state, the rule is listed here, and any later change to it changes this list.
  - *Unlabelled 429s.* A 429 whose body is unparseable or carries an unknown error type is
    classified `shed`, not `rate_limited`, so that it cannot hide from the service-availability
    alert, which excludes only per-tenant `rate_limited` responses.
  - *Admitted.* Admitted requests are the offered requests minus those shed or rate-limited;
    success among admitted is undefined (no value) when none was admitted.
  - *Censoring.* Timeouts are censored at the whole-request deadline for end-to-end latency, and
    for TTFT only when the timed-out request had not yet produced a first token (one that had
    keeps its measured TTFT). A timeout record with no deadline value is an error, never a silent
    drop. The summary flags every reported percentile that falls in the censored tail as a lower
    bound (`e2e_is_censored_lower_bound` for any of end-to-end p50, p95 and p99, with
    `p99_is_censored_lower_bound` for p99 alone; `ttft_is_censored_lower_bound` for any TTFT
    percentile).
    Only a whole-request deadline or a read stall is a `timeout`; a failed connect or write, or
    the load generator's own pool wait, is an `error` with its cause recorded.
  - *Window.* A request belongs to the measurement window by its send time (start inclusive, end
    exclusive); a request with no send time is always inside it.
  - *Truncation.* A stream that ends without `[DONE]` is `upstream_truncated` even when a finish
    reason was seen. For a fixed-length workload (`expect_length_stop`), finish `length` at the
    requested token count is `ok` and visible content is not required. A `stop`, `tool_calls` or
    `function_call` finish under that flag that produced fewer tokens than requested is
    `length_truncated` (it stopped short of the fixed length; the label is reused), and one with no
    tokens at all is `empty_visible_answer`. One at or above the requested count is `ok` only when
    it has a visible answer (a tool call counts as visible); all-reasoning output is
    `empty_visible_answer`. If the requested length is unknown, the empty-visible-answer rule
    applies as it does without the flag. The no-visible-answer exception never extends to a
    non-`length` finish. A `length` finish with no tokens and an unknown requested length is `ok`,
    but it has no first token and so no TTFT, which means it can never be a good request.
  - *Inter-token latency.* The per-token estimator exists only when every token-carrying chunk
    carries a cumulative usage count (`continuous_usage_stats`): each gap between token-carrying
    chunks is divided by that chunk's token count. Otherwise the harness reports inter-chunk latency
    only and flags the client token count as an estimate.
  - *Per-request record.* The raw JSONL keeps, besides the outcome and latencies, the finish reason,
    the error type, whether `[DONE]` arrived, whether per-chunk usage was present and the reasoning
    token count from usage, so a stop reason or a truncation can be read back per request.
  - *Estimated tokens.* The primary cost token count is the engine's usage count when present and
    the client's one-per-chunk estimate otherwise (which undercounts under MTP). Each level reports
    how many good requests used an estimate (`good_requests_without_usage`,
    `good_requests_token_estimated`) and carries a `token_basis_note` when any did. The visible basis
    is usage minus usage reasoning tokens when both exist.
  - *Which SLO.* Pass or fail in the analysis scripts uses the SLO recorded in the report
    (`meta.slo`), not a file read later; naming a different SLO file than the report's is refused.
    The cost per million SLO-compliant tokens is a CALC (an input price applied to a measured
    good-token rate).
  - *Reported with the primary figures, never in their place.* TTFT-reasoning, TTFT-visible and
    inter-chunk percentiles come from `ok` requests only.
  - *Gateway.* The gateway counts a committed stream that was cut, or that closed without `[DONE]`,
    as `truncated`, and so is a stream that carries an in-stream error frame or a finish reason other
    than stop, length, tool_calls or function_call (for example `abort`), even when `[DONE]`
    follows. The gateway cannot know whether a client expects a length stop, so a `length` finish
    is `ok` there; the harness verdict, which knows the workload, is the study's. Exhaustion of its own connection pool is answered 503 `gateway_saturated` with
    outcome `pool_timeout`: local saturation, not an upstream failure, so it neither retries nor
    fails over. The success-rate alert divides by every outcome except `unauthorized` and
    `rate_limited`, so truncated, shed, error and `pool_timeout` all count against it.

### 5.1 The SLO is a target, not a measurement

These are the *design targets* the service is held to for a 512-in / 256-out chat request. They are
chosen up front and live in `loadtest/slo.yaml`; the harness then reports attainment against them.
They are not claims about achieved performance.

- p95 TTFT: at most 2,000 ms
- p99 end-to-end latency: at most 20 s
- Success rate under load: at least 99%
- Goodput at the stated operating point: at least 95% of offered

### 5.2 The behaviour under load the study must demonstrate

- **The 3× burst and recovery.** Offer Poisson arrivals at three times the baseline arrival rate
  for a burst window, then return to the baseline and watch the system recover. This is a burst in
  the *arrival rate*, not a jump in concurrency. The behaviour required: queue and shed with clean
  429 responses while admitted requests keep their SLO. The failure the study exists to prevent is
  cascade failure, where latency for all in-flight requests blows past the SLO and success collapses.
- **Burst success criteria, predeclared.** Each preregistration states these four before the run, and
  they are judged separately:
  1. admitted-request p99 latency stays within the SLO;
  2. the 429 fraction stays at or under the preregistered bound;
  3. time to recover to baseline SLO attainment after the burst ends stays within the preregistered bound;
  4. no 5xx responses (a shed 429 is expected; a 5xx is a server fault).
- **The honest headline.** The deliverable reports goodput against raw throughput on the same axes
  and names the offered level where SLO attainment collapses. Both come from run manifests.

---

## 6. What the surfaces may state, by label

| Label | May a value be printed? | Rule |
|---|---|---|
| REF | Yes | Cite the source URL next to it, for example the [GLM-5.3 model card](https://huggingface.co/zai-org/GLM-5.3), the NVIDIA datasheets and the Modal rates. Use the dense figure when the context is inference. |
| MEASURE | Only with a run ID | Print `run-<id>` and render the value from the run manifest. With no run yet, print `pending` and the reproduce command. A MEASURE quantity is never shown as if it had a known value. |
| CALC | Yes | Shown as arithmetic and labelled; weight sizing, KV bytes per token and rate-times-hours cost. |
| MODEL | Yes, with its error | Simulator output is printed with the simulator version, the run IDs it was calibrated on and its validation error, or marked `pending` until validation exists. It is never put in the same cell as a measurement. |
| PROXY | Only with a run ID, as a proxy | Print `run-<id>` (or `pending` and the reproduce command) and name the proxy model (GLM-4.7-Flash or Qwen3.6). A PROXY number is never printed without a run ID. Never presented as GLM-5.3; may transfer to GLM-5.3 only at short contexts (2k tokens or fewer), and only through the anchor session (WP-25) or a MODEL row with its validation error. |

Further rules:
- SLO targets (section 5.1) may be printed as targets, never phrased as an achieved result.
- A cost comparison against a hosted API may combine the hosted price (REF) with the self-hosted
  cost per million SLO-compliant output tokens only when the latter has a run ID, and only like
  with like: the hosted price per million output tokens at the stated mix (section 1.2, $7.20 at
  the reference mix), never the blended price per million total tokens. Because hosted providers
  bill reasoning tokens as output tokens, the hosted price is compared only with a self-hosted cost
  on the all-generated-tokens basis, never with a visible-tokens-only cost.
- A cost per million SLO-compliant output tokens names its token basis (all generated tokens, or
  visible tokens only; section 5).
- The licence line printed on any surface is the one in section 1: an MIT-like licence with a
  security-review clause for very large model-as-a-service operators; it does not restrict
  publishing benchmarks.

---

## 7. Facts not yet pinned

These have no source that this file can cite yet. They carry no number here and stay off every
surface until a source or a run ID exists.

- Per-GPU memory and memory bandwidth of the B300 (NVIDIA lists only the 8-GPU system total).
- GLM-5.3's maximum output length as a model limit (the card gives only evaluation settings), and
  its MTP acceptance length on NVIDIA hardware or on this study's workload. The GLM-5.2 REF
  "up to +20%" does not carry over, and the recipe's two AMD single-run figures in section 4 are
  pinned only as that recipe's reports.
- The vLLM engine-image digest and the GuideLLM version used (pinned in WP-08, WP-14 and WP-24).
- Whether `glm45` and `glm47` reasoning parsers behave the same on GLM-4.7-Flash output, which
  decides how far its parser behaviour stands in for GLM-5.3 (checked in WP-17).
- The quality loss of any NVFP4 checkpoint against its parent (measured in WP-21 and WP-23c).
- The engine-reported KV bytes per token, the indexer cache dtype and the MTP layer's cache
  (section 3, MEASURE `pending`).
- The Qwen3.6 linear-attention hybrid's per-token KV and prefix-cache behaviour.
- Sparse or dense basis of the RTX PRO 6000 Tensor Core figures.

---

## 8. Source list

Model and licence:
- Hugging Face model card, zai-org/GLM-5.3: https://huggingface.co/zai-org/GLM-5.3
- GLM-5.3 config.json: https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json
- GLM-5.3 LICENSE: https://huggingface.co/zai-org/GLM-5.3/blob/main/LICENSE
- GLM-5.3 file listing: https://huggingface.co/zai-org/GLM-5.3/tree/main
- GLM-5.3 tokenizer.json: https://huggingface.co/zai-org/GLM-5.3/blob/main/tokenizer.json
- Artificial Analysis, GLM-5.3: https://artificialanalysis.ai/models/glm-5-3
- OpenRouter, GLM-5.3 pricing: https://openrouter.ai/z-ai/glm-5.3
- OpenRouter, GLM-5.3 endpoints (price, cache-read, quantisation): https://openrouter.ai/api/v1/models/z-ai/glm-5.3/endpoints
- Hugging Face Hub API, GLM-5.3 (parameter summary, file sizes): https://huggingface.co/api/models/zai-org/GLM-5.3?blobs=true
- GLM-5.3 shard model-00041 (example header read): https://huggingface.co/zai-org/GLM-5.3/blob/main/model-00041-of-00141.safetensors
- Hugging Face model card, zai-org/GLM-5.2: https://huggingface.co/zai-org/GLM-5.2
- Artificial Analysis, GLM-5.2: https://artificialanalysis.ai/models/glm-5-2
- morphllm, GLM-5.2 overview: https://www.morphllm.com/glm-5-2
- Hugging Face, zai-org/GLM-4.7-Flash: https://huggingface.co/zai-org/GLM-4.7-Flash
- GLM-4.7-Flash tokenizer.json: https://huggingface.co/zai-org/GLM-4.7-Flash/blob/main/tokenizer.json
- GLM-4.7-Flash config.json: https://huggingface.co/zai-org/GLM-4.7-Flash/blob/main/config.json
- Hugging Face, zai-org/GLM-5.3-Flash: https://huggingface.co/zai-org/GLM-5.3-Flash
- Hub API, GLM-5.3-Flash: https://huggingface.co/api/models/zai-org/GLM-5.3-Flash?blobs=true
- Hugging Face, Qwen/Qwen3.6-35B-A3B-FP8: https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8
- Hugging Face, nvidia/Qwen3.6-35B-A3B-NVFP4: https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4
- Hugging Face, Inferact/GLM-5.3-NVFP4: https://huggingface.co/Inferact/GLM-5.3-NVFP4
- Inferact/GLM-5.3-NVFP4 file listing: https://huggingface.co/Inferact/GLM-5.3-NVFP4/tree/main
- Hugging Face, nvidia/GLM-5.3-NVFP4: https://huggingface.co/nvidia/GLM-5.3-NVFP4

Hardware and Modal:
- NVIDIA L4: https://www.nvidia.com/en-us/data-center/l4/
- NVIDIA L40S: https://www.nvidia.com/en-us/data-center/l40s/
- NVIDIA RTX PRO 6000 Blackwell Server Edition: https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/
- NVIDIA H100: https://www.nvidia.com/en-us/data-center/h100/
- NVIDIA H200: https://www.nvidia.com/en-us/data-center/h200/
- NVIDIA DGX B200: https://www.nvidia.com/en-us/data-center/dgx-b200/
- NVIDIA DGX B300: https://www.nvidia.com/en-us/data-center/dgx-b300/
- NVIDIA HGX: https://www.nvidia.com/en-us/data-center/hgx/
- Modal pricing: https://modal.com/pricing

Serving stack:
- vLLM recipe for GLM-5.3: https://recipes.vllm.ai/zai-org/GLM-5.3
- vLLM PR #62424 (native GLM-5.3 chat rendering, Rust frontend): https://github.com/vllm-project/vllm/pull/62424
- vLLM parallelism docs: https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html
- vLLM docs: https://docs.vllm.ai/en/latest/
- vLLM on PyPI: https://pypi.org/project/vllm/
- GuideLLM: https://github.com/vllm-project/guidellm
- GuideLLM on PyPI: https://pypi.org/project/guidellm/
- KServe releases: https://github.com/kserve/kserve/releases
- KEDA scaling concepts: https://keda.sh/docs/latest/concepts/scaling-deployments/
- KEDA Prometheus scaler: https://keda.sh/docs/latest/scalers/prometheus/
- KEDA releases: https://github.com/kedacore/keda/releases
- Kubernetes HPA: https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/
- Ray Serve LLM: https://docs.ray.io/en/latest/serve/llm/index.html
- Ray on PyPI: https://pypi.org/project/ray/
- llm-d releases: https://github.com/llm-d/llm-d/releases
- llm-d + KServe + vLLM: https://llm-d.ai/blog/production-grade-llm-inference-at-scale-kserve-llm-d-vllm

*Every downstream surface is bound to this file. If a surface needs a number that is not here, add
it here with a source first, or mark it MEASURE with a run ID or `pending` and ship the command.*
