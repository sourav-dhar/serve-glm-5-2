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
| MODEL | Simulator output. It is always shown with its validation error against held-out measured points, or marked `pending` until that validation exists. |
| PROXY | Measured on a stand-in model (GLM-4.7-Flash or Qwen3.6), not on GLM-5.3. PROXY results are never presented as GLM-5.3 results. |

In words:

- **REF** rows are model-card facts, datasheet numbers, prices and tool versions.
- **MEASURE** means carries a run ID. A serving metric such as p95 TTFT, p99 latency, success
  rate, goodput or the concurrency ceiling has a value only when a manifest produced it. Until
  then the row says `pending`. A published result number is rendered from a run manifest, never
  typed by hand.
- **CALC** is used for weight-memory sizing, per-token KV bytes and rate-times-hours costs. Where a
  quantity needs a detail we have not pinned, it becomes a MEASURE row rather than a guess.
- **MODEL** output is never mixed with measurements in one cell.
- **PROXY** results transfer to GLM-5.3 only at short contexts (2k tokens or fewer). Long-context
  findings stay proxy-only. A PROXY row names the proxy model it was measured on.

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
| Total parameters | 753B (753,329,940,480 in the safetensors header) | REF | [HF: zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) |
| Active parameters per token | ~40B (Mixture-of-Experts) | REF | [artificialanalysis.ai/models/glm-5-3](https://artificialanalysis.ai/models/glm-5-3) |
| Experts | 256 routed, 8 active per token, plus 1 shared | REF | [config.json](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json) |
| Context window | 1,048,576 positions (`max_position_embeddings`); "1M tokens" | REF | [config.json](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json) · [artificialanalysis.ai/models/glm-5-3](https://artificialanalysis.ai/models/glm-5-3) |
| Weight precision | Natively FP8 (`e4m3`, 128 × 128 block scales, dynamic activations); embeddings and `lm_head` stay unconverted. Tensor census in the file header: 751,226,191,872 F8_E4M3, 2,103,729,152 BF16, 19,456 F32 | REF | [HF: zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) · [config.json](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json) |
| Layers | 78 | REF | [config.json](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json) |
| Attention | Multi-head latent attention (`kv_lora_rank` 512, `qk_rope_head_dim` 64) with a sparse-attention indexer (`index_head_dim` 128, `index_n_heads` 32, `index_topk` 2048). 21 of the 78 layers run their own indexer (`full`: layers 0, 1, 2, then every fourth layer from 6 to 74); the other 57 share one (`index_topk_freq` 4) | REF | [config.json](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json) |
| Multi-token prediction (MTP) | One MTP layer (`num_nextn_predict_layers` 1); the vLLM recipe enables it with `--speculative-config.method mtp` | REF | [config.json](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json) · [recipes.vllm.ai/zai-org/GLM-5.3](https://recipes.vllm.ai/zai-org/GLM-5.3) |
| Thinking | Always on. Only `reasoning_effort` is controllable: `low`, `high` or `max`; it defaults to `max` if omitted or set to any other value | REF | [HF: zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) |
| Chat-template flag | `clear_thinking` defaults to `false`; the card recommends `true` for chat | REF | [HF: zai-org/GLM-5.3](https://huggingface.co/zai-org/GLM-5.3) |
| Licence | MIT-like licence (file name `glm-5.3`, Z.ai copyright) with a security-review clause for very large model-as-a-service operators; it does not restrict publishing benchmarks. The grant names "publish" among the permitted acts. The clause applies only to a licensee, or an affiliate, that operates a model-as-a-service business and has more than 10 billion US dollars of aggregate revenue over any 12 consecutive months | REF | [GLM-5.3 LICENSE](https://huggingface.co/zai-org/GLM-5.3/blob/main/LICENSE) |

Note on provenance: the Hugging Face card does not state the active-parameter count, the maximum
output length or the MTP acceptance length for GLM-5.3. The first comes from Artificial Analysis;
the other two are under "Facts not yet pinned" below.

### GLM-5.2 (superseded; rows kept for continuity, all REF)

Artificial Analysis marks GLM-5.2 deprecated and superseded by GLM-5.3 (REF, [source](https://artificialanalysis.ai/models/glm-5-2)). These rows were pinned
before the target moved and stay as labelled references; nothing in the study is served on them.

| Property | Value (GLM-5.2 REF) | Label | Source |
|---|---|---|---|
| Release date | 2026-06-13 | REF | [morphllm.com/glm-5-2](https://www.morphllm.com/glm-5-2) |
| Total parameters | 753B (one aggregator paraphrased 744B; the card figure is used) | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| Active parameters / token | ~40B (Mixture-of-Experts) | REF | [artificialanalysis.ai/models/glm-5-2](https://artificialanalysis.ai/models/glm-5-2) |
| Context window | 1,000,000 tokens | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| Max output tokens | up to 163,840 (reasoning); 128K typical | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| Licence | MIT, no regional limits (as pinned earlier; the GLM-5.3 licence in section 1 is the one that applies to this study) | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| Attention | Sparse attention with IndexShare (one indexer reused across every four sparse-attention layers) | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| Speculative decoding | Improved MTP layer, acceptance length up to +20% | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |

### Proxy models and quantised variants

Cheap stand-ins carry the studies; each result measured on one is labelled PROXY. Weight sizes are
the sums of the `.safetensors` files in each repository's file listing.

| Model | Precision | Weights on disk | Licence | Role | Label | Source |
|---|---|---|---|---|---|---|
| `zai-org/GLM-4.7-Flash` | BF16 | 62,444,175,504 B (58.16 GiB); about 31B parameters, a "30B-A3B" MoE; 1×H200 | MIT | Primary proxy; shares GLM-5.3's `tokenizer.json` byte for byte (SHA-256 `19e77364…`). The chat template and the reasoning-parser name differ (see note) | REF | [HF: zai-org/GLM-4.7-Flash](https://huggingface.co/zai-org/GLM-4.7-Flash) · [tokenizer.json](https://huggingface.co/zai-org/GLM-4.7-Flash/blob/main/tokenizer.json) · [GLM-5.3 tokenizer.json](https://huggingface.co/zai-org/GLM-5.3/blob/main/tokenizer.json) |
| `Qwen/Qwen3.6-35B-A3B-FP8` | FP8 (some BF16 tensors) | 37,463,662,160 B (34.89 GiB); 35B total, 3B active | Apache-2.0 | Secondary proxy: second capacity curve and the weight-precision study | REF | [HF: Qwen/Qwen3.6-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8) |
| `nvidia/Qwen3.6-35B-A3B-NVFP4` | NVFP4 for the linear operators of the MoE blocks; other tensors BF16 or FP8 (made with NVIDIA Model Optimizer, `--quantization modelopt`) | 23,424,338,320 B (21.82 GiB) | Apache-2.0 | NVFP4 arm of the weight-precision study | REF | [HF: nvidia/Qwen3.6-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4) |
| `Inferact/GLM-5.3-NVFP4` | NVFP4 (ModelOpt); base `zai-org/GLM-5.3-BF16` | 464,822,832,448 B (432.90 GiB) | "other" on the card (text not on the page) | GLM-5.3 NVFP4 checkpoint named for vLLM; GLM-scale precision work is parked | REF | [HF: Inferact/GLM-5.3-NVFP4](https://huggingface.co/Inferact/GLM-5.3-NVFP4) |
| `nvidia/GLM-5.3-NVFP4` | NVFP4 (ModelOpt) | 464,143,549,144 B (432.27 GiB) | NVIDIA Open Model License | Alternative GLM-5.3 NVFP4 checkpoint | REF | [HF: nvidia/GLM-5.3-NVFP4](https://huggingface.co/nvidia/GLM-5.3-NVFP4) |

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
`data/hosted_prices.json` (the same values as this table, with `source`, `retrieved_at` and the
input/output mix as fields; the loader is WP-07); a test checks that each price in the file agrees
with a row of this table. Until WP-07, `analysis/cost_per_goodput.py` still carries the older
hosted-price constants of the previous model generation. Those are not FACTS numbers and must not be published. All prices are
US dollars per million tokens, retrieved 2026-12-04.

| Item | Input | Output | Label | Source |
|---|---|---|---|---|
| Z.ai first-party list price, GLM-5.3 | $1.40 | $4.40 | REF | [artificialanalysis.ai/models/glm-5-3](https://artificialanalysis.ai/models/glm-5-3) |
| OpenRouter listing, lowest output price, GLM-5.3 (Relace) | $0.0698 | $1.32 | REF | [openrouter.ai/z-ai/glm-5.3](https://openrouter.ai/z-ai/glm-5.3) |
| OpenRouter listing, highest output price, GLM-5.3 (Baseten fp8) | $2.10 | $6.60 | REF | [openrouter.ai/z-ai/glm-5.3](https://openrouter.ai/z-ai/glm-5.3) |
| Z.ai first-party list price, GLM-5.2 (superseded) | $1.40 | $4.40 | REF | [artificialanalysis.ai/models/glm-5-2](https://artificialanalysis.ai/models/glm-5-2) |

| Item | Value | Label | Arithmetic and source |
|---|---|---|---|
| Blended price at the reference mix, Z.ai list price | $2.40 per million blended tokens | CALC | (512 × 1.40 + 256 × 4.40) / 768, the 512-in / 256-out request of section 5.1; mix stored in `data/hosted_prices.json` |
| Cache-read price, GLM-5.3 | about $0.27 per million | CALC | 1.40 × (1 − 0.81): Artificial Analysis states an 81% cache discount and no dollar figure; [artificialanalysis.ai/models/glm-5-3](https://artificialanalysis.ai/models/glm-5-3) |

Notes:
- The OpenRouter page lists many providers and variants; a provider can appear more than once, and
  the page says more prices exist than it lists. The low and high rows above are the extremes of the
  listing as fetched, not a market range.
- Replaced figures: an earlier version of this file gave a "median" of $1.40 / $4.40 and OpenRouter
  GLM-5.2 ranges (REF) of $0.77 to $3.00 input and $2.42 to $10.25 output. The $1.40 / $4.40 pair is
  Z.ai's own list price (many providers charge the same), not a median, and the ranges do not
  reproduce from today's listing, so they are dropped rather than carried forward.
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
| B200 (DGX B200, per GPU) | 180 GB HBM3e | 8 TB/s | n/a | 9 / ~4.5 PFLOPS | n/a | REF | [nvidia.com/.../dgx-b200](https://www.nvidia.com/en-us/data-center/dgx-b200/) |

B300 is listed by NVIDIA only for the 8-GPU system, so it gets its own table:

| 8-GPU system | Total GPU memory | FP8 TC | FP4 TC (sparse / dense) | FP16/BF16 TC | GPU-to-GPU NVLink | Label | Source |
|---|---|---|---|---|---|---|---|
| HGX / DGX B300 | 2.1 TB | 72 PFLOPS as listed (the DGX page footnote marks it sparse; dense is half) | 144 / 108 PFLOPS | 36 PFLOPS as listed (sparse basis) | 1.8 TB/s | REF | [nvidia.com/.../dgx-b300](https://www.nvidia.com/en-us/data-center/dgx-b300/) · [nvidia.com/.../hgx](https://www.nvidia.com/en-us/data-center/hgx/) |

Notes:
- The L4 dense figures are the page's own footnote rule applied (the card says its numbers are
  shown with sparsity and are one-half lower without); the page does not print the dense values.
- H200 has the same compute silicon as H100; the gain is memory capacity (141 vs 80 GB) and
  bandwidth (4.8 vs 3.35 TB/s), which is what a memory-bound decode step feels.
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

The study's budget is at most $30 per Modal account per month, about $100 in total. The ledger
(`docs/budget/ledger.csv`) records every real spend; these rates only price the plan.

---

## 3. Weight-memory and KV sizing (CALC: arithmetic from pinned facts)

All experts are resident, so memory follows the 753B total, not the 40B active. File sizes are
the sums of the `.safetensors` files in each repository (decimal bytes); GiB = bytes / 2^30.

| Quantity | Value | Label | Arithmetic and source |
|---|---|---|---|
| GLM-5.3 FP8 checkpoint, as shipped | 755,632,050,320 B = 703.74 GiB (~704 GiB) | REF | Sum of the safetensors files in [the file listing](https://huggingface.co/zai-org/GLM-5.3/tree/main) |
| The same, from the tensor census | 755,433,728,000 B = 703.55 GiB | CALC | 751,226,191,872 × 1 + 2,103,729,152 × 2 + 19,456 × 4. Differs from the file sum by 0.03% (file headers) |
| GLM-5.3 NVFP4 checkpoint (`Inferact/GLM-5.3-NVFP4`) | 464,822,832,448 B = 432.90 GiB (~433 GiB); the `nvidia/` variant 432.27 GiB | REF | Sum of safetensors in [the file listing](https://huggingface.co/Inferact/GLM-5.3-NVFP4/tree/main) |
| Naive 4-bit arithmetic | 376.7 GB = 350.8 GiB | CALC | 753,329,940,480 × 0.5 byte. Lower than the shipped 432.90 GiB because some tensors stay BF16 and the block scales are extra; the gap is not decomposed here |
| GLM-5.3 BF16 | 1,506,659,880,960 B = 1.507 TB = 1,403.2 GiB (~1.5 TB) | CALC | 753,329,940,480 × 2 bytes |
| GLM-4.7-Flash BF16 | 62.44 GB = 58.16 GiB | CALC | Equals 31,221,485,568 BF16 parameters × 2 bytes plus a few F32 scalars |

Node fit, weights only (decimal GB; KV cache, activations and framework overhead are additional,
and the real KV budget is a MEASURE):

| Node | Aggregate VRAM | FP8 (755.6 GB) | BF16 (1,506.7 GB) | NVFP4 (464.8 GB) | Label |
|---|---|---|---|---|---|
| 8 × H100 | 640 GB (8 × 80) | does not fit (short by 115.6 GB) | does not fit | fits, 175.2 GB left; kernel support for NVFP4 on this part is not pinned here | CALC |
| 8 × H200 | 1,128 GB (8 × 141) | fits, 372.4 GB left | does not fit (short by 378.7 GB) | fits, 663.2 GB left | CALC |
| 8 × B200 | 1,440 GB (8 × 180) | fits, 684.4 GB left | does not fit (short by 66.7 GB) | fits, 975.2 GB left | CALC |
| 8 × B300 | 2.1 TB (NVIDIA system figure) | fits | fits, about 0.59 TB left before overheads | fits | CALC |

So BF16 GLM-5.3 fits only on an 8 × B300 system, not on H200 or B200 nodes. The anchor tier is
8 × H200 with the native FP8 checkpoint.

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
| vLLM | Inference engine: PagedAttention, continuous batching, speculative decoding, OpenAI-compatible `vllm serve` | The GLM-5.3 recipe needs v0.29.0 or later, and a build containing vllm-project/vllm#62424. PyPI: 0.29.0 uploaded 2026-09-09; latest 0.34.0 uploaded 2026-11-16 | REF | [recipes.vllm.ai/zai-org/GLM-5.3](https://recipes.vllm.ai/zai-org/GLM-5.3) · [pypi.org/project/vllm](https://pypi.org/project/vllm/) |
| vLLM image digest | One `vllm/vllm-openai@sha256:…` digest across L4, H200 and B200 | pending (pinned in WP-08 and WP-24) | MEASURE | Recorded in each run manifest next to the Modal image id |
| Tokenizer mode | `--tokenizer-mode glm5_next` (older builds that do not know it fall back to `auto`) | as recipe | REF | [recipes.vllm.ai/zai-org/GLM-5.3](https://recipes.vllm.ai/zai-org/GLM-5.3) |
| Rust frontend | `VLLM_USE_RUST_FRONTEND=1` selects native GLM5Next chat rendering; `0` uses the Hugging Face renderer | as recipe | REF | [recipes.vllm.ai/zai-org/GLM-5.3](https://recipes.vllm.ai/zai-org/GLM-5.3) |
| GLM-5.3 serve flags | `--tensor-parallel-size 8 --tool-call-parser glm47 --reasoning-parser glm47 --enable-auto-tool-choice --kv-cache-dtype fp8_e4m3` (the recipe's 8 × B300 block; its H200 example uses `--kv-cache-dtype fp8`) | as recipe | REF | [recipes.vllm.ai/zai-org/GLM-5.3](https://recipes.vllm.ai/zai-org/GLM-5.3) |
| GLM-5.3 MTP flags | `--speculative-config.method mtp --speculative-config.num_speculative_tokens 5` in the recipe's FP8 examples; optional, not part of the base block | as recipe | REF | [recipes.vllm.ai/zai-org/GLM-5.3](https://recipes.vllm.ai/zai-org/GLM-5.3) |
| GLM-4.7-Flash serve flags | `--tool-call-parser glm47 --reasoning-parser glm45`, MTP with `num_speculative_tokens 1` | as model card | REF | [HF: zai-org/GLM-4.7-Flash](https://huggingface.co/zai-org/GLM-4.7-Flash) |
| NVFP4 on vLLM | `Inferact/GLM-5.3-NVFP4` is served with plain `vllm serve`; Qwen3.6 NVFP4 uses `--quantization modelopt` | as model cards | REF | [HF: Inferact/GLM-5.3-NVFP4](https://huggingface.co/Inferact/GLM-5.3-NVFP4) · [HF: nvidia/Qwen3.6-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4) |
| — tensor parallel | `--tensor-parallel-size N` splits layers across GPUs in a node | n/a | REF | [docs.vllm.ai/.../parallelism_scaling](https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html) |
| — pipeline parallel | `--pipeline-parallel-size M` splits layers across nodes | n/a | REF | [docs.vllm.ai/.../parallelism_scaling](https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html) |
| GuideLLM | Independent load generation and SLO evaluation for the reproduction of a near-knee point: full TTFT, ITL and end-to-end distributions; profiles synchronous, concurrent, throughput, constant, poisson, sweep | PyPI latest 0.8.1 (2026-10-08); the version used is pinned in the lock file in WP-14 and recorded in the manifest | REF | [github.com/vllm-project/guidellm](https://github.com/vllm-project/guidellm) · [pypi.org/project/guidellm](https://pypi.org/project/guidellm/) |
| KServe | Kubernetes model-serving: `LLMInferenceService` (v0.16+) with an OpenAI-compatible API; validated reference design, not the paid-run path | v0.19.0 (2026-06-14) | REF | [github.com/kserve/kserve/releases](https://github.com/kserve/kserve/releases) |
| KEDA | Event-driven autoscaling: handles 0→1 activation while the HPA handles 1→N; the Prometheus scaler reads queue-depth and KV-pressure metrics. Reference design | keda.sh | REF | [keda.sh/.../scaling-deployments](https://keda.sh/docs/latest/concepts/scaling-deployments/) |
| Kubernetes HPA | Native 1→N autoscaler on CPU, memory or custom metrics | k8s core | REF | [keda.sh/.../scaling-deployments](https://keda.sh/docs/latest/concepts/scaling-deployments/) |
| Ray Serve | Alternative orchestration for multi-replica or disaggregated serving. Reference design | 2026 line | REF | [kubernetesguru.com/ai-ml-on-kubernetes-2026-stack-guide](https://kubernetesguru.com/ai-ml-on-kubernetes-2026-stack-guide/) |
| llm-d | Distributed-inference layer (disaggregated prefill/decode, prefix-cache-aware routing) used with KServe and vLLM | 2026 | REF | [llm-d.ai/blog/production-grade-llm-inference-at-scale-kserve-llm-d-vllm](https://llm-d.ai/blog/production-grade-llm-inference-at-scale-kserve-llm-d-vllm) |
| Prometheus + Grafana | Metrics store and dashboards; vLLM exposes `/metrics` (`vllm:num_requests_waiting`, KV-cache usage) | n/a | REF | [docs.vllm.ai](https://docs.vllm.ai/en/latest/) |

The gateway (FastAPI, with Envoy as a reference front) is project code, not a cited component. Paid
runs use a bounded Modal function with vLLM as a subprocess; they do not use an autoscaled server.

---

## 5. Metrics and SLO definitions

The vocabulary every surface uses. TTFT, ITL, latency percentiles, goodput, success rate, the
full-SLO ceiling and the best-cost point are **MEASURE** quantities: defined here, produced by the
harness, never given a value in this file.

- **TTFT, three variants.** GLM-5.3 always thinks, so "first token" is ambiguous.
  - *TTFT (first-token)*: request send to the first streamed token of any kind, reasoning or visible.
  - *TTFT-reasoning*: request send to the first reasoning token (the `reasoning_content` delta).
  - *TTFT-visible*: request send to the first visible answer token (the `content` delta). This is
    the number a user feels as "did the answer start".
  Which variant an SLO term binds to is stated in the SLO file and in each preregistration; until
  then all three are reported.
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
- **Success rate.** The fraction of offered requests that return a valid, complete response. The
  429 rule:

  A 429 response (shed or rate-limited) counts in the offered denominator as a failed request; success among admitted requests is reported alongside it.

  A dropped, errored, truncated or timed-out request is a failure too. Shed, rate-limited, errored,
  timed-out and truncated outcomes are counted separately so none hides in another.
- **Full-SLO ceiling (contiguous).** The highest offered level at which every SLO term passes, where
  every lower level in the sweep also passes. A pass above a failing level does not count. Pass or
  fail is decided on unrounded values.
- **Best-cost point.** A separate quantity: the offered level with the lowest cost per million
  SLO-compliant output tokens. It need not equal the full-SLO ceiling. Reports name both. WP-04
  implements these definitions; this file defines them.
- **Cost per million SLO-compliant output tokens.** Rate-times-hours cost of the run (CALC, from
  section 2.1) divided by the SLO-compliant output tokens it produced (MEASURE).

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
| MODEL | Yes, with its error | Simulator output is printed with its validation error, or marked `pending` until validation exists. It is never put in the same cell as a measurement. |
| PROXY | Yes, as a proxy | Name the proxy model (GLM-4.7-Flash or Qwen3.6). Never presented as GLM-5.3; transfers to GLM-5.3 only at short contexts (2k tokens or fewer). |

Further rules:
- SLO targets (section 5.1) may be printed as targets, never phrased as an achieved result.
- A cost comparison against a hosted API may combine the hosted price (REF) with the self-hosted
  cost per million SLO-compliant output tokens only when the latter has a run ID.
- The licence line printed on any surface is the one in section 1: an MIT-like licence with a
  security-review clause for very large model-as-a-service operators; it does not restrict
  publishing benchmarks.

---

## 7. Facts not yet pinned

These have no source that this file can cite yet. They carry no number here and stay off every
surface until a source or a run ID exists.

- Per-GPU memory and memory bandwidth of the B300 (NVIDIA lists only the 8-GPU system total).
- GLM-5.3's maximum output length as a model limit (the card gives only evaluation settings) and
  its MTP acceptance length (GLM-5.2's "up to +20%" is a 5.2 REF and does not carry over).
- The vLLM engine-image digest and the GuideLLM version used (pinned in WP-08, WP-14 and WP-24).
- Whether `glm45` and `glm47` reasoning parsers behave the same on GLM-4.7-Flash output, which
  decides how far its parser behaviour stands in for GLM-5.3 (checked in WP-17).
- The ROADMAP's statement that NVIDIA's GLM-5.3 NVFP4 checkpoint is SGLang-only has no source in
  this file; only the Inferact checkpoint is cited as the vLLM one.
- The quality loss of any NVFP4 checkpoint against its parent (measured in WP-21 and WP-23c).
- The engine-reported KV bytes per token, the indexer cache dtype and the MTP layer's cache
  (section 3, MEASURE `pending`).
- GLM-4.7-Flash's context window (the card states only a default generation limit).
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
- Hugging Face model card, zai-org/GLM-5.2: https://huggingface.co/zai-org/GLM-5.2
- Artificial Analysis, GLM-5.2: https://artificialanalysis.ai/models/glm-5-2
- morphllm, GLM-5.2 overview: https://www.morphllm.com/glm-5-2
- Hugging Face, zai-org/GLM-4.7-Flash: https://huggingface.co/zai-org/GLM-4.7-Flash
- GLM-4.7-Flash tokenizer.json: https://huggingface.co/zai-org/GLM-4.7-Flash/blob/main/tokenizer.json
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
- vLLM parallelism docs: https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html
- vLLM docs: https://docs.vllm.ai/en/latest/
- vLLM on PyPI: https://pypi.org/project/vllm/
- GuideLLM: https://github.com/vllm-project/guidellm
- GuideLLM on PyPI: https://pypi.org/project/guidellm/
- KServe releases: https://github.com/kserve/kserve/releases
- KEDA scaling concepts: https://keda.sh/docs/latest/concepts/scaling-deployments/
- llm-d + KServe + vLLM: https://llm-d.ai/blog/production-grade-llm-inference-at-scale-kserve-llm-d-vllm
- 2026 Kubernetes AI stack guide: https://kubernetesguru.com/ai-ml-on-kubernetes-2026-stack-guide/

*Every downstream surface is bound to this file. If a surface needs a number that is not here, add
it here with a source first, or mark it MEASURE with a run ID or `pending` and ship the command.*
