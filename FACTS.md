# FACTS.md — Serve GLM-5.2 like a company would

Single source of truth for this capstone. The repo, the website, the slide deck, and the
companion book all draw from this file and must not contradict it. If a number is not here,
it does not go into any surface.

---

## 0. The honesty rule (read first, applies to every surface)

This project runs on a laptop that has no production GPU cluster attached. We cannot run
GLM-5.2 at scale here, so we do not print a serving number as if we measured it. Every number
in this file and every downstream surface is one of two kinds, and each row is labelled:

- **REF (published reference).** A figure from a primary source, carried with its URL. These
  are model quality and hardware datasheet numbers. We cite them; we did not produce them.
- **MEASURE (you will measure).** A serving metric such as p95 TTFT, p99 latency, success
  rate, goodput, or the concurrency ceiling. These depend on the student's own hardware,
  quantization, and traffic. We never print a value for these. We print the exact command
  that produces the value on the reader's cluster.

A third kind is arithmetic:

- **CALC (computed from pinned facts).** Weight-memory sizing follows from the parameter count
  by multiplication. It is stated as arithmetic, labelled CALC, and it is not a measurement.
  Where a quantity needs a served-model detail we have not pinned (KV-cache bytes per token,
  for example), it becomes a MEASURE row rather than a guess.

A results table may mix REF rows (cited) and MEASURE rows (blank value, with the reproduce
command). It may never present a MEASURE quantity as if it had a known value. A paying student
will run the harness and check.

Two smaller disciplines that a sharp reader checks:

- **Sparsity caveat on GPU FLOPS.** NVIDIA's headline Tensor Core TFLOPS include 2:4
  structured sparsity. Dense throughput, which is what dense LLM inference actually uses, is
  half the headline number. Both are recorded below.
- **MoE resident-weight caveat.** GLM-5.2 activates about 40B parameters per token, but all
  753B parameters live in GPU memory at once. Sizing uses the total count, not the active
  count.

---

## 1. The model — GLM-5.2

| Property | Value | Kind | Source |
|---|---|---|---|
| Developer | Z.ai (Zhipu AI) | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| Release date | 2026-06-13 | REF | [morphllm.com/glm-5-2](https://www.morphllm.com/glm-5-2) |
| Total parameters | 753B | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| Active parameters / token | ~40B (Mixture-of-Experts) | REF | [artificialanalysis.ai/models/glm-5-2](https://artificialanalysis.ai/models/glm-5-2) |
| Context window | 1,000,000 tokens | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| Max output tokens | up to 163,840 (reasoning); 128K typical | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| License | MIT, no regional limits | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| Attention | Sparse attention with IndexShare (one indexer reused across every four sparse-attention layers) | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| Speculative decoding | Improved Multi-Token Prediction (MTP) layer, acceptance length up to +20% | REF | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |

Note on the total count: the Hugging Face card lists **753B**. One market aggregator paraphrased
it as 744B; we use the card figure (753B) and flag the discrepancy rather than average them.

### 1.1 Published quality benchmarks (all REF — we cite, we did not run them)

These describe model *quality*, not serving performance. They belong on the website only as
context for "what you are serving," never as a claim about your cluster.

| Benchmark | Score | Source |
|---|---|---|
| Humanity's Last Exam (HLE) | 40.5 | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| HLE (with tools) | 54.7 | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| AIME 2026 | 99.2 | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| GPQA-Diamond | 91.2 | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| SWE-bench Pro | 62.1 | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| Terminal-Bench 2.1 (Terminus-2) | 81.0 | [HF: zai-org/GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) |
| FrontierSWE | 74.4 | [morphllm.com/glm-5-2](https://www.morphllm.com/glm-5-2) |

### 1.2 Hosted API pricing (REF, provider-dependent)

The capstone serves the open weights ourselves. A hosted endpoint is only the cost baseline
we compare our self-hosted goodput-per-dollar against. Pricing spans providers, so we quote a
range, not a single figure.

| Item | Value | Source |
|---|---|---|
| Median input price | ~$1.40 / 1M tokens | [artificialanalysis.ai/models/glm-5-2](https://artificialanalysis.ai/models/glm-5-2) |
| Median output price | ~$4.40 / 1M tokens | [artificialanalysis.ai/models/glm-5-2](https://artificialanalysis.ai/models/glm-5-2) |
| Input price range (across providers) | $0.77 – $3.00 / 1M | [openrouter.ai/z-ai/glm-5.2](https://openrouter.ai/z-ai/glm-5.2) |
| Output price range (across providers) | $2.42 – $10.25 / 1M | [openrouter.ai/z-ai/glm-5.2](https://openrouter.ai/z-ai/glm-5.2) |
| Cache-read price (mid-2026) | ~$0.27 / 1M | [artificialanalysis.ai/models/glm-5-2](https://artificialanalysis.ai/models/glm-5-2) |

---

## 2. The hardware (REF — NVIDIA datasheets)

Headline Tensor Core TFLOPS on NVIDIA pages include 2:4 sparsity. Dense inference uses the
dense figure, which is half. Both columns are recorded so a surface never quietly uses the
larger one.

| GPU | Memory | Bandwidth | FP16/BF16 TC (sparse / dense) | FP8 TC (sparse / dense) | NVLink | Source |
|---|---|---|---|---|---|---|
| H100 SXM5 | 80 GB HBM3 | 3.35 TB/s | 1,979 / ~990 TFLOPS | 3,958 / ~1,979 TFLOPS | 900 GB/s | [nvidia.com/.../h100](https://www.nvidia.com/en-us/data-center/h100/) |
| H200 SXM | 141 GB HBM3e | 4.8 TB/s | 1,979 / ~990 TFLOPS | 3,958 / ~1,979 TFLOPS | 900 GB/s | [nvidia.com/.../h200](https://www.nvidia.com/en-us/data-center/h200/) |
| B200 (DGX B200, per GPU) | 180 GB HBM3e | 8 TB/s | — | 9 / ~4.5 PFLOPS | — | [nvidia.com/.../dgx-b200](https://www.nvidia.com/en-us/data-center/dgx-b200/) |

Notes:
- H200 has the same compute silicon as H100; the gain is memory capacity (141 vs 80 GB) and
  bandwidth (4.8 vs 3.35 TB/s), which is what a memory-bound decode step actually feels.
- B200 (DGX B200) additionally lists FP4 at 18 / ~9 PFLOPS per GPU (sparse / dense). Some
  stand-alone B200 SKUs are listed at up to 192 GB; we pin the DGX B200 figure (180 GB) with
  its source and flag the variance.

---

## 3. Weight-memory sizing (CALC — arithmetic from the parameter count)

All experts are resident, so memory follows the 753B total, not the 40B active. Bytes per
parameter by dtype: BF16 = 2, FP8 = 1, 4-bit ≈ 0.5.

| Precision | Weight memory | Arithmetic |
|---|---|---|
| BF16 | ~1,506 GB (~1.5 TB) | 753e9 × 2 bytes |
| FP8 | ~753 GB | 753e9 × 1 byte |
| 4-bit (w4) | ~376 GB | 753e9 × 0.5 byte |

Node-fit, weights only (KV cache, activations, and framework overhead are additional and are
a MEASURE, not a CALC):

| Node | Aggregate VRAM | FP8 weights (~753 GB) | Implication |
|---|---|---|---|
| 8 × H100 | 640 GB | does **not** fit | needs 4-bit (~376 GB, fits with KV room) or 16×H100 across 2 nodes (tensor + pipeline parallel) |
| 8 × H200 | 1,128 GB | fits, ~375 GB left | tensor-parallel 8; remaining budget serves KV cache + activations |
| 8 × B200 | 1,440 GB | fits comfortably | larger KV budget → higher sustainable concurrency |

The KV-cache bytes-per-token figure needs GLM-5.2 layer and head dimensions we have not
pinned from a primary source, and the usable KV budget depends on `--gpu-memory-utilization`
and the tensor-parallel layout. It is therefore a MEASURE: read it off vLLM's own startup log
and `/metrics` on the target cluster, do not estimate it here.

---

## 4. The serving stack (REF — tools and versions)

Pin the exact version you install in `requirements.txt` / image tags; the numbers below are
the current line as of mid-2026. Verify against each project's own release page before a run.

| Component | Role in this project | Version (mid-2026) | Source |
|---|---|---|---|
| vLLM | Inference engine: PagedAttention, continuous batching, speculative decoding, OpenAI-compatible `vllm serve` | 0.11.0 (2025-10-04); current PyPI line 0.25.x | [pypi.org/project/vllm](https://pypi.org/project/vllm/) · [docs.vllm.ai](https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html) |
| — tensor parallel | `--tensor-parallel-size N` splits layers across GPUs in a node (Megatron-LM algorithm) | — | [docs.vllm.ai/.../parallelism_scaling](https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html) |
| — pipeline parallel | `--pipeline-parallel-size M` splits layers across nodes | — | [docs.vllm.ai/.../parallelism_scaling](https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html) |
| GuideLLM | Load generation and SLO evaluation: full distributions for TTFT, ITL, end-to-end latency; profiles synchronous, concurrent, throughput, constant (rate), poisson, sweep | vllm-project/guidellm | [github.com/vllm-project/guidellm](https://github.com/vllm-project/guidellm) |
| KServe | Kubernetes model-serving: `LLMInferenceService` (v0.16+) with OpenAI-compatible API, token streaming, autoscaling, canary; wraps vLLM | v0.19.0 (2026-06-14) | [github.com/kserve/kserve/releases](https://github.com/kserve/kserve/releases) |
| KEDA | Event-driven autoscaling: drives the HPA, handles 0→1 (activation) while HPA handles 1→N; Prometheus scaler reads queue-depth / KV-pressure metrics | keda.sh | [keda.sh/.../scaling-deployments](https://keda.sh/docs/latest/concepts/scaling-deployments/) |
| Kubernetes HPA | Native 1→N autoscaler on CPU/memory/custom metrics | k8s core | [keda.sh/.../scaling-deployments](https://keda.sh/docs/latest/concepts/scaling-deployments/) |
| Ray Serve | Alternative orchestration for multi-replica / disaggregated serving in the Ray ecosystem | 2026 line | [kubernetesguru.com/ai-ml-on-kubernetes-2026-stack-guide](https://kubernetesguru.com/ai-ml-on-kubernetes-2026-stack-guide/) |
| llm-d | 2026 distributed-inference layer (disaggregated prefill/decode, prefix-cache-aware routing) used with KServe + vLLM | 2026 | [llm-d.ai/blog/production-grade-llm-inference-at-scale-kserve-llm-d-vllm](https://llm-d.ai/blog/production-grade-llm-inference-at-scale-kserve-llm-d-vllm) |
| Envoy / FastAPI | Gateway in front of the engine: auth, rate limits, SSE streaming, retries, cross-engine fallback | — | project code |
| Prometheus + Grafana | Metrics store and dashboards; vLLM exposes `/metrics` (`vllm:num_requests_waiting`, KV-cache usage) | — | [docs.vllm.ai](https://docs.vllm.ai/en/latest/) |

---

## 5. Metrics and SLO definitions

The vocabulary every surface uses. TTFT, ITL, latency percentiles, goodput, and the
concurrency ceiling are all **MEASURE** quantities: defined here, produced by the harness,
never given a value in this file.

- **TTFT (time to first token).** Request send to first streamed token. The number a user
  feels as "did it start."
- **ITL (inter-token latency).** Gap between successive streamed tokens during decode. Governs
  the reading-speed feel once generation starts.
- **End-to-end latency.** Send to last token. Reported as p50 / p95 / p99.
- **Throughput.** Output tokens per second (and requests per second) the cluster completes.
- **Goodput.** Requests that complete *within the SLO*, as a fraction of requests offered.
  This is the metric the project argues for over raw throughput: a server can raise tokens/sec
  while goodput falls, because the extra requests miss their deadline.
- **Success rate.** Fraction of offered requests that return a valid (non-5xx, non-timeout)
  response. Shedding with a clean 429 is *not* a failure; a dropped or timed-out request is.
- **Concurrency ceiling.** The offered concurrency at which SLO attainment falls below target.
  Found with GuideLLM's `sweep` profile, reported as a curve of goodput vs offered load.

### 5.1 The SLO the student commits to (a target, not a measurement)

These are the *design targets* the service is held to. They are chosen up front, then the
harness reports attainment against them. They are not claims about achieved performance.

| SLO term | Target (for a 512-in / 256-out chat request) |
|---|---|
| p95 TTFT | ≤ 2,000 ms |
| p99 end-to-end latency | ≤ 20 s |
| Success rate under load | ≥ 99% |
| Goodput at the stated operating point | ≥ 95% of offered |

### 5.2 The behaviour under load that the project must demonstrate

- **The 3× spike test.** Drive the service to three times its measured sustainable rate. The
  required behaviour: queue and shed (clean 429 / load-shed) while keeping goodput for admitted
  requests. The failure the project exists to prevent: cascade failure, where latency for all
  in-flight requests blows past the SLO and the success rate collapses.
- **The honest headline.** The deliverable reports goodput vs raw throughput on the same axes,
  and names the concurrency ceiling where SLO attainment collapses. Both come from the harness
  run on the student's hardware.

---

## 6. What the surfaces may state vs what they must defer

| Claim type | Allowed to print a value? | Rule |
|---|---|---|
| GLM-5.2 quality benchmark (§1.1) | Yes | REF, with the cited source next to it |
| Hardware datasheet number (§2) | Yes | REF, dense figure when the context is inference |
| Weight-memory sizing (§3) | Yes | CALC, shown as arithmetic and labelled |
| TTFT / ITL / latency / throughput / goodput / concurrency ceiling | **No** | MEASURE: print the reproduce command, leave the value to the run |
| SLO targets (§5.1) | Yes, as a *target* | Never phrased as an achieved result |
| Cost-per-goodput comparison vs hosted API | Only the API price (REF); the self-hosted side is MEASURE | Combine only after a real run |

---

## 7. Source list

- Hugging Face model card, zai-org/GLM-5.2 — https://huggingface.co/zai-org/GLM-5.2
- Artificial Analysis, GLM-5.2 — https://artificialanalysis.ai/models/glm-5-2
- morphllm, GLM-5.2 overview — https://www.morphllm.com/glm-5-2
- OpenRouter, GLM-5.2 pricing — https://openrouter.ai/z-ai/glm-5.2
- NVIDIA H100 — https://www.nvidia.com/en-us/data-center/h100/
- NVIDIA H200 — https://www.nvidia.com/en-us/data-center/h200/
- NVIDIA DGX B200 — https://www.nvidia.com/en-us/data-center/dgx-b200/
- vLLM parallelism docs — https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html
- vLLM on PyPI — https://pypi.org/project/vllm/
- GuideLLM — https://github.com/vllm-project/guidellm
- KServe releases — https://github.com/kserve/kserve/releases
- KEDA scaling concepts — https://keda.sh/docs/latest/concepts/scaling-deployments/
- llm-d + KServe + vLLM — https://llm-d.ai/blog/production-grade-llm-inference-at-scale-kserve-llm-d-vllm
- 2026 Kubernetes AI stack guide — https://kubernetesguru.com/ai-ml-on-kubernetes-2026-stack-guide/

*Every downstream surface is bound to this file. If a surface needs a number that is not here,
add it here with a source first, or mark it MEASURE and ship the command instead.*
