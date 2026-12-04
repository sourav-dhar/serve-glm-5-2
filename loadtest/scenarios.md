# Traffic shapes, and why each one is in the test

A serving benchmark is only as honest as its traffic. A single fixed request shape
can make a server look good by hiding the case that breaks it. These are the shapes
this project drives, and what each one is there to expose. The SLO in `slo.yaml` is
stated for the first shape; the others need their own SLO if you hold them to one.

## 1. Chat: 512 in / 256 out (the SLO shape)

The default. Short prompt, short answer, the shape most interactive chat traffic
takes. This is what `slo.yaml` targets and what the sweep uses by default. It is
decode-heavy relative to prefill, so it stresses the KV cache and inter-token
latency more than prompt processing.

Drive it with `make loadtest` (pure-Python harness) or `make sweep` (GuideLLM). Against the mock engine, which always stops at the token cap, use `make loadtest LOADTEST_FLAGS=--expect-length-stop`; against a real engine leave the flag off.

## 2. Long context: large prompt, short answer

A big prompt (tens of thousands of tokens) with a small completion. This is
prefill-heavy: the engine spends most of the request processing the prompt, and one
long prefill can block the batch and spike TTFT for everyone else unless chunked
prefill is on (`--enable-chunked-prefill`, see `engine/engine_args.md`). It also
reserves a large KV slice per request, which lowers how many requests fit at once.
Run it to check that long requests do not starve short ones, and to see the KV
budget bite.

Override the shape:
```bash
PROMPT_TOKENS=32000 OUTPUT_TOKENS=128 make sweep
```

## 3. Bursty: quiet, then a spike

Steady low load, then a sudden 3x jump above the sustainable rate. This is the test
the whole project is built around (`make spike`). The required behaviour is to queue
a little and then shed with clean 429s, holding goodput for the requests already
admitted. The failure it catches is a cascade, where the queue grows without bound
and every in-flight request misses the SLO. Admission control (`gateway/shed.py`) is
what makes the difference visible here.

## 4. Mixed: short and long together

Real traffic is not one shape. A production sweep mixes short chat and long-context
requests in one run, because their interaction is where subtle problems live: a
burst of long prefills can push short requests past their TTFT target even while the
average looks fine. GuideLLM's dataset input supports a real mixed corpus; the
pure-Python harness uses one shape per run, so run it twice and read the two curves
together.

## A note on token accuracy

The pure-Python harness pads prompts with filler to approximate a token count; it is
not tokenizer-exact (see `harness/load_client.py`). For a shape where the exact
prompt length matters, drive the test with GuideLLM against a real tokenized dataset
rather than the synthetic `prompt_tokens=...` shape. The latency both measure is
real; only the input length is approximate in the lightweight path.
