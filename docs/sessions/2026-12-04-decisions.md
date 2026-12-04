# Session note: owner decisions recorded (2026-12-04, after WP-03)

Branch `docs-decisions-2026-12-04`. Not a work package; no GPU, no cost.

The owner accepted the recommended resolution of every open decision issue except #53, which only the owner can answer.

| Issue | Decision |
|---|---|
| #61 | The primary cost metric counts all generated output tokens (visible plus reasoning) of good requests; visible-only is reported alongside. WP-04 implements this. |
| #62 | One-replicate screens choose k only and are never reported. Every reported cell has three independent paired replicates and, near the boundary, at least 1,000 completed observations. |
| #63 | Weight-precision cell: GLM-4.7-Flash BF16 against the project's own NVFP4 (WP-23c), with the BF16 crossover re-run on the same 1×B200; WP-23c runs before WP-22. The extra cost is re-estimated when WP-22 is sized. |
| #64 | `reasoning_effort` is measured on GLM-5.3 (required hosted calls in WP-24, probes in WP-25); the proxy arm varies `enable_thinking`. |
| #60 | CLAUDE.md gate 3 now allows a frozen run plan (`docs/prereg/run-plans/`) in place of a preregistration for paid runs that are not studies. |
| #50 | A hard Modal-side timeout on the bounded paid-run function counts as the idle scale-down control. |
| #52 | Admission under bursts (WP-16) stays second in the order. |
| #51 | The engine endpoint is protected by vLLM's `--api-key` (key from a Modal Secret, never committed). WP-09 tests that a keyless request is rejected. |

**Still open: #53** (which two of the three Modal profiles are the study accounts, and the hard $30 budget in each). Needed before WP-07.

**Owner actions that cannot be done from the repo:** ask GitHub Support to purge the earlier WP-01 commit that named the private folder; check Modal's terms on pooling two free accounts; set the hard $30 Workspace budget in each Modal account under /settings/usage.

**Still tracked, not decided:** #57 (floating compose images, WP-13), #58 (wording leftovers owned by WP-26, WP-28, WP-29 and others), starter-defect issues #45 to #49 (WP-13 and WP-27).

Next: WP-04, brief in `docs/wp/WP-04.md`, issue #11.
