# Nanbeige four-policy task evaluation

This run compares the selected, frozen Nanbeige sidecar against dense KV using the same FP8 model weights. It does not retrain the model or use an LLM judge.

## Protocol

- GPU 0: dense BF16 KV.
- GPU 1: dense FP8 E4M3 KV.
- GPU 2: DMS BF16 KV.
- GPU 3: DMS FP8 E4M3 KV.
- DMS metadata: `artifacts/nanbeige-real64/epoch10-export/final/dms_metadata.json` (CR2, W8192).
- One request at a time; eager execution; prefix cache cleared between requests.
- Greedy generation, 256-token cap, native chat template with `enable_thinking=False`.
- Identical tokenized prompts for all four arms. Prompts are not truncated or padded with filler.

`benchmarks/eval_nanbeige_tasks.py` prepares a seeded subset of six LongBench QA datasets (up to 20 examples per dataset) and 24 LongBench v2 multiple-choice questions with 32K–96K input tokens. QA selection targets four prompts at or below the protected window, twelve between 8K and 32K, and four above 32K per dataset; unavailable buckets are filled from remaining eligible examples. The manifest records realized counts, source hashes and the prompt-file hash. Selection never uses model outputs.

QA scoring uses the best normalized token F1 across reference answers, matching LongBench's English QA metric, plus normalized exact match. Multiple-choice scoring parses a leading answer letter or explicit answer declaration. The comparison script recalculates scores from saved answers; per-run scores retain the original stricter parser. Raw outputs and parsed answers are retained. Missing or malformed answers score zero. Token-cap hits are reported, not discarded.

These are **custom subset results**, not official LongBench leaderboard scores. LongBench data may have been present in pretraining; this is a paired KV-policy comparison, not a contamination-free model capability claim. No Japanese task or executable code-correctness task is included in this first suite. The non-thinking setting does not qualify reasoning-mode quality.

## Outputs

Under `artifacts/nanbeige-task-eval/`:

- `data/manifest.json`: selection and dataset provenance.
- `data/cases.jsonl`: identical reference answers and tokenized prompts.
- Each policy directory: `run.json`, append-only `predictions.jsonl`, `summary.json`, and `complete.json` on successful completion.

Each prediction includes task scores, generation tokens, token-cap status, wall/prefill/decode time, peak PyTorch allocated/reserved memory, and post-prefill retention. Peak memory includes preallocated caches and is not equivalent to live KV payload. Latencies are diagnostic single-run observations, not repeated throughput benchmarks.

## Checks

Run CPU scoring checks with:

```sh
PYTHONNOUSERSITE=1 /opt/miniforge/envs/fastdms/bin/python -m pytest -q tests/test_nanbeige_tasks.py
```

See background execution logs and completion artifacts for GPU run status. Results must be compared only after checking prompt hashes, completion counts, failures, and capped outputs for all four arms.

## Results

All four policies completed 144 unique cases with matching prompt hashes and reference answers. Prompts range from 1,352 to 95,929 tokens. The complete comparison, including paired bootstrap intervals, is in `artifacts/nanbeige-task-eval/comparison.json`.

| Metric | Dense BF16 | Dense FP8 | DMS BF16 | DMS FP8 |
| --- | ---: | ---: | ---: | ---: |
| QA token F1, 120 cases (%) | 33.67 | 34.40 | 27.40 | 28.79 |
| QA exact match (%) | 15.83 | 16.67 | 13.33 | 13.33 |
| QA F1, 26 prompts at/below 8K (%) | 32.90 | 32.47 | 32.95 | 35.34 |
| QA F1, 94 prompts above 8K (%) | 33.89 | 34.93 | 25.86 | 26.98 |
| QA outputs hitting 256-token cap | 6 | 8 | 31 | 32 |
| LongBench v2 accuracy, 24 cases | 7/24 | 7/24 | 7/24 | 6/24 |
| All outputs hitting cap | 13 | 16 | 39 | 39 |
| Maximum PyTorch allocated GiB | 71.22 | 61.67 | 62.74 | 57.55 |
| Sum of measured request seconds | 1115.4 | 1258.3 | 1399.5 | 1354.6 |

QA F1 by dataset:

| Dataset, 20 cases each | Dense BF16 | Dense FP8 | DMS BF16 | DMS FP8 |
| --- | ---: | ---: | ---: | ---: |
| HotpotQA | 50.11 | 50.22 | 48.08 | 47.92 |
| 2WikiMQA | 25.08 | 25.06 | 15.69 | 15.77 |
| MuSiQue | 20.98 | 24.50 | 26.75 | 26.62 |
| Qasper | 43.36 | 43.44 | 30.93 | 33.50 |
| MultiFieldQA English | 43.59 | 42.53 | 24.08 | 30.25 |
| NarrativeQA | 18.93 | 20.64 | 18.85 | 18.67 |

The mean paired QA F1 difference versus dense BF16 is +0.73 points for dense FP8 (bootstrap 95% interval −0.40 to +2.41), −6.28 for DMS BF16 (−10.60 to −2.30), and −4.89 for DMS FP8 (−9.19 to −0.72). These intervals describe this selected subset, not a representative population of all user workloads.

The DMS deficit is concentrated in prompts above the protected window and accompanies substantially more verbose/capped answers. Average QA output length rises from 55.6 tokens (dense BF16) to 94.8 (both DMS variants). In the post-hoc subset where neither the reference nor candidate hits the cap, DMS F1 differences are slightly positive (+0.60/+0.52 points), but this excludes candidate failures and is not evidence of parity. A longer-output-budget paired rerun is needed to distinguish truncation from persistent answer errors. Raising the cap must not silently replace these original results.

LongBench v2 is inconclusive: only 24 cases, near-chance accuracy, many capped outputs, and multiple answers that do not obey the requested format. Matching 7/24 is not a quality qualification.

Under this implementation and configuration, BF16 DMS saves less peak memory than dense FP8 and does not improve observed request latency or task scores. Peak allocations include different dense/compact cache reservation strategies and temporary buffers, so they are not a comparison of live payload alone. Longer DMS outputs also confound wall-time comparisons. No fixed-output throughput claim follows.

**Decision:** retain dense FP8 as the stronger memory-saving baseline for this tested setting. Do not promote the current DMS policy on the earlier KL evidence. First follow up with a larger generation budget and a native-thinking control on a fixed subset, then tune retention/window only if the real-task gap remains. Japanese, executable code correctness, follow-up questions, and 128K task scoring remain untested.

## Runtime repair during evaluation

The original BF16 DMS process stopped after 59 complete cases when generation crossed a window-expiry boundary. The full-expiry Triton kernel attempted to materialize 4,194,304 elements, exceeding Triton's 1,048,576-element limit. `CompactKVManager.apply_dms_evictions` now falls back to its existing PyTorch implementation when the rounded capacity times head dimension exceeds that limit, preserving the automatic window-expiry cadence. The incremental dispatch has the same guard.

The BF16 DMS run resumes from its append-only predictions after validating prompt and configuration identities. The FP8 DMS process is also restarted with the same fix; completed outputs are retained. Earlier cases did not take the failing full-expiry branch. A GPU regression checks fallback output parity for BF16 and FP8 storage; the existing small-kernel expiry parity test also passes. This is a correctness repair, not a speed optimization. Expiry-boundary timing includes the fallback overhead.
