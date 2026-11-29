# Optional Chat literal encoding: validation

This is qualification of an explicit text/JSON option for [issue #31](https://github.com/blazux/qwen3.8-Flash-DGX/issues/31).
The standard `mtp-fast` profile and serving settings are unchanged. The option
is not a general solution for genuine premature model EOS.

**Outcome:** keep this option disabled in the standard recipe. It has measured
tool-request costs and improves some literal-copy cases, but does not make
complex marker copying reliable.

## Comparison

The intended paired comparison uses the same rebuilt vLLM 0.33 image, target
checkpoint, 500,000-token YaRN context, MTP3, 13 GiB FP8 KV cache, BF16 Mamba
cache, CPU affinity, batch and sequence limits. One arm omits the per-request
flag; the other explicitly sets `literal_encoding=true`. This isolates the
option rather than comparing different models or recipes.

The temporary optional server uses `--tokenizer-mode qwen_literal`. The original
production container and configuration are preserved for restoration. No
generated tool is executed. Test prompts are synthetic; only public aggregate
measurements and hashes are retained in this document.

## What has been checked

- Plugin registration only adds a separate tokenizer/renderer mode. It does
  not install request hooks or construct the ordinary-token backend in the
  standard HF server.
- CPU checks cover all 33 added-token spellings as data, canonical template
  equivalence, immutable history, concurrent rendering and tokenizer use.
- Actual vLLM request classes and preprocessing enforce the configured Chat
  limit, while token counting can return the full untruncated input length.
- Tests exercise the serving parser and render path with the benchmark's exact
  forced-tool request and both values of the streaming flag. These CPU checks
  do not generate model output or prove streaming transport correctness.
- The original client tool schemas stay available for response validation;
  unsupported schemas and tokenization transformations fail closed.

## Costs and limits

The configured limit remains **500,000 model tokens**. Protected data may occupy
more tokens, so usable source-text capacity can decrease. JSON tool envelopes
and escaping can also increase prompt or output lengths. Extra frontend work,
first-use tokenizer/grammar setup, MTP acceptance and streaming argument
buffering must be measured for the workload. There is no zero-overhead claim.

Actual frontend token accounting for six synthetic requests gives the following
counts. The ordinary HF renderer and the optional renderer with the flag OFF
produce identical token IDs for every row. These are CPU rendering results,
not model quality or speed measurements.

| Request | Standard / option OFF | Option ON | Extra prompt tokens |
| --- | ---: | ---: | ---: |
| Plain text | 44 | 44 | 0 |
| Simple tool, ordinary path | 330 | 417 | +87 (+26.4%) |
| Simple tool, literal marker in path | 331 | 421 | +90 (+27.2%) |
| 32 tools, ordinary path | 2,428 | 3,414 | +986 (+40.6%) |
| 32 tools, literal marker in path | 2,429 | 3,418 | +989 (+40.7%) |
| Nested arguments and escapes | 487 | 583 | +96 (+19.7%) |

These percentages depend on prompt length and tool declarations. They are not
a fixed percentage reduction of the 500k context limit.

## Actual GX10 Chat measurements

The benchmark portion recorded **123 Chat requests, all HTTP 200**, with no mismatch
between `/tokenize` and the actual Chat prompt IDs or reported prompt usage.
The configuration stayed unchanged. Coverage comprises 84 performance requests,
6 separately labelled warmups, 8 fresh-context requests and 25 screening
requests. The run stopped at its admission reserve: the full screen and the
mixed-payload concurrency phase did **not** complete. Completed performance
waves cover two repetitions at C1, C2 and C4; observations within a wave and
repeated greedy requests are correlated.

### Text without tools

The 256-output-token fixture had identical prompt and output IDs in both arms.
Streamed generation observations were close:

| Concurrent requests | OFF tok/s | ON tok/s |
| --- | ---: | ---: |
| 1 | 60.93 | 60.90 |
| 2 | 51.85 | 51.83 |
| 4 | 42.94 | 43.44 |

Fresh-prefix native prefill timings are below. Each row has only **one steady
observation per arm**, after a separate first-length observation. These are
vLLM request-phase timings, not pure CUDA-kernel timings or confidence bounds.
The two-token `READY` answer is unsuitable for measuring sustained generation.

| Actual input tokens, identical in both arms | OFF prefill | ON prefill |
| --- | ---: | ---: |
| 15,929 | 4.598 s | 4.584 s |
| 63,761 | 18.562 s | 18.833 s |

These small samples do not establish universal zero overhead. The configured
500k ceiling was retained; a near-500k request was not exercised.

### Tools and streaming costs

The repeated ordinary-text edit fixture was exact in **14/14 measured calls per
arm**. Its prompt grew from 434 to 521 tokens. Even with correct application
results, the option increased total latency and delayed visible arguments:

| Concurrent requests | Total latency increase, ON vs OFF | First arguments, OFF → ON |
| --- | ---: | ---: |
| 1 | +1.3% | 0.610 → 2.130 s |
| 2 | +8.9% | 0.978 → 3.047 s |
| 4 | +11.0% | 1.266 → 3.543 s |

These are fixture-specific median observations. Buffering the declared JSON
envelope contributes to the argument-delivery delay; model tok/s alone hides
this application-visible cost.

### Copy fidelity and remaining failures

| Completed synthetic fixture | Exact OFF | Exact ON | Coverage |
| --- | ---: | ---: | --- |
| Literal marker copied as text, thinking OFF | 0/2 | 2/2 | Full response and SSE |
| Literal marker copied as text, thinking ON | 0/2 | 2/2 | Full response and SSE |
| Ordinary path in a read call | 0/2 | 2/2 | Full response and SSE |
| Complex edit containing marker spellings | 0/14 | 7/14 | SSE, C1/C2/C4 |
| Asked to name EOS without its literal spelling in the input | 0/2 | 0/2 | Full response and SSE |

These exact-copy controls are not a general answer-quality benchmark. In
particular, shorter incorrect tool outputs are **not** speed improvements.
All six completed screening pairs per arm had identical generated IDs, visible
content and parsed calls between full-response and SSE requests. Identical
failure in both modes is still a failure. Distinct concurrent payload/schema
isolation and the remaining tool/schema screening cases require further live
qualification before recommending broad use.

A separate CPU audit compared the actual generated tool-frame IDs and their
declared JSON objects with the returned API arguments. All **32 comparable
responses preserved the emitted values exactly**, after one JSON decode and
validation against the original schema: 1 nonstreaming response, plus 7/8/16
streaming responses at C1/C2/C4. These are actual model responses, not chunk
replays. The other 29 protected responses had no applicable tool payload. This
does not turn a model's incorrect copied value into a correct answer, and the
bare-EOS prompt still failed, including a generated role-start control token.

## Regression coverage and restoration

The real frontend defaults are covered explicitly: vLLM injects
`cohere_format="cmd4"` even for Qwen. The adapter discards only that exact default
after checking both the approved Qwen template hash and native HF filtering.
Other values and unknown options are rejected. Six unsupported live HTTP
controls returned 400 before generation.

Persisted [regression tests](../../tests/issue31_literal_encoding/README.md)
include the independent pinned template, 144 option combinations, tools/history
contracts, source/registry isolation and the installed vLLM preprocessing path.
CPU rendering checks are kept distinct from actual model-generation evidence.
All 27 tool regression checks passed with the real image dependencies. Registry
isolation and the full installed renderer/frontend checks also passed without
initializing CUDA. The lightweight suite passes 31 checks with its documented
Jinja2/jsonschema/referencing dependencies; 3 checks requiring vLLM are explicitly
skipped there and covered separately inside the image.

The original production container, image and configuration were restored and
verified healthy after the trial. The optional image was not promoted.
The [public aggregate data](ISSUE31-CHAT-ENCODING-20261129.json) retain counts,
timings and source hashes; raw captures are excluded.

The option remains disabled in the standard profiles. See
[activation and supported scope](../LITERAL-ENCODING.md) before testing it.
