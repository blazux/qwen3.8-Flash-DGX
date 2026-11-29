# Remaining premature EOS: GX10 diagnostics (29 November 2026)

Follow-up to [issue #31](https://github.com/blazux/qwen3.8-Flash-DGX/issues/31)
and parser fix [ce83343](https://github.com/blazux/qwen3.8-Flash-DGX/commit/ce833436bcd0cdfccdfc5888d9d58b73f25a56cf).
**The parser repair remains valid, but no task-faithful generation workaround
was established in these tests. Keep the issue open.**

## Scope and baseline

These are short, serial synthetic requests on the current Jiunsong vLLM0.33
MTP3 configuration: 500k context / YaRN, 13GiB FP8 KV and BF16 Mamba cache.
The baseline is the public A1 request from
[@marcov-dart's reproducer](https://github.com/blazux/qwen3.8-Flash-DGX/issues/31#issuecomment-7239716289).
It asks for the exact end-of-turn marker in a short explanation, with a `read`
tool offered. It does not ask for a tool call.

The failure reproduced with the same 357 prompt tokens and the same 88 generated
token IDs as the earlier reference: a real EOS248046 before any `</think>`, no
visible answer and no call. At the exact prefix immediately before EOS, its
unmodified logprob was -0.0000264641, approximately 99.997% probability for that
fixed prefix and current computation.

There were **26 bounded diagnostic requests: 25 HTTP200 and one explicit HTTP400**.
HTTP200, nonempty text and a completed harness are not task-success criteria.
Every experiment changed request-local parameters or synthetic continuation
prefixes only. Container identity, image, Config and HostConfig stayed unchanged;
health remained 200. No returned tool call was executed.

## Results

| Intervention | Observation | Assessment |
| --- | --- | --- |
| Baseline | Real EOS after 88 tokens; no reasoning close or answer | Failure reproduced |
| `logit_bias` on both EOS IDs | HTTP400: unsupported with speculative decoding in this configuration | Not a usable request option here |
| Ban both EOS with built-in `bad_words`, one next token | Selects real `<|im_start|>` instead | The next selected token is another protocol ID |
| Ban added protocol IDs, one next token | Selects ID188, the DEL character U+007F | Blocking protocol IDs does not ensure faithful ordinary text |
| Ban both EOS for the entire A1 request | Uses all 512 output tokens, emits role-open markers and reaches `length` | Does not terminate normally |
| `min_tokens=128` | Stops at 176 tokens, still no reasoning close or answer | Merely delays failure |
| `min_tokens=256` | 314 tokens and visible text, but DEL replaces the marker and the quotation remains unfinished | Not a correct answer |
| `frequency_penalty=0.3` | Real EOS after 113 tokens; no reasoning close or answer | Does not fix this trigger |
| `thinking_token_budget=32 / 64` | Generates one / two unwanted `read` calls instead of an explanation | Tool behavior regresses on this request |
| Insert the ordinary-BPE spelling of EOS into the pre-stop prefix, with / without a closing backtick | Stops again after 12 / 3 newly generated tokens without closing reasoning | Modified-prefix diagnostic; no recovery |
| Force `</think>` at the original stop position | Stops again after ten newly generated tokens, before spelling the requested marker | Forcing reasoning to end is insufficient |
| Mask EOS until an actual reasoning/tool transition, then release it | 198 + 67 tokens; two real role-open markers and EOS in an unfinished ChatML example | Failure moves into the final phase |
| JSON grammar, thinking disabled, with / without tools | Valid JSON, but answers `<\|eot_id\|>` / `</assistant>` instead of the correct marker | Format compliance does not establish correctness |
| JSON grammar with thinking enabled | 20 tokens, no visible JSON answer | Early generation stop remains |

The ordinary-BPE spelling was assembled from separately tokenized pieces and
detokenized back to the exact marker bytes, without any protocol ID. This is
explicitly an injected prefix, not unchanged model generation. Likewise the
forced reasoning close is in the new prompt; it is not a close emitted by the
unmodified model.

The phase experiment simulates two raw Completions requests: protect EOS until
`</think>` or `<tool_call>`, then continue from the exact resulting IDs with
normal EOS handling. It is not an installed logits processor, a concurrency
qualification or a validated implementation of speculative phase tracking.

Neutral arithmetic controls returned `4` with thinking enabled and disabled.
The neutral two-phase control also returned `4`. Passing these controls does not
override the failed marker-explanation task. Masked-request logprob reports still
include the unmodified EOS score; the selected IDs establish the masks' effect,
not a claim that those scores are normalized post-mask probabilities.

## What this supports

The evidence supports a protocol-token representation problem at this specific
generation prefix, separate from the already-fixed parser alignment problem.
It does **not** isolate weights, quantization, MTP or their interaction. Raw
Completions uses the same MTP engine, so bypassing the parsers is not an MTP-off
ablation. This follow-up did not test the NVIDIA checkpoint, long-context
retrieval or a quality tournament. Repeated fixed greedy prompts are not an
estimate of a general failure rate.

An upstream [vLLM tracking issue](https://github.com/vllm-project/vllm/issues/55420)
discusses EOS protection during reasoning. Its proposed
[`force_end` PR](https://github.com/vllm-project/vllm/pull/55562) is closed without
merge; it is not an available native setting. Those reports concern additional
models and workloads and are not validation on this checkpoint.

A future guard would need to preserve literal bytes, legitimate EOS, tools and
budgets, including speculative verification. It must also agree with this
recipe's parser: a quoted `<tool_call>` and a real implicit tool transition are
not interchangeable. A simplistic mask or forced `</think>` does not meet these
requirements in the tested cases. None of the diagnostic interventions above
was enabled as a default or deployed as a production fix.

[Public aggregate evidence](issue31-premature-eos-20261129.json).
[Separate parser repair and validation](ISSUE31-STRIPPED-EOS-20261129.md).
