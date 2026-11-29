# Patch 25: preserve emitted answers around stripped EOS (29 November 2026)

Thanks to [@marcov-dart's reproducer](https://github.com/blazux/qwen3.8-Flash-DGX/issues/31#issuecomment-7239716289),
we isolated a parser failure alongside the genuine premature-generation EOS
already tracked in issue31.

## Behavior and rebuild

An earlier ordinary-BPE spelling such as `<|im_end|>` could steal the alignment
anchor for a real final EOS whose text had already been removed by the server.
The scanner could then defer a genuine `</think>`, hide the already-generated
answer in reasoning, and remove literal bytes. The same generated token array
could produce different visible content with and without streaming.

Patch25 handles a trailing run of DROP terminal IDs when removing their
spellings makes the remaining chunks reconstruct the entire visible delta
**exactly**. It preserves those IDs as zero-width terminals and retains the
existing contextual-decoding fallback for cases outside that exact equality.
The source and patch hashes are checked before application; upstream source
drift aborts the build without modifying the target.

No profile, weights, generation settings, EOS stopping rule, tool schema or
argument-repair policy changes. There is no new runtime knob.

After updating the checkout, rebuild and recreate the serving container:

```sh
./flash setup
./flash serve
./flash wait
./flash test
```

Existing images are not modified by pulling the repository. The image label
`qwen38.parser-eos=stripped-drop-v1` is set only after the guarded patch succeeds.

## CPU comparison

The candidate image was derived from the exact current vLLM0.33 serving image,
adding only patch25. Tests imported installed code in separate CPU containers,
with no network/GPU access or model-weight loading.

| Check | Reference | Candidate |
| --- | ---: | ---: |
| Upstream v0.33 parser-engine suite | 6037/6038 | 6037/6038 |
| Safe-output regression methods | 67/67 | 67/67 |
| Literal-byte fidelity fixtures | 21/21 | 21/21 |
| Author schema cases | 22/23 | 22/23 |
| Schema integration | 11/11 | 11/11 |
| Chat compatibility | 10/10 | 10/10 |
| New scanner/patch-guard cases | Regression reproduced | 150/150 |
| New real-tokenizer byte/channel checks | Regression reproduced | 145/145 |

The separate installed Responses suite also passes on both images.
No new failures, errors or skipped upstream cases were observed.

The retained upstream failure is exactly
`TestTruncatedToolOpenerStreamParity.test_content_around_unpromoted_tool_block_stays_ordered`.
The retained author-schema failure is exactly
`ArgumentSchema.test_namespace_uses_exact_offered_schema`.
Neither is suppressed or counted as passing. They are distinct existing limits.

The model-free fixture also reproduces the collision against upstream scanner
source; the reviewed v0.33 scanner is byte-identical to v0.34's scanner.
That source equality is not a claim of full v0.34 serving validation.

## Live GX10 validation

The isolated live trial uses the current Jiunsong abliterated checkpoint,
MTP3, 500k context / YaRN, 13GiB FP8 KV cache and BF16 Mamba cache, with the
same serving arguments and environment as its reference. The original
serving container is preserved and restored after the trial.

All live checks passed. The spell-only A5 case generated the same 502 token IDs as
its original production reference; nonstreaming now returns 268 final-answer
characters, byte-identical to streaming. The original nonstreaming reference
returned no visible answer. All four raw prompt-ID replays matched their Chat
generation IDs.

The JSON control and forced tool-call checks passed without executing any tool.
Responses completed the benign request and explicitly rejected the genuine
empty generation. The principal A1 trigger still ends at the same real EOS after
88 tokens, confirming that this repair does not manufacture a missing answer.

The original container was restored with exact identity, image, Config and
HostConfig preserved. Fresh health and generation checks passed, and no trial
containers remain. The trial stayed within its bounded restoration window.
The candidate was tested separately; this validation is not a production
promotion or a new 500k retrieval qualification.

[Machine-readable public evidence](issue31-stripped-eos-20261129.json).

## Scope

This repair preserves data that the model already generated. It cannot recover
a missing continuation after an actual premature EOS. The principal trigger
still produces that separate generation-side failure in the reference.
Keep [issue31](https://github.com/blazux/qwen3.8-Flash-DGX/issues/31) open.

The subsequent [generation-side diagnostics](ISSUE31-PREMATURE-EOS-20261129.md)
test EOS masks, reasoning budgets and constrained output separately. None
established a task-faithful correction for the genuine premature stop.

These are deterministic parser/protocol checks and short synthetic live probes,
not a model-quality tournament, long-session guarantee or throughput comparison.
No general failure rate is inferred from repeated fixed prompts.

Source hashes:

- Reviewed scanner: `5800a7db3ab9dd505f9f6dbdcdcda5b98a4c530e4417d2e0dfadc3b53a7c972e`.
- Patched scanner: `c396de81414a28fa987dccc21cde5333b4ecf0d3b45c77b66773937bac16d191`.

[Regression commands and fixture provenance](../../tests/issue31_stripped_eos/README.md).
