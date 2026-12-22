# vLLM 0.35 on DGX Spark

This is a port of the recipe to the official `vllm/vllm-openai:v0.35.0` image.
It has been smoke-tested on one DGX Spark. It has not been through the paired
benchmarks, tool probes or tournament that the 0.33 release had.

```bash
./flash setup
./flash serve
```

An existing `-fp8hybrid` checkpoint is no longer used and can be deleted once
you don't need to go back to 0.33.

## What happened to each patch

| Patch | On 0.35 |
| --- | --- |
| 1 PLE mmap | Replaced by `--engram-config '{"disk_offload": true}'` |
| 6 hybrid mode | Replaced by `--quantization-config` targets: vLLM converts the BF16 side layers to FP8 while it loads the published checkpoint. Scales are per channel, where the converted checkpoint used 128x128 blocks |
| 4 block size | Upstream: the raw-key ring no longer lowers the global block size |
| 14, 15, 17 weight loading | Dropped: upstream now faults mmap pages in on the CPU before the copy |
| 2, 5, 8, 10, 18, 22, 26 | Unchanged |
| 12, 13 parser | Rebased (`src/patches/qwen-parser-v035.patch`), with a test that runs in the image build |
| 20, 23, 24, 25 | Rebased; source guards and fixtures updated |
| 19, 21 Responses, schema arguments | **Not ported** |

Patches 8 and 13 were checked against the stock 0.35 image and are still needed.
Stock 0.35 gave identical logprobs in 0 of 6 repeated cold prompts, and 6 of 6
with patch 8. It also returned a fenced example of a tool call as a real call.

## Known gaps

- **Tool calls quoted while reasoning.** Patch 19 held back a complete, unfenced
  call written inside reasoning. Without it that call is returned to the client.
  This reproduces on the default profile by asking the model to show its raw tool
  call markup without running anything.
- **Responses API.** The strict argument checks from patches 19 and 21 are absent.
  `/v1/responses` was not tested.
- **`MODE=hybrid-mtp`** (`radixark-graft`) needs the converted checkpoint, so it
  stops with an error. The RadixArk checkpoint was not tested in any mode.
- **PLE metrics.** The `vllm:ple_mmap_*` counters went away with patch 1, as did
  `MADVISE`, `FAST_ROWS`, `WORKERS`, `PREWARM` and `PROM_MULTIPROC`.
  `scripts/ab-bench.sh` still expects those counters.
- **Not run:** the 1M profiles, `shared`, vision, and patch 26 against a server.

## Measurements

One DGX Spark, NVIDIA checkpoint, 500k context, MTP3, 13 GiB FP8 KV. Decode
throughput is counted only while every stream is decoding, greedy, mean of
three rounds. The 0.33 column is an earlier run of this recipe's 0.33 image with
the same probe and a different launcher, so treat small differences as noise.

| Streams | 0.33 | 0.35 `default` |
| ---: | ---: | ---: |
| 1 | 40.5 tok/s | 45.0 tok/s |
| 2 | 61.2 tok/s | 65.9 tok/s |
| 4 | 90.7 tok/s | 95.5 tok/s |

The KV cache holds 909,509 tokens on both. This says nothing about prefill or
sampled decode.

| Check | Result |
| --- | --- |
| `default` | `./flash test` passes, 293k-token retrieval correct, cold repeats identical 6/6 |
| `default`, cold against cache hit | First-token logprobs differ by up to 0.56, as in #73 |
| `prefix-cache-safe` | Cold and cache-hit first-token logprobs identical |
| `dflash` | Boots and generates; accepted 4,898 of 12,872 draft tokens; 40.7 tok/s at one stream in the same probe |
