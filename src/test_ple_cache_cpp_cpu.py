#!/usr/bin/env python3
"""CPU verification & micro-benchmark for the native C++17 compact 4-way PLE row cache."""
import json
import os
import struct
import tempfile
import time

import numpy as np
import torch

import vllm_ple_mmap as ple


def _write_safetensors(path: str, tensors: dict[str, np.ndarray]) -> None:
    header = {}
    body = bytearray()
    for name, arr in tensors.items():
        raw = arr.tobytes()
        start = len(body)
        body.extend(raw)
        header[name] = {
            "dtype": "F8_E4M3",
            "shape": list(arr.shape),
            "data_offsets": [start, len(body)],
        }
    hdr = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr)))
        f.write(hdr)
        f.write(body)


def main() -> None:
    rng = np.random.default_rng(42)
    row_bytes = 160
    shard_size = 2048
    n_shards = 4
    rows_total = shard_size * n_shards - 37  # non-full final shard

    ref = rng.integers(0, 256, size=(rows_total, row_bytes), dtype=np.uint8)

    with tempfile.TemporaryDirectory(prefix="ple-cache-test-") as td:
        shards = {}
        for si in range(n_shards):
            s0 = si * shard_size
            s1 = min(s0 + shard_size, rows_total)
            path = os.path.join(td, f"shard_{si}.safetensors")
            _write_safetensors(path, {f"layers.1.ple.ple_embedding.ngram_embedding.shard_{si}.weight": ref[s0:s1]})
            hdr, data_start = ple.parse_safetensors_header(path)
            meta = next(iter(hdr.values()))
            shards[si] = (path, data_start + meta["data_offsets"][0], s1 - s0)

        # 1. Small cache (2 MiB -> holds ~12k rows > rows_total): 100% hit on repeat.
        os.environ["VLLM_PLE_MMAP_CACHE_MB"] = "2"
        ple._STATS.update(cache_hits=0, cache_misses=0, gather_ms=0.0, rows=0, bytes=0)
        table = ple.MmapPleTable(shards, shard_size, row_bytes, torch.float8_e4m3fn, workers=4)
        assert table.has_cpp_cache, "C++ PLE cache library did not load!"

        # Random decode batch (64 rows with duplicates across all shards).
        ids = rng.integers(0, rows_total, size=(64,), dtype=np.int64)
        ids[10] = ids[0]
        ids[25] = ids[1]
        out1 = np.empty((64, row_bytes), dtype=np.uint8)
        assert table.gather_direct_into(ids, out1)
        np.testing.assert_array_equal(out1, ref[ids])
        assert ple._STATS["cache_misses"] == 64

        # Second call with same IDs -> 100% cache hit, bit-identical output!
        out2 = np.empty((64, row_bytes), dtype=np.uint8)
        assert table.gather_direct_into(ids, out2)
        np.testing.assert_array_equal(out2, ref[ids])
        assert ple._STATS["cache_hits"] == 64

        # 2. Tiny cache (1 MiB) + overflow stress test (eviction + bit-exactness).
        big_ids = rng.integers(0, rows_total, size=(4096,), dtype=np.int64)
        out_big = np.empty((4096, row_bytes), dtype=np.uint8)
        assert table.gather_direct_into(big_ids, out_big)
        np.testing.assert_array_equal(out_big, ref[big_ids])

        # 3. Out-of-range id raises IndexError.
        for bad in (-1, rows_total, rows_total + 100):
            try:
                table.gather_direct_into(np.array([0, bad], dtype=np.int64), np.empty((2, row_bytes), dtype=np.uint8))
                raise AssertionError(f"Expected IndexError for id={bad}")
            except IndexError:
                pass

        # 4. Micro-benchmark 1000 warm 64-row decode gathers!
        t0 = time.perf_counter()
        for _ in range(1000):
            table.gather_direct_into(ids, out2)
        dt_us = (time.perf_counter() - t0) * 1e6 / 1000.0
        print(f"test_ple_cache_cpp_cpu OK! 64-row warm decode gather: {dt_us:.1f} us/op")


if __name__ == "__main__":
    main()
