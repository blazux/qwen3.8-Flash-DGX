"""vllm_ple_mmap — serve the Qwen3.8-Flash-Next N-gram (PLE) table from NVMe via mmap.

Why: the 51B-parameter n-gram table is 47.7 GiB (51.2 GB) in FP8 and vLLM keeps it resident
(GPU, or pinned host RAM with VLLM_PLE_CPU_OFFLOAD). On a DGX Spark / GX10 the
host and the GPU share one 121 GiB pool, so neither fits next to the 78 GiB main
model. But a token only ever touches 16 rows x 160 bytes of that table, so the
table can live on disk and be served through the page cache — exactly what
llama.cpp does with its GGUF mmap.

How: with VLLM_PLE_MMAP=1 this module patches ``Qwen4ExpNGramEmbedding``:
  * ``__init__`` runs the stock constructor with ``Qwen4ExpPLEDeviceEmbedding`` (and
    ``Qwen4ExpPLEPinnedHostEmbedding``) swapped for a tiny placeholder whose lookup
    gathers rows from ``np.memmap`` views of the checkpoint's
    ``model-plefp8-*.safetensors`` shards (zero-copy, page-cache backed);
  * ``load_weights`` drops the 128 shard tensors on the floor, keeps the global FP8
    ``weight_scale`` (the placeholder's ``dequantize`` applies it) and opens the memmaps;
  * ``forward`` keeps the stock n-gram hashing (``compute_ngram_ids``) and routes the
    lookup through a custom op ``vllm::ple_mmap_lookup_ids``: opaque to torch.compile,
    and run eagerly between two segments of vLLM's breakable CUDA graphs (the gather is
    CPU work + a pageable H2D copy, which cannot live inside a capture), writing into a
    static per-layer output buffer so graph replays see the same address.
Nothing else in vLLM changes: the hashing, the short-conv and the dequant are the stock ones.

Fast gather hot path (CPU dedup -> persistent pinned staging buffer -> async H2D ->
GPU-side inverse expansion, plus a no-threadpool fast path for decode-sized
batches), bf16/f16 table support, VLLM_PLE_MMAP_DIR and the periodic stats line
were contributed by @Saren-Arterius (github.com/Saren-Arterius/qwen3.8-Flash-DGX-AutoRound).

Knobs (env):
  VLLM_PLE_MMAP=1            enable
  VLLM_PLE_MMAP_WORKERS=32   gather threads (page faults overlap across threads)
  VLLM_PLE_MMAP_CHUNK=2048   rows per gather task
  VLLM_PLE_MMAP_MADVISE=random  madvise on the shard mmaps: random (default, no readahead) or normal
  VLLM_PLE_MMAP_PROMETHEUS=1 0 = do not register the vllm:ple_mmap_* counters
  VLLM_PLE_MMAP_PREWARM=0    1 = stream the whole table once at load to fill the
                             page cache with whatever memory is free (harmless,
                             evictable; ~10 s at 4.7 GB/s)

Install: the Dockerfile copies this file next to vllm and appends
``_ple_mmap_apply(Qwen4ExpNGramEmbedding)`` to the end of
``vllm/models/qwen4_exp/nvidia/ngram_embedding.py``. See the repo README.
"""

from __future__ import annotations

import ctypes
import glob
import json
import logging
import math
import os
import re
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger("vllm.ple_mmap")

ENV_ENABLE = "VLLM_PLE_MMAP"
_FP8_DTYPES = {
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
}
# 16-bit tables need no weight_scale: the stock _dequantize_embeddings is a
# no-op for non-FP8 rows.
_TABLE_DTYPES = {
    **_FP8_DTYPES,
    "BF16": torch.bfloat16,
    "F16": torch.float16,
}


def enabled() -> bool:
    return os.environ.get(ENV_ENABLE, "0").lower() in ("1", "true", "yes")


def _madvise(mm: np.memmap, kind: str) -> None:
    """Best-effort madvise on the mmap behind a np.memmap (Linux, Python >= 3.8)."""
    try:
        import mmap as _mmap

        flag = {"random": _mmap.MADV_RANDOM, "normal": _mmap.MADV_NORMAL}[kind]
        raw = getattr(mm, "_mmap", None)
        if raw is not None:
            raw.madvise(flag)
            _MADVISED.append(kind)
    except Exception as exc:  # pragma: no cover - platform dependent
        logger.warning("PLE mmap: madvise(%s) failed: %s", kind, exc)


_MADVISED: list[str] = []


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


_PLE_CACHE_LIB: ctypes.CDLL | None = None
_PLE_CACHE_LIB_TRIED = False


def _load_ple_cache_lib() -> ctypes.CDLL | None:
    """Load the compiled C++ compact PLE row-cache library if present."""
    global _PLE_CACHE_LIB, _PLE_CACHE_LIB_TRIED
    if _PLE_CACHE_LIB_TRIED:
        return _PLE_CACHE_LIB
    _PLE_CACHE_LIB_TRIED = True
    candidates = []
    env_path = os.environ.get("VLLM_PLE_MMAP_CACHE_LIB", "").strip()
    if env_path:
        candidates.append(env_path)
    candidates.extend([
        "/opt/llm/ple_cache/_ple_cache.so",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "_ple_cache.so"),
    ])
    for path in candidates:
        if path and os.path.isfile(path):
            try:
                lib = ctypes.CDLL(path)
                lib.ple_cache_create.argtypes = [
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.POINTER(ctypes.c_int64),
                    ctypes.c_int,
                    ctypes.c_int64,
                    ctypes.c_int64,
                    ctypes.c_int,
                    ctypes.c_int64,
                    ctypes.c_int,
                ]
                lib.ple_cache_create.restype = ctypes.c_void_p
                lib.ple_cache_destroy.argtypes = [ctypes.c_void_p]
                lib.ple_cache_destroy.restype = None
                lib.ple_cache_capacity_rows.argtypes = [ctypes.c_void_p]
                lib.ple_cache_capacity_rows.restype = ctypes.c_int64
                lib.ple_cache_capacity_bytes.argtypes = [ctypes.c_void_p]
                lib.ple_cache_capacity_bytes.restype = ctypes.c_int64
                lib.ple_cache_gather_direct.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_int64),
                    ctypes.POINTER(ctypes.c_int64),
                ]
                lib.ple_cache_gather_direct.restype = ctypes.c_int
                _PLE_CACHE_LIB = lib
                logger.info("PLE mmap: loaded native C++ row cache library %s", path)
                return lib
            except Exception as exc:
                logger.warning("PLE mmap: failed to load %s: %s", path, exc)
    return None


# --------------------------------------------------------------------------- #
# safetensors header parsing (no dependency on the safetensors package: we need
# raw file offsets, which its Python API does not expose)
# --------------------------------------------------------------------------- #
def parse_safetensors_header(path: str) -> tuple[dict, int]:
    """Return (header_dict, data_start_offset) of a safetensors file."""
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
    header.pop("__metadata__", None)
    return header, 8 + header_len


class MmapPleTable:
    """Row gather over a table split into ``split_ngram_parts`` shard files.

    ``shards``: {shard_index: (path, absolute_byte_offset, rows)}. Shard ``i``
    holds global rows ``[i*shard_size, i*shard_size + rows)`` (vLLM's
    ``copy_ple_embedding_shard_`` layout).
    """

    def __init__(
        self,
        shards: dict[int, tuple[str, int, int]],
        shard_size: int,
        row_bytes: int,
        torch_dtype: torch.dtype,
        workers: int = 32,
        chunk: int = 2048,
    ) -> None:
        if not shards:
            raise ValueError("no PLE shards")
        self.shard_size = int(shard_size)
        self.row_bytes = int(row_bytes)
        self.torch_dtype = torch_dtype
        self.chunk = max(1, int(chunk))
        self.paths: list[str | None] = [None] * (max(shards) + 1)
        self.mm: list[np.memmap | None] = [None] * (max(shards) + 1)
        self.rows_total = 0
        advise = os.environ.get("VLLM_PLE_MMAP_MADVISE", "random").strip().lower()
        for idx, (path, offset, rows) in shards.items():
            self.paths[idx] = path
            self.mm[idx] = np.memmap(
                path, dtype=np.uint8, mode="r", offset=offset, shape=(rows, row_bytes)
            )
            # Row lookups are 160-byte reads at hashed (random) addresses. Without
            # MADV_RANDOM the kernel's mmap readahead pulls a window of pages around
            # every faulting row and fills the page cache with neighbours that are
            # never used; with it a cold row costs one page. PREWARM reads the file
            # through a separate descriptor, so it is not affected.
            if advise in ("random", "1"):
                _madvise(self.mm[idx], "random")
            self.rows_total += rows
        self.pool = ThreadPoolExecutor(max_workers=max(1, int(workers)))
        self.fast_rows = _env_int("VLLM_PLE_MMAP_FAST_ROWS", 512)
        self._cpp_lib: ctypes.CDLL | None = None
        self._cpp_handle: int | None = None
        self._init_cpp_cache(workers=max(1, int(workers)))

    def _init_cpp_cache(self, workers: int) -> None:
        cache_mb = _env_int("VLLM_PLE_MMAP_CACHE_MB", 0)
        if cache_mb <= 0:
            return
        lib = _load_ple_cache_lib()
        if lib is None:
            logger.warning(
                "PLE mmap: VLLM_PLE_MMAP_CACHE_MB=%d requested but _ple_cache.so not found",
                cache_mb,
            )
            return
        n_shards = len(self.mm)
        ptrs = (ctypes.c_void_p * n_shards)()
        rows = (ctypes.c_int64 * n_shards)()
        for i, mm in enumerate(self.mm):
            if mm is not None:
                ptrs[i] = mm.ctypes.data
                rows[i] = int(mm.shape[0])
            else:
                ptrs[i] = 0
                rows[i] = 0
        handle = lib.ple_cache_create(
            ptrs,
            rows,
            n_shards,
            self.shard_size,
            self.rows_total,
            self.row_bytes,
            int(cache_mb) * (1 << 20),
            workers,
        )
        if handle:
            self._cpp_lib = lib
            self._cpp_handle = int(handle)
            cap_rows = lib.ple_cache_capacity_rows(handle)
            cap_bytes = lib.ple_cache_capacity_bytes(handle)
            logger.info(
                "PLE mmap: compact 4-way row cache active: %d rows (%.1f MiB; ~%.1f GiB page-cache equiv), %d C++ workers",
                cap_rows,
                cap_bytes / (1 << 20),
                (cap_rows * 4096) / (1 << 30),
                workers,
            )

    def __del__(self) -> None:
        handle = getattr(self, "_cpp_handle", None)
        lib = getattr(self, "_cpp_lib", None)
        if handle and lib is not None:
            try:
                lib.ple_cache_destroy(handle)
            except Exception:
                pass
            self._cpp_handle = None

    @property
    def has_cpp_cache(self) -> bool:
        return self._cpp_handle is not None and self._cpp_lib is not None

    def gather_direct_into(self, ids: np.ndarray, out: np.ndarray) -> bool:
        """Gather arbitrary 1D int64 `ids` straight into `out` via the C++ 4-way cache.
        Returns True if handled by the C++ path, False if unavailable."""
        if self._cpp_handle is None or self._cpp_lib is None:
            return False
        import time as _time

        ids_c = np.ascontiguousarray(ids, dtype=np.int64).reshape(-1)
        n = int(ids_c.size)
        if n == 0:
            return True
        hits = ctypes.c_int64(0)
        misses = ctypes.c_int64(0)
        t0 = _time.perf_counter()
        rc = self._cpp_lib.ple_cache_gather_direct(
            self._cpp_handle,
            ids_c.ctypes.data,
            n,
            out.ctypes.data,
            ctypes.byref(hits),
            ctypes.byref(misses),
        )
        dt = _time.perf_counter() - t0
        if rc != 0:
            raise IndexError(
                f"PLE row id out of range in C++ gather (count={n}, rows_total={self.rows_total})"
            )
        _STATS["gather_ms"] += dt * 1e3
        _STATS["rows"] += n
        _STATS["bytes"] += int(misses.value) * self.row_bytes
        _STATS["cache_hits"] += int(hits.value)
        _STATS["cache_misses"] += int(misses.value)
        _prom_add(gather_s=dt, rows=n, bytes=int(misses.value) * self.row_bytes)
        return True

    def _gather_unique_into(self, uniq: np.ndarray, out: np.ndarray) -> None:
        """Gather already-unique, sorted 1D int64 row ids directly into ``out``."""
        if uniq.size == 0:
            return
        if uniq[0] < 0 or uniq[-1] >= self.rows_total:
            raise IndexError(
                f"PLE row id out of range: [{uniq[0]}, {uniq[-1]}] "
                f"for {self.rows_total} rows"
            )
        shard = uniq // self.shard_size
        local = uniq - shard * self.shard_size

        bounds = np.flatnonzero(np.diff(shard)) + 1
        starts = np.concatenate(([0], bounds))
        ends = np.concatenate((bounds, [uniq.size]))
        if uniq.size <= self.fast_rows:
            for s, e in zip(starts.tolist(), ends.tolist()):
                si = int(shard[s])
                mm = self.mm[si]
                if mm is None:
                    raise IndexError(f"PLE shard {si} missing")
                out[s:e] = mm[local[s:e]]
            return

        tasks: list[tuple[int, int, int]] = []
        for s, e in zip(starts.tolist(), ends.tolist()):
            si = int(shard[s])
            for c in range(s, e, self.chunk):
                tasks.append((si, c, min(c + self.chunk, e)))

        def run_one(task: tuple[int, int, int]) -> None:
            si, a, b = task
            mm = self.mm[si]
            if mm is None:
                raise IndexError(f"PLE shard {si} missing")
            # Fancy indexing on a memmap: page faults do the I/O; NumPy releases
            # the GIL for the copy, so tasks overlap across threads.
            out[a:b] = mm[local[a:b]]

        if len(tasks) == 1:
            run_one(tasks[0])
            return

        # Coalesce tiny decode tasks so we submit at most one future per worker
        # thread instead of ~64 1-row futures on a 4-token decode step.
        max_workers = self.pool._max_workers
        if len(tasks) > max_workers and uniq.size <= max_workers * 16:
            groups: list[list[tuple[int, int, int]]] = [[] for _ in range(max_workers)]
            for idx_t, task in enumerate(tasks):
                groups[idx_t % max_workers].append(task)

            def run_group(group: list[tuple[int, int, int]]) -> None:
                for task in group:
                    run_one(task)

            for _ in self.pool.map(run_group, groups):
                pass
        else:
            for _ in self.pool.map(run_one, tasks):
                pass

    def gather_unique_into(self, uniq: np.ndarray, out: np.ndarray) -> None:
        """Gather already-unique, sorted int64 ids directly into ``out`` and record stats."""
        if self.has_cpp_cache:
            self.gather_direct_into(uniq, out)
            return
        import time as _time

        t0 = _time.perf_counter()
        try:
            self._gather_unique_into(uniq, out)
        finally:
            dt = _time.perf_counter() - t0
            n = int(uniq.size)
            _STATS["gather_ms"] += dt * 1e3
            _STATS["rows"] += n
            _STATS["bytes"] += n * self.row_bytes
            _prom_add(gather_s=dt, rows=n, bytes=n * self.row_bytes)

    def gather(self, ids: np.ndarray) -> np.ndarray:
        """ids: int64 [N] global row ids -> uint8 [N, row_bytes] (a fresh array)."""
        import time as _time

        t0 = _time.perf_counter()
        try:
            return self._gather(ids)
        finally:
            dt = _time.perf_counter() - t0
            n = int(np.asarray(ids).size)
            _STATS["gather_ms"] += dt * 1e3
            _STATS["rows"] += n
            _STATS["bytes"] += n * self.row_bytes
            _prom_add(gather_s=dt, rows=n, bytes=n * self.row_bytes)

    def _gather(self, ids: np.ndarray) -> np.ndarray:
        ids = np.ascontiguousarray(ids, dtype=np.int64).reshape(-1)
        if ids.size == 0:
            return np.empty((0, self.row_bytes), dtype=np.uint8)
        if ids.size <= self.fast_rows:
            # Decode-sized batches: thread-pool dispatch costs more than the
            # reads themselves (~50 tasks for ~65 rows). Gather inline instead.
            if ids.min() < 0 or ids.max() >= self.rows_total:
                raise IndexError(
                    f"PLE row id out of range: [{ids.min()}, {ids.max()}] "
                    f"for {self.rows_total} rows"
                )
            shard = ids // self.shard_size
            local = ids - shard * self.shard_size
            out = np.empty((ids.size, self.row_bytes), dtype=np.uint8)
            for si in np.unique(shard):
                mask = shard == si
                out[mask] = self.mm[si][local[mask]]
            return out
        # Dedupe + sort: repeated n-grams are common, and sorted rows improve
        # locality inside a shard.
        uniq, inverse = np.unique(ids, return_inverse=True)
        out = np.empty((uniq.size, self.row_bytes), dtype=np.uint8)
        self._gather_unique_into(uniq, out)
        return out[inverse]

    def prewarm(self) -> None:
        """Stream every shard once so the page cache holds as much as it can."""
        block = 64 << 20
        for path, mm in zip(self.paths, self.mm):
            if path is None or mm is None:
                continue
            start = mm.offset
            end = start + mm.shape[0] * mm.shape[1]
            with open(path, "rb", buffering=0) as f:
                pos = start
                while pos < end:
                    n = f.readinto(bytearray(min(block, end - pos)))  # noqa: F841
                    if not n:
                        break
                    pos += n


# --------------------------------------------------------------------------- #
# Placeholder that stands in for the n-gram embedding
# --------------------------------------------------------------------------- #
class _MmapNgramEmbedding(nn.Module):
    """Duck-types the bits of a vocab embedding the PLE code reads, backed by the mmapped table.
    ``_MmapNgramEmbeddingDevice`` adds what the n-gram module asks of its embedding."""

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.org_vocab_size = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.table: MmapPleTable | None = None
        self._zeros_dtype = torch.bfloat16

    def _pinned_buf(self, rows: int, row_bytes: int) -> torch.Tensor | None:
        """Persistent pinned staging buffer for async H2D (grown as needed)."""
        buf = getattr(self, "_pinned", None)
        if buf is None or buf.shape[0] < rows or buf.shape[1] != row_bytes:
            try:
                cap = max(rows + rows // 2, 4096)
                buf = torch.empty((cap, row_bytes), dtype=torch.uint8, pin_memory=True)
            except RuntimeError:  # no CUDA (CPU tests) or pinning unavailable
                buf = None
            self._pinned = buf
        return buf

    def _pinned_inv_buf(self, count: int) -> torch.Tensor | None:
        """Persistent pinned int32 buffer for async H2D of the inverse index."""
        buf = getattr(self, "_pinned_inv", None)
        if buf is None or buf.numel() < count:
            try:
                cap = max(count + count // 2, 4096)
                buf = torch.empty((cap,), dtype=torch.int32, pin_memory=True)
            except RuntimeError:
                buf = None
            self._pinned_inv = buf
        return buf

    def _pinned_ids_buf(self, count: int) -> torch.Tensor | None:
        """Persistent pinned int64 buffer for async D2H of hashed ngram ids."""
        buf = getattr(self, "_pinned_ids", None)
        if buf is None or buf.numel() < count:
            try:
                cap = max(count + count // 2, 4096)
                buf = torch.empty((cap,), dtype=torch.int64, pin_memory=True)
            except RuntimeError:
                buf = None
            self._pinned_ids = buf
        return buf

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        table = self.table
        if table is None:
            # Weights never loaded (e.g. --load-format dummy): keep the plumbing
            # alive with zeros so kernel tests can run without the 48 GiB table.
            return torch.zeros(
                (*ids.shape, self.embedding_dim),
                dtype=self._zeros_dtype,
                device=ids.device,
            )
        import time as _time

        wait_s = 0.0
        n_ids = ids.numel()
        if ids.device.type == "cuda":
            # Wait for any previous async H2D copy that read _pinned / _pinned_inv.
            prev_ev = getattr(self, "_h2d_done_event", None)
            if prev_ev is not None:
                prev_ev.synchronize()
            ts = _time.perf_counter()
            ids_pinned = self._pinned_ids_buf(n_ids)
            if ids_pinned is not None:
                ids_view = ids_pinned[:n_ids]
                ids_view.copy_(ids.detach().reshape(-1), non_blocking=False)
                wait_s = _time.perf_counter() - ts
                t1 = _time.perf_counter()
                ids_np = ids_view.numpy()
            else:
                torch.cuda.current_stream(ids.device).synchronize()
                wait_s = _time.perf_counter() - ts
                t1 = _time.perf_counter()
                ids_np = ids.detach().to("cpu", non_blocking=False).numpy().reshape(-1)
        else:
            t1 = _time.perf_counter()
            ids_np = ids.detach().numpy().reshape(-1)

        # Direct C++ compact-cache path for decode-sized batches: skip np.unique,
        # inverse H2D copy, and GPU scatter completely (one async H2D copy).
        if table.has_cpp_cache and n_ids <= 1024:
            t2 = _time.perf_counter()
            buf = self._pinned_buf(n_ids, table.row_bytes) if ids.device.type == "cuda" else None
            if buf is not None:
                table.gather_direct_into(ids_np, buf[:n_ids].numpy())
                t3 = _time.perf_counter()
                dev = buf[:n_ids].to(ids.device, non_blocking=True)
                ev = getattr(self, "_h2d_done_event", None)
                if ev is None:
                    ev = torch.cuda.Event()
                    self._h2d_done_event = ev
                ev.record(torch.cuda.current_stream(ids.device))
            else:
                rows = np.empty((n_ids, table.row_bytes), dtype=np.uint8)
                table.gather_direct_into(ids_np, rows)
                t3 = _time.perf_counter()
                dev = torch.from_numpy(rows).to(ids.device)
            out = dev.view(table.torch_dtype)
            t4 = _time.perf_counter()
            _STATS["wait_ms"] += wait_s * 1e3
            _STATS["dedup_ms"] += (t2 - t1) * 1e3
            _STATS["stage_ms"] += (t4 - t3) * 1e3
            _prom_add(gpu_wait_s=wait_s, dedup_s=t2 - t1, stage_s=t4 - t3)
            return out.reshape(*ids.shape, self.embedding_dim)

        # Single dedup on CPU; gather directly into the pinned staging buffer
        # (no second np.unique, no intermediate host array copy).
        uniq, inverse = np.unique(ids_np, return_inverse=True)
        t2 = _time.perf_counter()
        u = int(uniq.size)
        buf = self._pinned_buf(u, table.row_bytes) if ids.device.type == "cuda" else None
        if buf is not None:
            table.gather_unique_into(uniq, buf[:u].numpy())
            t3 = _time.perf_counter()
            dev = buf[:u].to(ids.device, non_blocking=True)
            inv_buf = self._pinned_inv_buf(n_ids)
            if inv_buf is not None:
                inv_view = inv_buf[:n_ids]
                inv_view.numpy()[:] = inverse
                inv = inv_view.to(ids.device, non_blocking=True)
            else:
                inv = torch.from_numpy(inverse.astype(np.int32, copy=False)).to(
                    ids.device, non_blocking=True
                )
            ev = getattr(self, "_h2d_done_event", None)
            if ev is None:
                ev = torch.cuda.Event()
                self._h2d_done_event = ev
            ev.record(torch.cuda.current_stream(ids.device))
        else:
            rows = np.empty((u, table.row_bytes), dtype=np.uint8)
            table.gather_unique_into(uniq, rows)
            t3 = _time.perf_counter()
            dev = torch.from_numpy(rows).to(ids.device)
            inv = torch.from_numpy(inverse.astype(np.int64, copy=False)).to(ids.device)
        out = dev.view(table.torch_dtype)[inv]
        t4 = _time.perf_counter()
        _STATS["wait_ms"] += wait_s * 1e3
        _STATS["dedup_ms"] += (t2 - t1) * 1e3
        _STATS["stage_ms"] += (t4 - t3) * 1e3
        _prom_add(gpu_wait_s=wait_s, dedup_s=t2 - t1, stage_s=t4 - t3)
        return out.reshape(*ids.shape, self.embedding_dim)


# --------------------------------------------------------------------------- #
# Patch
# --------------------------------------------------------------------------- #
def _find_shards(
    model_path: str, layer_idx: int
) -> tuple[dict[int, tuple[str, int, int]], str | None, tuple[str, int, int, str] | None, int | None]:
    """Locate ``layers.<idx>.ple.ple_embedding.ngram_embedding.shard_N.weight``.

    Returns (shards, dtype_str, scale_entry, cols), where scale_entry is
    (path, abs_offset, nbytes, dtype_str) of ``ngram_embedding.weight_scale`` or
    None, and cols is the row width shared by all shards.
    """
    shard_re = re.compile(
        rf"layers\.{layer_idx}\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$"
    )
    scale_re = re.compile(
        rf"layers\.{layer_idx}\.ple\.ple_embedding\.ngram_embedding\.weight_scale$"
    )
    index_path = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
        files = sorted(
            {
                os.path.join(model_path, fn)
                for name, fn in weight_map.items()
                if shard_re.search(name) or scale_re.search(name)
            }
        )
    else:
        files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))

    shards: dict[int, tuple[str, int, int]] = {}
    dtype_str: str | None = None
    scale_entry: tuple[str, int, int, str] | None = None
    cols: int | None = None
    for path in files:
        header, data_start = parse_safetensors_header(path)
        for name, meta in header.items():
            m = shard_re.search(name)
            if m:
                start, end = meta["data_offsets"]
                rows, cols = meta["shape"]
                if dtype_str is None:
                    dtype_str = meta["dtype"]
                elif meta["dtype"] != dtype_str:
                    raise ValueError("PLE shards have mixed dtypes")
                if end - start != rows * cols * _itemsize(dtype_str):
                    raise ValueError(f"PLE shard {name}: size/shape mismatch")
                shards[int(m.group(1))] = (path, data_start + start, rows)
            elif scale_re.search(name):
                start, end = meta["data_offsets"]
                scale_entry = (path, data_start + start, end - start, meta["dtype"])
    return shards, dtype_str, scale_entry, cols


def _itemsize(dtype_str: str) -> int:
    return {
        "F8_E4M3": 1,
        "F8_E5M2": 1,
        "U8": 1,
        "I8": 1,
        "BF16": 2,
        "F16": 2,
        "F32": 4,
    }[dtype_str]


def _read_scale(entry: tuple) -> torch.Tensor:
    path, offset, nbytes, dtype_str = entry
    with open(path, "rb") as f:
        f.seek(offset)
        raw = f.read(nbytes)
    if dtype_str == "F32":
        return torch.tensor(struct.unpack("<f", raw[:4])[0], dtype=torch.float32)
    if dtype_str == "BF16":
        u16 = struct.unpack("<H", raw[:2])[0]
        return torch.tensor(u16 << 16, dtype=torch.int32).view(torch.float32).squeeze()
    if dtype_str == "F16":
        return torch.frombuffer(bytearray(raw[:2]), dtype=torch.float16).clone().squeeze()
    raise ValueError(f"unsupported weight_scale dtype {dtype_str}")


_REGISTRY: dict[str, nn.Module] = {}

# Aggregate stats, logged every VLLM_PLE_MMAP_STATS_SEC seconds (0 = off). op_ms is wall time in the
# lookup op, and the op starts with a blocking device->host copy of the row ids. That copy waits for
# every kernel queued ahead of it on the stream: the n-gram hashing kernel and the layers before the
# PLE layer. So op_ms mixes that GPU compute with
# the lookup's own cost (a prefill window measured 165 ms/op of which 8 ms was the gather). The phases:
#   wait_ms    stream synchronize before the copy: GPU work queued ahead, not PLE cost
#   dedup_ms   copying the ids to the host and np.unique
#   gather_ms  the row reads (page cache or NVMe)
#   stage_ms   pinned-buffer copy, launching the H2D copy and the GPU-side expansion
# op_ms - wait_ms is what the lookup itself costs the step.
_STATS = {"calls": 0, "op_ms": 0.0, "gather_ms": 0.0, "rows": 0, "bytes": 0,
          "wait_ms": 0.0, "dedup_ms": 0.0, "stage_ms": 0.0,
          "cache_hits": 0, "cache_misses": 0}

# The same numbers as monotonic Prometheus counters, so the table's behaviour is
# visible on a dashboard instead of only in the log line below (which is windowed,
# reset every period, and destroyed with the container). Nothing else in this
# recipe exposes how the mmapped table is coping: it is the one component whose
# cost depends on runtime state (page-cache residency) rather than on config, so
# it is exactly the thing worth graphing.
#
# These live in the EngineCore process, not the API server, so they only reach the
# frontend's /metrics when prometheus_client runs in multiprocess mode: the API
# server's MultiProcessCollector then aggregates what every process writes under
# PROMETHEUS_MULTIPROC_DIR. vLLM only turns that on for api_server_count > 1;
# scripts/serve.sh sets it when PROM_MULTIPROC=1 (opt-in). They are created lazily on first use,
# because the env var must be set before the first metric is constructed.
#
# Derived views worth having:
#   (rate(vllm:ple_mmap_op_seconds_total[5m]) - rate(vllm:ple_mmap_gpu_wait_seconds_total[5m]))
#     / rate(vllm:ple_mmap_lookup_ops_total[5m])      host seconds per lookup (the PLE's own cost)
#   rate(vllm:ple_mmap_gpu_wait_seconds_total[5m])
#     / rate(vllm:ple_mmap_lookup_ops_total[5m])      GPU work queued ahead of the lookup, per lookup
#   rate(vllm:ple_mmap_gather_seconds_total[5m])
#     / (rate(vllm:ple_mmap_op_seconds_total[5m]) - rate(vllm:ple_mmap_gpu_wait_seconds_total[5m]))
#                                                     fraction of the lookup's own time spent on disk
#   rate(vllm:ple_mmap_bytes_total[5m])               NVMe read bandwidth from the table
# The disk fraction is the page-cache health signal: it climbs as the cache is squeezed and falls as
# the hot region settles in. Divide by op_seconds alone and it also moves with GPU load, which says
# nothing about the cache.
_PROM: dict[str, object] | None = None
_PROM_TRIED = False


def _prom() -> dict[str, object] | None:
    """Prometheus counters, or None if unavailable. Never raises, tried once."""
    global _PROM, _PROM_TRIED
    if _PROM_TRIED:
        return _PROM
    _PROM_TRIED = True
    if os.environ.get("VLLM_PLE_MMAP_PROMETHEUS", "1").lower() in ("0", "false", "no"):
        return None
    if not os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        # The default. vLLM only enables multiprocess metrics for api_server_count > 1,
        # and exporting these costs vLLM its *_created samples, so it is opt-in: say how
        # to turn it on rather than warn about the expected configuration.
        logger.info(
            "PLE mmap: PROMETHEUS_MULTIPROC_DIR is unset, so the vllm:ple_mmap_* counters "
            "stay in this process and will not appear on /metrics while the engine runs "
            "in its own process. scripts/serve.sh exports them with PROM_MULTIPROC=1."
        )
    try:
        from prometheus_client import Counter, Gauge

        # In multiprocess mode vLLM serves a fresh registry holding only the multiprocess
        # collector, so the default process_*/python_* collectors (process_start_time_seconds
        # among them) are not exported. This gauge gives /metrics a restart marker again:
        # it changes on every engine restart, which is what changes(...[..]) needs.
        start = Gauge(
            "vllm:ple_mmap_engine_start_time_seconds",
            "Start time of the EngineCore process, seconds since the epoch. A restart marker "
            "for PROM_MULTIPROC=1, where process_start_time_seconds is not exported.",
            multiprocess_mode="max",
        )
        try:
            import psutil

            start.set(psutil.Process().create_time())
        except Exception:  # psutil missing or /proc unreadable: time of registration
            import time as _time

            start.set(_time.time())

        _PROM = {
            "ops": Counter(
                "vllm:ple_mmap_lookup_ops_total",
                "PLE mmap lookups (hash + gather + H2D) executed.",
            ),
            "op_s": Counter(
                "vllm:ple_mmap_op_seconds_total",
                "Cumulative seconds in the PLE mmap lookup op, including the GPU wait "
                "(vllm:ple_mmap_gpu_wait_seconds_total).",
            ),
            "gather_s": Counter(
                "vllm:ple_mmap_gather_seconds_total",
                "Cumulative seconds in the PLE mmap row gather (the disk reads).",
            ),
            "rows": Counter(
                "vllm:ple_mmap_rows_total",
                "Rows gathered from the mmapped PLE table.",
            ),
            "bytes": Counter(
                "vllm:ple_mmap_bytes_total",
                "Bytes read from the mmapped PLE table (page cache or NVMe).",
            ),
            "gpu_wait_s": Counter(
                "vllm:ple_mmap_gpu_wait_seconds_total",
                "Cumulative seconds the lookup waited for GPU work queued ahead of it "
                "(not PLE cost; subtract from op_seconds).",
            ),
            "dedup_s": Counter(
                "vllm:ple_mmap_dedup_seconds_total",
                "Cumulative seconds copying row ids to the host and deduplicating them.",
            ),
            "stage_s": Counter(
                "vllm:ple_mmap_stage_seconds_total",
                "Cumulative seconds staging gathered rows for the GPU (pinned copy, H2D launch).",
            ),
        }
        logger.info("PLE mmap: Prometheus counters registered")
    except Exception as exc:  # pragma: no cover - metrics must never break serving
        logger.warning("PLE mmap: Prometheus counters unavailable: %s", exc)
        _PROM = None
    return _PROM


def _prom_add(**kw: float) -> None:
    """Best-effort counter increment; a metrics failure must not fail a request."""
    p = _prom()
    if not p:
        return
    try:
        for key, value in kw.items():
            p[key].inc(value)  # type: ignore[attr-defined]
    except Exception:  # pragma: no cover
        pass
_STATS_LAST = [0.0]
_STATS_SEC = _env_int("VLLM_PLE_MMAP_STATS_SEC", 30)


def _stats_log() -> None:
    import time as _time

    now = _time.monotonic()
    if _STATS_SEC <= 0 or now - _STATS_LAST[0] < _STATS_SEC:
        return
    elapsed = now - _STATS_LAST[0] if _STATS_LAST[0] else float(_STATS_SEC)
    _STATS_LAST[0] = now
    s = _STATS
    if not s["calls"]:
        return
    # The prefix up to "MiB read" is unchanged, for anything that already parses it.
    n = s["calls"]
    cache_tot = s["cache_hits"] + s["cache_misses"]
    cache_str = (
        f", cache {100.0 * s['cache_hits'] / cache_tot:.1f}% ({s['cache_hits']}/{cache_tot})"
        if cache_tot > 0
        else ""
    )
    logger.info(
        "PLE mmap stats (last %.0fs): %d ops, op %.0f ms total (%.2f ms/op), "
        "gather %.0f ms total (%.2f ms/op), %d rows, %.1f MiB read, "
        "gpu-wait %.2f ms/op, host %.2f ms/op (dedup %.2f, gather %.2f, stage %.2f)%s",
        elapsed, n, s["op_ms"], s["op_ms"] / n,
        s["gather_ms"], s["gather_ms"] / n,
        s["rows"], s["bytes"] / 2**20,
        s["wait_ms"] / n, max(0.0, s["op_ms"] - s["wait_ms"]) / n,
        s["dedup_ms"] / n, s["gather_ms"] / n, s["stage_ms"] / n,
        cache_str,
    )
    s.update(calls=0, op_ms=0.0, gather_ms=0.0, rows=0, bytes=0,
             wait_ms=0.0, dedup_ms=0.0, stage_ms=0.0, cache_hits=0, cache_misses=0)


_OP_NAME_IDS = "ple_mmap_lookup_ids"


def _lookup_ids_impl(ngram_ids: torch.Tensor, output: torch.Tensor, layer_name: str) -> None:
    """Gather rows for already-hashed ids; output is (N, ngram_heads * head_dim)."""
    import time as _time

    t0 = _time.perf_counter()
    layer = _REGISTRY[layer_name]
    rows = layer.ngram_embedding(ngram_ids)  # (N, heads, head_dim), table dtype (or zeros)
    output.copy_(rows.reshape(rows.shape[0], -1).to(output.dtype))
    dt = _time.perf_counter() - t0
    _STATS["calls"] += 1
    _STATS["op_ms"] += dt * 1e3
    _prom_add(ops=1, op_s=dt)
    _stats_log()


def _lookup_ids_fake(ngram_ids: torch.Tensor, output: torch.Tensor, layer_name: str) -> None:
    return


def _register_op() -> None:
    if hasattr(torch.ops.vllm, _OP_NAME_IDS):
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name=_OP_NAME_IDS,
        op_func=_lookup_ids_impl,
        mutates_args=["output"],
        fake_impl=_lookup_ids_fake,
    )


def _setup_table(self) -> None:
    if self.ngram_embedding.table is not None:
        return
    # VLLM_PLE_MMAP_DIR: serve the table from a different directory than the
    # checkpoint (e.g. an FP8 copy of the table on local NVMe).
    model_path = os.environ.get("VLLM_PLE_MMAP_DIR") or self._ple_mmap_model_path
    if not model_path or not os.path.isdir(model_path):
        raise RuntimeError(
            f"PLE mmap: table path {model_path!r} is not a local directory; "
            "point --model at the downloaded snapshot or set VLLM_PLE_MMAP_DIR"
        )
    m = re.search(r"layers\.(\d+)\.", self._ple_mmap_prefix)
    if not m:
        raise RuntimeError(f"PLE mmap: cannot find layer index in {self._ple_mmap_prefix!r}")
    layer_idx = int(m.group(1))
    shards, dtype_str, scale_entry, cols = _find_shards(model_path, layer_idx)
    if not shards:
        raise RuntimeError(f"PLE mmap: no shard tensors for layer {layer_idx} under {model_path}")
    if cols != self.head_dim:
        raise RuntimeError(f"PLE mmap: shard width {cols} != head_dim {self.head_dim}")
    if dtype_str not in _TABLE_DTYPES:
        raise RuntimeError(f"PLE mmap: unsupported shard dtype {dtype_str}")
    if dtype_str in _FP8_DTYPES and not hasattr(self, "_offload_weight_scale"):
        if scale_entry is None:
            raise RuntimeError("PLE mmap: FP8 shards without ngram_embedding.weight_scale")
        self.register_buffer(
            "_offload_weight_scale",
            _read_scale(scale_entry).to(torch.accelerator.current_accelerator()),
            persistent=False,
        )
    parts = int(self.split_ngram_parts)
    vocab = int(self.ngram_embedding.org_vocab_size)
    shard_size = math.ceil(vocab / parts)
    for idx, (_p, _o, rows) in shards.items():
        expected = max(0, min(shard_size, vocab - idx * shard_size))
        if rows != expected:
            raise RuntimeError(
                f"PLE mmap: shard {idx} has {rows} rows, expected {expected}"
            )
    table = MmapPleTable(
        shards, shard_size, cols * _itemsize(dtype_str), _TABLE_DTYPES[dtype_str],
        workers=_env_int("VLLM_PLE_MMAP_WORKERS", 32),
        chunk=_env_int("VLLM_PLE_MMAP_CHUNK", 2048),
    )
    if _env_int("VLLM_PLE_MMAP_PREWARM", 0):
        logger.info("PLE mmap: prewarming page cache (%.1f GiB)...", table.rows_total * table.row_bytes / 2**30)
        table.prewarm()
    self.ngram_embedding.table = table
    logger.info(
        "PLE mmap: layer %d, %d shards, %d rows x %d B (%.1f GiB on disk), dtype %s, %d workers",
        layer_idx, len(shards), table.rows_total, table.row_bytes,
        table.rows_total * table.row_bytes / 2**30, dtype_str, table.pool._max_workers,
    )


def apply(cls: type) -> None:
    """Patch ``Qwen4ExpNGramEmbedding`` (pass the class) when VLLM_PLE_MMAP is enabled."""
    if not enabled():
        return
    if getattr(cls, "_ple_mmap_patched", False):
        return
    _install(cls)


def _prefetch_enabled() -> bool:
    return os.environ.get("VLLM_PLE_MMAP_PREFETCH", "1").lower() not in ("0", "false", "no")


class _MmapNgramEmbeddingDevice(_MmapNgramEmbedding):
    """Placeholder the n-gram module talks to: it asks the embedding itself to
    dequantize, log its ``weight`` and answer ``supports_prefetch``."""

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        super().__init__(num_embeddings, embedding_dim)
        self.supports_prefetch = _prefetch_enabled()
        # Only read by the init log line (dtype / device / is_pinned); never used for lookup.
        self.weight = torch.zeros((1, 1), dtype=torch.uint8)
        self.weight_scale: torch.Tensor | None = None
        self._prefetch_stream: torch.cuda.Stream | None = None
        self._prefetch_exec: ThreadPoolExecutor | None = None
        self._pending_prefetch = None
        self._h2d_done_event: torch.cuda.Event | None = None

    def _ensure_prefetch_runtime(self, device: torch.device, max_ids: int, row_bytes: int) -> None:
        if self._prefetch_stream is None:
            self._prefetch_stream = torch.cuda.Stream(device=device)
        if self._prefetch_exec is None:
            self._prefetch_exec = ThreadPoolExecutor(max_workers=1)
        # Pre-allocate pinned buffers on the main thread so the background
        # gather never calls torch.empty(pin_memory=True) concurrently.
        self._pinned_ids_buf(max_ids)
        self._pinned_inv_buf(max_ids)
        self._pinned_buf(max_ids, row_bytes)

    def start_async_prefetch(self, ngram_ids: torch.Tensor) -> None:
        """Launch D2H of hashed ids on a side CUDA stream and overlap CPU/NVMe
        mmap gather with Layer 0's GPU execution."""
        table = self.table
        if table is None or ngram_ids.device.type != "cuda":
            self._pending_prefetch = ("sync", ngram_ids)
            return
        # Drain any stale prefetch if a prior step aborted before finalize.
        if self._pending_prefetch is not None:
            stale = self._pending_prefetch
            self._pending_prefetch = None
            if stale[0] == "async":
                try:
                    stale[1].result()
                except Exception:
                    pass
        import time as _time

        t_start = _time.perf_counter()
        n_ids = int(ngram_ids.numel())
        self._ensure_prefetch_runtime(ngram_ids.device, n_ids, table.row_bytes)
        ids_buf = self._pinned_ids_buf(n_ids)
        rows_buf = self._pinned_buf(n_ids, table.row_bytes)
        inv_buf = self._pinned_inv_buf(n_ids)
        if ids_buf is None or rows_buf is None or inv_buf is None:
            self._pending_prefetch = ("sync", ngram_ids)
            return

        cur_stream = torch.cuda.current_stream(ngram_ids.device)
        ev_ids = torch.cuda.Event()
        ev_ids.record(cur_stream)
        ids_view = ids_buf[:n_ids]
        with torch.cuda.stream(self._prefetch_stream):
            self._prefetch_stream.wait_event(ev_ids)
            ids_view.copy_(ngram_ids.detach().reshape(-1), non_blocking=True)
            ev_d2h = torch.cuda.Event()
            ev_d2h.record(self._prefetch_stream)

        prev_h2d_ev = self._h2d_done_event

        use_direct = table.has_cpp_cache and n_ids <= 1024

        def _bg_gather() -> tuple[int, int, float, float, bool]:
            # Wait only for compute_ngram_ids + D2H copy (not for Layer 0!).
            ts = _time.perf_counter()
            ev_d2h.synchronize()
            if prev_h2d_ev is not None:
                prev_h2d_ev.synchronize()
            wait_s = _time.perf_counter() - ts
            if use_direct:
                table.gather_direct_into(ids_view.numpy(), rows_buf[:n_ids].numpy())
                return n_ids, n_ids, wait_s, 0.0, True
            t1 = _time.perf_counter()
            uniq, inverse = np.unique(ids_view.numpy(), return_inverse=True)
            dedup_s = _time.perf_counter() - t1
            u = int(uniq.size)
            table.gather_unique_into(uniq, rows_buf[:u].numpy())
            inv_buf[:n_ids].numpy()[:] = inverse
            return u, n_ids, wait_s, dedup_s, False

        fut = self._prefetch_exec.submit(_bg_gather)
        self._pending_prefetch = ("async", fut, rows_buf, inv_buf, ngram_ids.shape, t_start)

    def finalize_async_prefetch(self, output: torch.Tensor) -> bool:
        """Join the background gather and stage rows + inv to GPU.
        Returns True if a pending prefetch was consumed, False otherwise."""
        pending = self._pending_prefetch
        if pending is None:
            return False
        self._pending_prefetch = None
        if pending[0] == "sync":
            rows = self.forward(pending[1])
            output.copy_(rows.reshape(rows.shape[0], -1).to(output.dtype))
            return True

        import time as _time

        _, fut, rows_buf, inv_buf, ids_shape, t_start = pending
        table = self.table
        if table is None:
            output.zero_()
            return True
        u, n_ids, wait_s, dedup_s, is_direct = fut.result()
        t3 = _time.perf_counter()
        if is_direct:
            dev = rows_buf[:n_ids].to(output.device, non_blocking=True)
            ev = self._h2d_done_event
            if ev is None:
                ev = torch.cuda.Event()
                self._h2d_done_event = ev
            ev.record(torch.cuda.current_stream(output.device))
            expanded = dev.view(table.torch_dtype).reshape(*ids_shape, self.embedding_dim)
            output.copy_(expanded.reshape(output.shape[0], -1).to(output.dtype))
        else:
            dev = rows_buf[:u].to(output.device, non_blocking=True)
            inv = inv_buf[:n_ids].to(output.device, non_blocking=True)
            ev = self._h2d_done_event
            if ev is None:
                ev = torch.cuda.Event()
                self._h2d_done_event = ev
            ev.record(torch.cuda.current_stream(output.device))
            expanded = dev.view(table.torch_dtype)[inv].reshape(*ids_shape, self.embedding_dim)
            output.copy_(expanded.reshape(output.shape[0], -1).to(output.dtype))
        stage_s = _time.perf_counter() - t3
        op_s = _time.perf_counter() - t_start
        _STATS["wait_ms"] += wait_s * 1e3
        _STATS["dedup_ms"] += dedup_s * 1e3
        _STATS["stage_ms"] += stage_s * 1e3
        _STATS["calls"] += 1
        _STATS["op_ms"] += op_s * 1e3
        _prom_add(gpu_wait_s=wait_s, dedup_s=dedup_s, stage_s=stage_s, ops=1, op_s=op_s)
        _stats_log()
        return True

    def start_prefetch(self, ngram_ids: torch.Tensor) -> None:
        self.start_async_prefetch(ngram_ids)

    def dequantize(self, embeddings: torch.Tensor, output_dtype: torch.dtype) -> torch.Tensor:
        table = self.table
        if table is not None and table.torch_dtype in _FP8_DTYPES.values():
            scale = self.weight_scale
            if scale is None:
                raise RuntimeError("PLE mmap: FP8 table without ngram_embedding.weight_scale")
            return embeddings.to(output_dtype) * scale.to(device=embeddings.device, dtype=output_dtype)
        return embeddings.to(output_dtype)


def _install(cls: type) -> None:
    """``vllm/models/qwen4_exp/nvidia/ngram_embedding.py``.

    Hashing moved to a Triton kernel (``ops/ple.py``) reached through
    ``compute_ngram_ids``; the lookup goes through ``Qwen4ExpPLEDeviceEmbedding``
    (resident) or ``Qwen4ExpPLEPinnedHostEmbedding`` (engram cpu_offload), both
    built inside ``__init__``. We swap them for the mmap placeholder for the
    duration of ``__init__``, keep the stock hashing, and route the lookup through
    the ``ple_mmap_lookup_ids`` op so it stays outside CUDA graphs and opaque to
    torch.compile.
    """
    mod = sys.modules[cls.__module__]
    orig_init = cls.__init__
    orig_load_weights = cls.load_weights
    embed_attrs = [
        a for a in ("Qwen4ExpPLEDeviceEmbedding", "Qwen4ExpPLEPinnedHostEmbedding")
        if hasattr(mod, a)
    ]
    if "Qwen4ExpPLEDeviceEmbedding" not in embed_attrs:
        raise RuntimeError(f"PLE mmap: {mod.__name__} has no Qwen4ExpPLEDeviceEmbedding; layout not recognised")

    def __init__(self, config, embedding_dim, ple_dense_layer_id, max_total_tokens, *,
                 data_parallel_rank, prefix, quant_config=None, params_dtype=None,
                 use_sequence_parallel=False):
        real = {a: getattr(mod, a) for a in embed_attrs}
        for a in embed_attrs:
            setattr(mod, a, lambda n, d, **_kw: _MmapNgramEmbeddingDevice(n, d))
        try:
            orig_init(self, config, embedding_dim, ple_dense_layer_id, max_total_tokens,
                      data_parallel_rank=data_parallel_rank, prefix=prefix,
                      quant_config=None, params_dtype=params_dtype,
                      use_sequence_parallel=use_sequence_parallel)
        finally:
            for a, real_cls in real.items():
                setattr(mod, a, real_cls)
        self._ple_mmap_prefix = prefix
        self._ple_mmap_max_tokens = int(max_total_tokens or 0)
        _REGISTRY[prefix] = self
        self._ple_mmap_model_path = None
        try:
            from vllm.config import get_current_vllm_config
            self._ple_mmap_model_path = get_current_vllm_config().model_config.model
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("PLE mmap: cannot read model path from vllm config: %s", exc)
        if params_dtype is not None:
            self.ngram_embedding._zeros_dtype = params_dtype
        logger.info(
            "PLE mmap: %s -> placeholder embedding (%d rows x %d), table will be mmapped",
            prefix, self.ngram_embedding.org_vocab_size, self.head_dim,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        rest: list[tuple[str, torch.Tensor]] = []
        dev = torch.accelerator.current_accelerator()
        for name, w in weights:
            if name.startswith("ngram_embedding.shard_") and name.endswith(".weight"):
                loaded.add(name)  # served from disk, never materialised
                continue
            if name == "ngram_embedding.weight_scale":
                scale = w.detach().to(device=dev)
                self.register_buffer("_offload_weight_scale", scale, persistent=False)
                self.ngram_embedding.weight_scale = scale
                loaded.add(name)
                continue
            rest.append((name, w))
        loaded.update(orig_load_weights(self, rest))
        self._setup_table()
        if getattr(self.ngram_embedding, "weight_scale", None) is None and hasattr(self, "_offload_weight_scale"):
            self.ngram_embedding.weight_scale = self._offload_weight_scale
        return loaded

    def _out_buffer(self, rows: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        """Static output rows: v0.30 runs piecewise CUDA graphs as *breakable* captures
        (no torch.compile, no FX splitting). An op that runs eagerly between two graph
        segments must write into a buffer whose address is the same on every replay, so
        the lookup output lives in one persistent tensor per layer, sliced per batch."""
        buf = getattr(self, "_ple_mmap_buf", None)
        if buf is None or buf.shape[0] < rows or buf.dtype != dtype or buf.device != device:
            cap = max(rows, int(getattr(self, "_ple_mmap_max_tokens", 0) or 0))
            buf = torch.empty((cap, self.embedding_dim), dtype=dtype, device=device)
            self._ple_mmap_buf = buf
        return buf[:rows]

    def start_prefetch(self, input_ids, query_start_loc, ngram_context):
        embedding = self.ngram_embedding
        if not getattr(embedding, "supports_prefetch", False):
            return
        n_tok = int(input_ids.numel())
        prefetch_ids = getattr(self, "_prefetch_ids", None)
        if prefetch_ids is None or prefetch_ids.shape[0] < n_tok or prefetch_ids.device != input_ids.device:
            cap = max(n_tok, int(getattr(self, "_ple_mmap_max_tokens", 0) or 0))
            prefetch_ids = torch.empty((cap, self.ngram_heads), dtype=torch.long, device=input_ids.device)
            self._prefetch_ids = prefetch_ids
        ngram_ids = self.compute_ngram_ids(
            input_ids,
            query_start_loc,
            ngram_context,
            output=prefetch_ids[:n_tok],
        )
        prefix = self._ple_mmap_prefix
        capture = _breakable_capture()
        if capture is not None:
            ids_ref = _weak_capture_arg(ngram_ids)
            capture.add_eager(lambda: _eager_prefetch_start(prefix, ids_ref))
        else:
            embedding.start_async_prefetch(ngram_ids)

    def forward(self, hidden_states, input_ids, query_start_loc, ngram_context):
        table = self.ngram_embedding.table
        dtype = table.torch_dtype if table is not None else self.ngram_embedding._zeros_dtype
        n_tok = int(input_ids.reshape(-1).shape[0])
        output = self._out_buffer(n_tok, dtype, input_ids.device)
        prefix = self._ple_mmap_prefix
        capture = _breakable_capture()
        if getattr(self.ngram_embedding, "supports_prefetch", False):
            if capture is not None:
                out_ref = _weak_capture_arg(output)
                capture.add_eager(lambda: _eager_prefetch_finalize(prefix, out_ref))
            else:
                if not self.ngram_embedding.finalize_async_prefetch(output):
                    # Direct forward() without a prior start_prefetch(): fall back synchronously.
                    ngram_ids = self.compute_ngram_ids(input_ids, query_start_loc, ngram_context)
                    getattr(torch.ops.vllm, _OP_NAME_IDS)(ngram_ids, output, prefix)
        else:
            ngram_ids = self.compute_ngram_ids(input_ids, query_start_loc, ngram_context)
            op = getattr(torch.ops.vllm, _OP_NAME_IDS)
            if capture is not None:
                # Inside a breakable capture: end the graph segment, run the gather eagerly,
                # record it for replay, resume capture (what vLLM's attention ops do through
                # @eager_break_during_capture; done by hand so it works whichever way the
                # runner enabled breakable graphs, and never inside a FULL capture).
                ids_ref, out_ref = _weak_capture_arg(ngram_ids), _weak_capture_arg(output)
                capture.add_eager(lambda: _eager_lookup(op, ids_ref, out_ref, prefix))
            else:
                op(ngram_ids, output, prefix)
        if self.use_sequence_parallel:
            # Each mmap table contains the full vocabulary on every rank, so
            # shard token rows without reducing replicated contributions.
            return mod.sp_shard(output)
        return output

    _register_op()
    cls.__init__ = __init__
    cls.load_weights = load_weights
    cls.start_prefetch = start_prefetch
    cls.forward = forward
    cls._out_buffer = _out_buffer
    cls._setup_table = _setup_table
    cls._ple_mmap_patched = True
    logger.info(
        "PLE mmap patch applied to %s.%s (async_prefetch=%s)",
        cls.__module__,
        cls.__name__,
        _prefetch_enabled(),
    )


def _eager_prefetch_start(prefix: str, ngram_ids: torch.Tensor) -> None:
    """Eager break inside start_prefetch: no-op during capture, kicks off async
    D2H + background mmap gather on replay."""
    if _inside_capture_context():
        return
    _REGISTRY[prefix].ngram_embedding.start_async_prefetch(ngram_ids)


def _eager_prefetch_finalize(prefix: str, output: torch.Tensor) -> None:
    """Eager break inside forward: zero-fill during capture, join background
    gather + async H2D on replay."""
    if _inside_capture_context():
        output.zero_()
        return
    if not _REGISTRY[prefix].ngram_embedding.finalize_async_prefetch(output):
        output.zero_()


def _eager_lookup(op, ngram_ids, output, prefix) -> None:
    """The eager segment. At capture time the kernels queued before us (the n-gram hashing
    among them) were recorded, not run, so ``ngram_ids`` holds whatever the pool had: no real
    gather then, just a defined output. At replay the segments run in order and the ids are
    real."""
    if _inside_capture_context():
        output.zero_()
        return
    op(ngram_ids, output, prefix)


def _inside_capture_context() -> bool:
    """True while a breakable capture context is open, capturing or paused. ``add_eager``
    pauses the capture around the eager call, so the *capturing* flag is off exactly when
    this runs at capture time; the context object itself is what tells capture from replay."""
    try:
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    except Exception:
        return False
    return BreakableCUDAGraphCapture.current() is not None


def _breakable_capture():
    """The active breakable CUDA-graph capture, if we are inside one and it is capturing."""
    try:
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    except Exception:  # pragma: no cover - defensive
        return None
    capture = BreakableCUDAGraphCapture.current()
    if capture is None or not getattr(capture, "_capturing", False):
        return None
    try:
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context, is_forward_context_available
        if is_forward_context_available() and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL:
            return None
    except Exception:  # pragma: no cover - defensive
        pass
    return capture


def _weak_capture_arg(arg):
    try:
        from vllm.compilation.breakable_cudagraph import _weak_ref_capture_arg
        return _weak_ref_capture_arg(arg)
    except Exception:  # pragma: no cover - defensive
        return arg
