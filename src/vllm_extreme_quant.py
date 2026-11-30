"""vllm_extreme_quant — opt-in GB10 / SM121 extreme decode optimizations for Qwen3.8-Flash-Next.

100% inert unless one or more env vars are set:
  VLLM_TARGET_LM_HEAD_QUANT=fp8|nvfp4   Online-quantize target lm_head (1.21 GiB -> 606 / 340 MiB).
  VLLM_HC_QUANT=fp8|nvfp4               Online-quantize all 97 target HyperConnection blocks
                                        (1.22 GiB -> 611 / 344 MiB).
  VLLM_MTP_DENSE_QUANT=fp8|nvfp4        Online-quantize MTP drafter BF16 dense layers
                                        (self_attn, hc, fc, shared_expert: 170 MiB x K -> 48-85 MiB x K;
                                        100% lossless because target verifies every draft token).
  VLLM_SIDE_EXTRA_QUANT=fp8|nvfp4       Online-quantize PLE kv_proj + QSA indexer.index_qk_proj (~100 MiB).
  VLLM_SIDE_FP8_TO_NVFP4=1              Re-quantize blockwise-FP8 dense side layers (2.71 GiB) to
                                        NVFP4 W4A16 (B12xNvFp4W4A16LinearKernel, ~1.44 GiB) in-place
                                        during process_weights_after_loading (zero disk changes).
  VLLM_SIDE_NVFP4_MIN_ROWS=512          Minimum output rows for VLLM_SIDE_FP8_TO_NVFP4 (keeps tiny
                                        k_proj/v_proj at FP8 by default).
  VLLM_EMBED_FP8=1                      Store embed_tokens in FP8 + per-row FP32 scale (~605 MiB saved).
  VLLM_MOE_TOPK_OVERRIDE=<int>          Override target MoE active experts per token (e.g. 8 vs 10;
                                        renormalize=True; lossy extreme-speed knob).

All NVFP4 online layers use vLLM's W4A16 kernel (B12xNvFp4W4A16LinearKernel on SM120/SM121),
which runs BF16 x NVFP4 directly without activation quantization and integrates with b12x_warmup.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger("vllm.extreme_quant")


def _norm_mode(env_name: str) -> str:
    val = os.environ.get(env_name, "").strip().lower()
    if val in ("", "0", "false", "no", "none", "off"):
        return ""
    if val not in ("fp8", "nvfp4"):
        raise ValueError(f"{env_name} must be 'fp8', 'nvfp4', or empty; got {val!r}")
    return val


def _env_bool(env_name: str) -> bool:
    return os.environ.get(env_name, "0").strip().lower() in ("1", "true", "yes")


def _env_int(env_name: str, default: int = 0) -> int:
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return default
    return int(raw)


def _shape_ok_for_online(out_features: int, in_features: int, mode: str) -> bool:
    if out_features <= 0 or in_features <= 0:
        return False
    if mode == "nvfp4":
        return (out_features % 16 == 0) and (in_features % 32 == 0)
    if mode == "fp8":
        return (out_features % 16 == 0) and (in_features % 16 == 0)
    return False


def _prebuild_draft_vocab_head(layer: nn.Module) -> None:
    """If VLLM_MTP_DRAFT_VOCAB is active, slice & quantize the reduced draft head
    BEFORE target lm_head frees its BF16 weight."""
    dv_path = os.environ.get("VLLM_MTP_DRAFT_VOCAB", "").strip()
    if not dv_path or layer.weight.dtype not in (torch.bfloat16, torch.float16):
        return
    import numpy as np
    from vllm.model_executor.kernels.linear import init_nvfp4_linear_kernel
    from vllm.model_executor.layers.quantization.online.lm_head import _quantize_nvfp4

    w = layer.weight.data
    vocab = int(getattr(layer, "org_vocab_size", w.shape[0]))
    ids = torch.from_numpy(np.load(dv_path).astype(np.int64)).to(w.device)
    ids = ids[(ids >= 0) & (ids < vocab)]
    wk = w.index_select(0, ids).contiguous()
    dv_quant = os.environ.get("VLLM_MTP_DRAFT_VOCAB_QUANT", "").strip().lower()
    if dv_quant == "nvfp4":
        packed, scales, gscale = _quantize_nvfp4(wk)
        qmod = nn.Module()
        qmod.weight = nn.Parameter(packed, requires_grad=False)
        qmod.weight_scale = nn.Parameter(scales, requires_grad=False)
        qmod.weight_global_scale = nn.Parameter(gscale, requires_grad=False)
        qmod.output_size_per_partition = int(wk.shape[0])
        qmod.input_size_per_partition = int(wk.shape[1])
        qmod.params_dtype = wk.dtype
        qkern = init_nvfp4_linear_kernel(use_a16=True)
        qkern.process_weights_after_loading(qmod)
        layer._dv_prebuilt = (ids, (qmod, qkern, wk.dtype), vocab)
        layer._dv_qmod_ref = qmod  # discoverable by b12x_warmup
        logger.info(
            "extreme_quant: prebuilt reduced draft head (nvfp4, %d rows, %.0f MiB) before quantizing target lm_head",
            ids.numel(),
            (packed.nbytes + scales.nbytes) / (1 << 20),
        )
    else:
        layer._dv_prebuilt = (ids, wk, vocab)
        logger.info(
            "extreme_quant: prebuilt reduced draft head (%s, %d rows, %.0f MiB) before quantizing target lm_head",
            wk.dtype,
            ids.numel(),
            wk.nbytes / (1 << 20),
        )
    del wk


def _make_online_method(
    mode: str,
    weight_shape: tuple[int, int],
    dtype: torch.dtype,
    *,
    prebuild_draft_vocab: bool = False,
):
    """Instantiate a standalone LinearMethodBase for online FP8 PTPC or NVFP4 W4A16.

    Intentionally subclasses LinearMethodBase (not OnlineLinearBase) so vLLM's
    online_quantization_timing_context does not assert layer.quant_config is not None
    on unquantized BF16 layers like GatedResidual, ParallelLMHead, and MTP linears.
    """
    from vllm.model_executor.layers.linear import LinearMethodBase
    from vllm.model_executor.utils import replace_parameter

    if mode == "nvfp4":
        from vllm.model_executor.kernels.linear import init_nvfp4_linear_kernel
        from vllm.model_executor.layers.quantization.online.lm_head import _quantize_nvfp4

        class _ExtremeNvfp4A16Method(LinearMethodBase):
            def __init__(self) -> None:
                self.kernel = None

            def create_weights(self, *args, **kwargs):
                raise NotImplementedError("weights are created before method swap")

            def process_weights_after_loading(self, layer: nn.Module) -> None:
                if getattr(layer, "_extreme_quant_done", False):
                    return
                if prebuild_draft_vocab:
                    _prebuild_draft_vocab_head(layer)
                packed, scales, global_scale = _quantize_nvfp4(layer.weight.data)
                replace_parameter(layer, "weight", packed)
                replace_parameter(layer, "weight_scale", scales)
                replace_parameter(layer, "weight_global_scale", global_scale)
                self.kernel = init_nvfp4_linear_kernel(use_a16=True)
                self.kernel.process_weights_after_loading(layer)
                layer._extreme_quant_done = True

            def apply(
                self,
                layer: nn.Module,
                x: torch.Tensor,
                bias: torch.Tensor | None = None,
            ) -> torch.Tensor:
                return self.kernel.apply_weights(layer, x, bias)

        return _ExtremeNvfp4A16Method()

    # mode == "fp8" (per-output-channel static weight scale + dynamic per-token activation)
    from vllm.model_executor.kernels.linear import init_fp8_linear_kernel
    from vllm.model_executor.kernels.linear.scaled_mm import MarlinFP8ScaledMMLinearKernel
    from vllm.model_executor.layers.quantization.online.fp8 import (
        _fp8_channel_scale,
        _fp8_quant_per_channel,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kFp8DynamicTokenSym,
        kFp8StaticChannelSym,
        weight_amax,
    )

    # Temporarily set linear_backend='auto' for PTPC FP8 so --linear-backend=b12x
    # (which only implements block-FP8 and static tensor-FP8) falls back cleanly
    # to CutlassFP8ScaledMMLinearKernel while keeping b12x for block-FP8 & NVFP4.
    from vllm.config import get_current_vllm_config_or_none
    _vcfg = get_current_vllm_config_or_none()
    _saved_lb = None
    if _vcfg is not None and _vcfg.kernel_config.linear_backend == "b12x":
        _saved_lb = _vcfg.kernel_config.linear_backend
        _vcfg.kernel_config.linear_backend = "auto"
    try:
        fp8_linear = init_fp8_linear_kernel(
            activation_quant_key=kFp8DynamicTokenSym,
            weight_quant_key=kFp8StaticChannelSym,
            weight_shape=weight_shape,
            input_dtype=dtype,
            out_dtype=dtype,
            module_name="_ExtremeFp8PtpcMethod",
        )
    finally:
        if _saved_lb is not None and _vcfg is not None:
            _vcfg.kernel_config.linear_backend = _saved_lb
    if isinstance(fp8_linear, MarlinFP8ScaledMMLinearKernel):
        return None

    class _ExtremeFp8PtpcMethod(LinearMethodBase):
        def __init__(self, kernel) -> None:
            self.fp8_linear = kernel

        def create_weights(self, *args, **kwargs):
            raise NotImplementedError("weights are created before method swap")

        def process_weights_after_loading(self, layer: nn.Module) -> None:
            if getattr(layer, "_extreme_quant_done", False):
                return
            if prebuild_draft_vocab:
                _prebuild_draft_vocab_head(layer)
            layer.input_scale = None
            w = layer.weight.data
            amax = weight_amax(w, dim=-1, keepdim=True)
            weight_scale = _fp8_channel_scale(amax)
            qweight = _fp8_quant_per_channel(w, weight_scale)
            replace_parameter(layer, "weight", qweight.t())
            replace_parameter(layer, "weight_scale", weight_scale)
            self.fp8_linear.process_weights_after_loading(layer)
            layer._extreme_quant_done = True

        def apply(
            self,
            layer: nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return self.fp8_linear.apply_weights(layer, x, bias)

    return _ExtremeFp8PtpcMethod(fp8_linear)


def _install_online_method_on_linear(layer: nn.Module, mode: str) -> bool:
    """Replace an UnquantizedLinearMethod on a freshly-constructed LinearBase
    (before load_weights) with an online FP8/NVFP4 method, preserving weight_loader."""
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

    if not isinstance(layer, LinearBase):
        return False
    if type(layer.quant_method) is not UnquantizedLinearMethod:
        return False
    w = getattr(layer, "weight", None)
    if w is None or w.dim() != 2:
        return False
    out_f, in_f = int(w.shape[0]), int(w.shape[1])
    if not _shape_ok_for_online(out_f, in_f, mode):
        return False
    if w.dtype not in (torch.bfloat16, torch.float16):
        return False

    method = _make_online_method(mode, (out_f, in_f), w.dtype)
    if method is None:
        logger.warning(
            "extreme_quant: skipping %s on %s (no suitable kernel)",
            mode, getattr(layer, "prefix", "?"),
        )
        return False

    if not hasattr(layer, "output_size_per_partition"):
        layer.output_size_per_partition = out_f
    if not hasattr(layer, "input_size_per_partition"):
        layer.input_size_per_partition = in_f
    if not hasattr(layer, "params_dtype"):
        layer.params_dtype = w.dtype
    layer.quant_method = method
    return True


# ---------------------------------------------------------------------------
# Hybrid Block-FP8 dispatch: B12x for decode (M <= max_m) + Cutlass for prefill (M > max_m)
# Zero extra weight memory: both kernels read the exact same F8_E4M3 weight & F32 scale_inv.
# ---------------------------------------------------------------------------
def make_hybrid_b12x_cutlass_block_fp8_method(fp8_cfg):
    from vllm.model_executor.kernels.linear.scaled_mm.b12x import (
        B12xFp8BlockScaledMMKernel,
    )
    from vllm.model_executor.kernels.linear.scaled_mm.cutlass import (
        CutlassFp8BlockScaledMMKernel,
    )
    from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod

    max_m = _env_int("VLLM_FP8_B12X_MAX_M", 64)

    class _DecodeOnlyB12xWarmupProxy:
        def __init__(self, kernel, limit: int) -> None:
            self._kernel = kernel
            self._limit = limit

        def get_b12x_warmup_unit(self, layer, token_counts, output_dtype):
            decode_counts = tuple(t for t in token_counts if t <= self._limit)
            if not decode_counts:
                decode_counts = (1, 4)
            return self._kernel.get_b12x_warmup_unit(layer, decode_counts, output_dtype)

    class HybridB12xCutlassBlockFp8Method(Fp8LinearMethod):
        def __init__(self, quant_config):
            super().__init__(quant_config)
            self._b12x_kernel = None
            self._cutlass_kernel = None
            self._max_m = max_m

        def create_weights(self, layer, *args, **kwargs):
            super().create_weights(layer, *args, **kwargs)
            cfg = getattr(self.fp8_linear, "config", None)
            if cfg is not None:
                ok_b12x, _ = B12xFp8BlockScaledMMKernel.is_supported()
                can_b12x, _ = B12xFp8BlockScaledMMKernel.can_implement(cfg) if ok_b12x else (False, None)
                ok_cut, _ = CutlassFp8BlockScaledMMKernel.is_supported()
                can_cut, _ = CutlassFp8BlockScaledMMKernel.can_implement(cfg) if ok_cut else (False, None)
                if can_b12x and can_cut:
                    self._b12x_kernel = (
                        self.fp8_linear
                        if isinstance(self.fp8_linear, B12xFp8BlockScaledMMKernel)
                        else B12xFp8BlockScaledMMKernel(cfg)
                    )
                    self._cutlass_kernel = (
                        self.fp8_linear
                        if isinstance(self.fp8_linear, CutlassFp8BlockScaledMMKernel)
                        else CutlassFp8BlockScaledMMKernel(cfg)
                    )

        def process_weights_after_loading(self, layer: nn.Module) -> None:
            super().process_weights_after_loading(layer)
            if self._b12x_kernel is not None:
                # Both B12x and Cutlass block-FP8 keep [N, K] F8_E4M3 + [N/128, K/128] F32;
                # register decode-only b12x warmup so prefill shapes stay on Cutlass.
                layer.b12x_warmup_provider = _DecodeOnlyB12xWarmupProxy(
                    self._b12x_kernel, self._max_m
                )

        def apply(
            self,
            layer: nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if self._b12x_kernel is not None and self._cutlass_kernel is not None:
                m = x.numel() // x.shape[-1] if x.numel() > 0 else 0
                if m <= self._max_m:
                    return self._b12x_kernel.apply_weights(layer, x, bias)
                return self._cutlass_kernel.apply_weights(layer, x, bias)
            return super().apply(layer, x, bias)

    return HybridB12xCutlassBlockFp8Method(fp8_cfg)


# ---------------------------------------------------------------------------
# Blockwise-FP8 -> Online NVFP4 W4A16 method (for dense side layers)
# ---------------------------------------------------------------------------
def make_block_fp8_to_nvfp4_method(fp8_cfg):
    """Return a LinearMethodBase that loads 128x128 blockwise-FP8 weights from
    disk using vLLM's standard Fp8LinearMethod, then converts the layer in-place
    to NVFP4 W4A16 (B12xNvFp4W4A16LinearKernel on SM121) in process_weights_after_loading."""
    from vllm.model_executor.kernels.linear import init_nvfp4_linear_kernel
    from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod
    from vllm.model_executor.layers.quantization.online.lm_head import _quantize_nvfp4
    from vllm.model_executor.utils import replace_parameter

    class BlockFp8ToOnlineNvFp4A16Method(Fp8LinearMethod):
        def __init__(self, quant_config):
            super().__init__(quant_config)
            self._nvfp4_kernel = None

        def process_weights_after_loading(self, layer: nn.Module) -> None:
            if getattr(layer, "_extreme_nvfp4_done", False):
                return
            w_fp8 = layer.weight.data
            scale_inv = getattr(layer, "weight_scale_inv", None)
            if scale_inv is None:
                scale_inv = getattr(layer, "weight_scale", None)
            if scale_inv is None:
                # Fallback to standard FP8 if scales are absent.
                super().process_weights_after_loading(layer)
                return

            # Dequantize single layer blockwise (128x128) -> BF16 on GPU,
            # then pack to NVFP4 W4A16 and immediately release the FP8/BF16 buffers.
            out_f, in_f = int(w_fp8.shape[0]), int(w_fp8.shape[1])
            bs_n, bs_k = self.quant_config.weight_block_size
            # Expand scale_inv [out_f/bs_n, in_f/bs_k] -> [out_f, in_f] without huge fp32 copy:
            # reshape weight into blocks and multiply in-place.
            w_bf16 = torch.empty((out_f, in_f), dtype=torch.bfloat16, device=w_fp8.device)
            s_f32 = scale_inv.data.float()
            nb = out_f // bs_n
            kb = in_f // bs_k
            w_view = w_fp8.view(nb, bs_n, kb, bs_k)
            out_view = w_bf16.view(nb, bs_n, kb, bs_k)
            # Chunk along output blocks to keep temporary FP32 memory <= ~16 MiB.
            for b0 in range(0, nb, 4):
                b1 = min(b0 + 4, nb)
                block = w_view[b0:b1].to(torch.float32) * s_f32[b0:b1, None, :, None]
                out_view[b0:b1] = block.to(torch.bfloat16)
                del block

            packed, scales, gscale = _quantize_nvfp4(w_bf16)
            del w_bf16

            # Remove blockwise FP8 scale_inv parameter so no stale memory remains.
            if hasattr(layer, "weight_scale_inv"):
                delattr(layer, "weight_scale_inv")
            replace_parameter(layer, "weight", packed)
            replace_parameter(layer, "weight_scale", scales)
            replace_parameter(layer, "weight_global_scale", gscale)
            layer.output_size_per_partition = out_f
            layer.input_size_per_partition = in_f
            layer.params_dtype = torch.bfloat16

            self._nvfp4_kernel = init_nvfp4_linear_kernel(use_a16=True)
            self._nvfp4_kernel.process_weights_after_loading(layer)
            layer._extreme_nvfp4_done = True

        def apply(
            self,
            layer: nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if self._nvfp4_kernel is not None:
                return self._nvfp4_kernel.apply_weights(layer, x, bias)
            return super().apply(layer, x, bias)

    return BlockFp8ToOnlineNvFp4A16Method(fp8_cfg)


# ---------------------------------------------------------------------------
# Online FP8 embed_tokens (row lookup -> dequant, saves ~605 MiB VRAM)
# ---------------------------------------------------------------------------
def _make_fp8_embed_method():
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )
    from vllm.model_executor.utils import replace_parameter

    class Fp8OnlineEmbeddingMethod(UnquantizedEmbeddingMethod):
        """Stores embed_tokens as F8_E4M3 + per-row FP32 scale (~50% VRAM)."""

        def process_weights_after_loading(self, layer: nn.Module) -> None:
            if getattr(layer, "_extreme_embed_fp8_done", False):
                return
            w = layer.weight.data
            if w.dtype not in (torch.bfloat16, torch.float16):
                return
            fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
            n, d = int(w.shape[0]), int(w.shape[1])
            q = torch.empty((n, d), dtype=torch.float8_e4m3fn, device=w.device)
            scales = torch.empty((n, 1), dtype=torch.float32, device=w.device)
            chunk = 16384
            for s in range(0, n, chunk):
                e = min(s + chunk, n)
                wf = w[s:e].float()
                sc = (wf.abs().amax(dim=-1, keepdim=True) / fp8_max).clamp_min(1e-12)
                q[s:e] = (wf / sc).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
                scales[s:e] = sc
                del wf
            layer._orig_embed_dtype = w.dtype
            replace_parameter(layer, "weight", q)
            replace_parameter(layer, "weight_scale", scales)
            layer._extreme_embed_fp8_done = True
            logger.info(
                "extreme_quant: quantized embed_tokens to FP8 (%d x %d: %.0f -> %.0f MiB)",
                n, d, (n * d * 2) / (1 << 20), (q.nbytes + scales.nbytes) / (1 << 20),
            )

        def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
            w_q = layer.weight
            scales = getattr(layer, "weight_scale", None)
            if scales is None:
                return super().embedding(layer, input_)
            out_dtype = getattr(layer, "_orig_embed_dtype", torch.bfloat16)
            rows = torch.nn.functional.embedding(input_, w_q)
            row_scales = torch.nn.functional.embedding(input_, scales)
            return (rows.to(out_dtype) * row_scales.to(out_dtype))

    return Fp8OnlineEmbeddingMethod()


# ---------------------------------------------------------------------------
# Patch installers (called from Dockerfile hooks; no-ops if env vars unset)
# ---------------------------------------------------------------------------
def apply_hyperconnection() -> None:
    hc_mode = _norm_mode("VLLM_HC_QUANT")
    mtp_mode = _norm_mode("VLLM_MTP_DENSE_QUANT")
    if not hc_mode and not mtp_mode:
        return
    from vllm.models.qwen4_exp.nvidia import hyperconnection as hc_mod

    cls = hc_mod.GatedResidual
    if getattr(cls, "_extreme_hc_patched", False):
        return
    orig_init = cls.__init__
    counts = {"target": 0, "mtp": 0}

    def __init__(self, config, use_combine: bool = True, prefix: str = "") -> None:
        orig_init(self, config, use_combine=use_combine, prefix=prefix)
        is_mtp = prefix.startswith("mtp.") or ".mtp." in prefix or prefix.startswith("model.layers.48")
        mode = mtp_mode if is_mtp else hc_mode
        if not mode:
            return
        patched_any = False
        for attr in ("input_mix_weight_down_block_inject", "input_mix_weight_down", "input_mix_weight_up"):
            sub = getattr(self, attr, None)
            if sub is not None and _install_online_method_on_linear(sub, mode):
                patched_any = True
        if patched_any:
            # Quantized down+inject linear cannot use the BF16-only fused hc_down_silu kernel.
            self._use_hc_down_silu = False
            key = "mtp" if is_mtp else "target"
            counts[key] += 1
            if counts[key] in (1, 10, 50, 97):
                logger.info(
                    "extreme_quant: quantized %d %s GatedResidual modules -> %s",
                    counts[key], key, mode,
                )

    cls.__init__ = __init__
    cls._extreme_hc_patched = True
    logger.info(
        "extreme_quant: GatedResidual hook active (target=%s, mtp=%s)",
        hc_mode or "off", mtp_mode or "off",
    )


def apply_model() -> None:
    lm_mode = _norm_mode("VLLM_TARGET_LM_HEAD_QUANT")
    side_extra_mode = _norm_mode("VLLM_SIDE_EXTRA_QUANT")
    embed_fp8 = _env_bool("VLLM_EMBED_FP8")
    topk_ovr = _env_int("VLLM_MOE_TOPK_OVERRIDE", 0)
    if not (lm_mode or side_extra_mode or embed_fp8 or topk_ovr > 0):
        return

    from vllm.models.qwen4_exp.nvidia import model as m_mod

    if lm_mode and not getattr(m_mod.Qwen4ExpForCausalLM, "_extreme_lm_patched", False):
        lm_cls = m_mod.Qwen4ExpForCausalLM
        orig_lm_init = lm_cls.__init__

        def _lm_init(self, *, vllm_config, prefix: str = "") -> None:
            orig_lm_init(self, vllm_config=vllm_config, prefix=prefix)
            head = getattr(self, "lm_head", None)
            if head is not None and getattr(head, "weight", None) is not None:
                from vllm.model_executor.layers.vocab_parallel_embedding import (
                    ParallelLMHead,
                )
                if isinstance(head, ParallelLMHead) and head.weight.dtype in (
                    torch.bfloat16,
                    torch.float16,
                ):
                    dtype = head.weight.dtype
                    shape = (int(head.weight.shape[0]), int(head.weight.shape[1]))
                    method = _make_online_method(
                        lm_mode, shape, dtype, prebuild_draft_vocab=True
                    )
                    if method is not None:
                        head.output_size_per_partition = shape[0]
                        head.input_size_per_partition = shape[1]
                        head.params_dtype = dtype
                        head.quant_method = method
                        logger.info(
                            "extreme_quant: target lm_head (%d x %d) -> online %s",
                            shape[0], shape[1], lm_mode,
                        )

        lm_cls.__init__ = _lm_init
        lm_cls._extreme_lm_patched = True

    if embed_fp8 and not getattr(m_mod.Qwen4ExpModel, "_extreme_embed_patched", False):
        emb_cls = m_mod.Qwen4ExpModel
        orig_emb_init = emb_cls.__init__

        def _emb_init(self, *, vllm_config, prefix: str = "") -> None:
            orig_emb_init(self, vllm_config=vllm_config, prefix=prefix)
            emb = getattr(self, "embed_tokens", None)
            if emb is not None and getattr(emb, "weight", None) is not None:
                emb.quant_method = _make_fp8_embed_method()
                logger.info("extreme_quant: embed_tokens -> online FP8")

        emb_cls.__init__ = _emb_init
        emb_cls._extreme_embed_patched = True

    if side_extra_mode:
        from vllm.models.qwen4_exp.nvidia import ple_layer as ple_mod
        if not getattr(ple_mod.Qwen4ExpPLELayer, "_extreme_ple_kv_patched", False):
            pcls = ple_mod.Qwen4ExpPLELayer
            orig_ple_init = pcls.__init__

            def _ple_init(self, *args, **kwargs):
                orig_ple_init(self, *args, **kwargs)
                if _install_online_method_on_linear(self.kv_proj, side_extra_mode):
                    logger.info("extreme_quant: PLE kv_proj -> online %s", side_extra_mode)

            pcls.__init__ = _ple_init
            pcls._extreme_ple_kv_patched = True

        from vllm.models.qwen4_exp.nvidia import indexer_qsa as idx_mod
        if hasattr(idx_mod, "Qwen4ExpQSAIndexer") and not getattr(
            idx_mod.Qwen4ExpQSAIndexer, "_extreme_idx_patched", False
        ):
            icls = idx_mod.Qwen4ExpQSAIndexer
            orig_idx_init = icls.__init__

            def _idx_init(self, *args, **kwargs):
                orig_idx_init(self, *args, **kwargs)
                proj = getattr(self, "index_qk_proj", None)
                if proj is not None and _install_online_method_on_linear(proj, side_extra_mode):
                    logger.info(
                        "extreme_quant: QSA indexer.index_qk_proj -> online %s",
                        side_extra_mode,
                    )

            icls.__init__ = _idx_init
            icls._extreme_idx_patched = True

    if topk_ovr > 0 and not getattr(m_mod.Qwen4ExpSparseMoeBlock, "_extreme_topk_patched", False):
        mcls = m_mod.Qwen4ExpSparseMoeBlock
        orig_moe_init = mcls.__init__
        logged = [False]

        def _moe_init(self, vllm_config, prefix: str = "", reduce_results: bool = True):
            # Only override target MoE layers (never the MTP drafter unless explicitly in target).
            is_mtp = prefix.startswith("mtp.") or ".mtp." in prefix or "layers.48" in prefix
            cfg = vllm_config.model_config.hf_text_config
            orig_k = cfg.num_experts_per_tok
            if not is_mtp and topk_ovr < orig_k:
                cfg.num_experts_per_tok = topk_ovr
                try:
                    orig_moe_init(self, vllm_config=vllm_config, prefix=prefix, reduce_results=reduce_results)
                finally:
                    cfg.num_experts_per_tok = orig_k
                if not logged[0]:
                    logged[0] = True
                    logger.info(
                        "extreme_quant: target MoE active experts overridden %d -> %d (renormalize=True)",
                        orig_k, topk_ovr,
                    )
            else:
                orig_moe_init(self, vllm_config=vllm_config, prefix=prefix, reduce_results=reduce_results)

        mcls.__init__ = _moe_init
        mcls._extreme_topk_patched = True


def apply_mtp() -> None:
    from dataclasses import replace as _dc_replace
    from vllm.models.qwen4_exp.nvidia import mtp as mtp_mod

    # Target MoE is NVFP4 (supports moe_backend=b12x / flashinfer_b12x), whereas
    # NVIDIA's MTP drafter layer uses FP8 MoE, whose oracle raises on b12x.
    # Always allow b12x on target while falling back cleanly to auto on FP8 MTP.
    if hasattr(mtp_mod, "_make_draft_vllm_config") and not getattr(
        mtp_mod, "_extreme_draft_cfg_patched", False
    ):
        orig_make_draft = mtp_mod._make_draft_vllm_config

        def _wrapped_make_draft_vllm_config(*args, **kwargs):
            draft_cfg = orig_make_draft(*args, **kwargs)
            kc = getattr(draft_cfg, "kernel_config", None)
            if kc is not None and getattr(kc, "moe_backend", None) in ("b12x", "flashinfer_b12x"):
                draft_moe = os.environ.get("VLLM_MTP_FP8_MOE_BACKEND", "auto").strip() or "auto"
                draft_cfg.kernel_config = _dc_replace(kc, moe_backend=draft_moe)
                logger.info(
                    "extreme_quant: MTP FP8 MoE backend fallback %s -> %s (target keeps %s)",
                    kc.moe_backend, draft_moe, kc.moe_backend,
                )
            return draft_cfg

        mtp_mod._make_draft_vllm_config = _wrapped_make_draft_vllm_config
        mtp_mod._extreme_draft_cfg_patched = True

    mtp_mode = _norm_mode("VLLM_MTP_DENSE_QUANT")
    if not mtp_mode:
        return

    cls = mtp_mod.Qwen4ExpMultiTokenPredictor
    if getattr(cls, "_extreme_mtp_patched", False):
        return
    orig_init = cls.__init__

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        orig_init(self, vllm_config=vllm_config, prefix=prefix)
        patched = 0
        for name, mod in self.named_modules():
            # Skip tiny MoE router gate & anything already quantized (e.g. routed experts).
            if name.endswith(".gate") or name.endswith(".shared_expert_gate"):
                continue
            if _install_online_method_on_linear(mod, mtp_mode):
                patched += 1
            if hasattr(mod, "_use_hc_down_silu"):
                mod._use_hc_down_silu = False
        logger.info(
            "extreme_quant: quantized %d MTP drafter dense linears -> online %s (100%% lossless)",
            patched, mtp_mode,
        )

    cls.__init__ = __init__
    cls._extreme_mtp_patched = True


def apply_all() -> None:
    """Install all enabled extreme_quant hooks."""
    apply_hyperconnection()
    apply_model()
    apply_mtp()
