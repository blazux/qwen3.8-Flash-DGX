"""vllm_fp8_hybrid_modelopt — NVFP4 experts (ModelOpt) + blockwise-fp8 side layers.

The RadixArk checkpoint quantizes only the routed experts (NVFP4, ModelOpt) and
leaves the dense side layers (GDN in/out proj, QSA q/k/v/o, shared experts,
~15 GiB) in bf16. Those layers are read in full on every decoded token, so they
dominate decode bandwidth. This shim lets us store them as blockwise FP8-e4m3
(DeepSeek layout: fp8 ``weight`` + fp32 ``weight_scale_inv``, 128x128 blocks —
produced by the fork's ``tools/fp8_convert.py``) while keeping the NVFP4 MoE
path untouched.

Enabled by VLLM_FP8_HYBRID=1 (no-op otherwise). It patches
``ModelOptNvFp4Config``:
  * ``apply_vllm_mapper`` (called once with the model's hf->vllm name mapper):
    scans the checkpoint's safetensors metadata for F8_E4M3 ``.weight`` tensors
    that have a ``.weight_scale_inv`` sibling, and records their vLLM-side names;
  * ``get_quant_method``: for a LinearBase whose (possibly fused) sub-layers are
    all in that set, returns vLLM's generic blockwise ``Fp8Config`` method
    instead of the excluded/unquantized bf16 path.

Direct port of @Saren-Arterius's ``vllm_fp8_hybrid.py`` (AutoGPTQConfig) to the
ModelOpt NVFP4 config class.
"""
import logging
import os

logger = logging.getLogger("vllm.fp8_hybrid_modelopt")
_SENTINEL = "_fp8_hybrid_patched"


def _enabled() -> bool:
    return os.environ.get("VLLM_FP8_HYBRID", "0").lower() in ("1", "true", "yes")


def apply() -> None:
    """Patch every ModelOpt config class a checkpoint of this family can resolve to:
    ``ModelOptNvFp4Config`` (quant_algo NVFP4: RadixArk, Inferact) and
    ``ModelOptMixedPrecisionConfig`` (quant_algo MIXED_PRECISION: NVIDIA's own checkpoint,
    whose exclude list would otherwise send the fp8-converted side layers to the bf16 path)."""
    if not _enabled():
        return
    from vllm.model_executor.layers.quantization import modelopt as m

    for cfg_cls in (m.ModelOptNvFp4Config, getattr(m, "ModelOptMixedPrecisionConfig", None)):
        if cfg_cls is not None and not getattr(cfg_cls, _SENTINEL, False):
            _patch(cfg_cls)


def _patch(cfg_cls) -> None:
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.transformers_utils.config import get_safetensors_params_metadata

    orig_mapper = cfg_cls.apply_vllm_mapper
    orig_gqm = cfg_cls.get_quant_method

    def _scan_fp8_layers(self) -> set:
        try:
            from vllm.config import get_current_vllm_config
            model = get_current_vllm_config().model_config.model
            md = get_safetensors_params_metadata(model)
        except Exception as exc:  # pragma: no cover
            logger.warning("fp8 hybrid: cannot read safetensors metadata: %s", exc)
            return set()
        layers = {
            name[: -len(".weight")]
            for name, info in md.items()
            if name.endswith(".weight")
            and info.get("dtype") == "F8_E4M3"
            and name[: -len(".weight")] + ".weight_scale_inv" in md
        }
        return layers

    def apply_vllm_mapper(self, hf_to_vllm_mapper):
        orig_mapper(self, hf_to_vllm_mapper)
        hf_layers = _scan_fp8_layers(self)
        self.fp8_layers = set(hf_to_vllm_mapper.apply_list(list(hf_layers))) if hf_layers else set()
        if self.fp8_layers:
            logger.info("fp8 hybrid (modelopt): %d blockwise-fp8 layers detected", len(self.fp8_layers))

    def _norm(name: str) -> str:
        """Compare on the part after 'layers.' so 'model.layers.3.x' == 'language_model.model.layers.3.x'."""
        i = name.find("layers.")
        return name[i:] if i >= 0 else name

    def _is_fp8_layer(self, prefix: str) -> bool:
        fp8_layers = getattr(self, "fp8_layers", None)
        if fp8_layers is None:
            fp8_layers = _scan_fp8_layers(self)
            self.fp8_layers = fp8_layers
        if not fp8_layers:
            return False
        norm_set = getattr(self, "_fp8_norm", None)
        if norm_set is None:
            norm_set = {_norm(l) for l in fp8_layers}
            self._fp8_norm = norm_set
        head, _, proj = prefix.rpartition(".")
        fused = (self.packed_modules_mapping or {}).get(proj)
        names = [f"{head}.{p}" for p in fused] if fused and head else [prefix]
        hit = all(_norm(n) in norm_set for n in names)
        if any(k in prefix for k in ("qkv_proj", "in_proj", "o_proj", "out_proj", "shared_expert")):
            stats = self.__dict__.setdefault("_fp8_stats", {"fp8": 0, "other": 0})
            stats["fp8" if hit else "other"] += 1
            if not hit and "layers.0." in prefix:
                logger.info("fp8 hybrid: NOT fp8: %s (checked %s)", prefix, [_norm(n) for n in names])
        return hit

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, LinearBase) and self._is_fp8_layer(prefix):
            fp8_cfg = getattr(self, "_fp8_cfg", None)
            if fp8_cfg is None:
                fp8_cfg = Fp8Config(
                    is_checkpoint_fp8_serialized=True,
                    activation_scheme="dynamic",
                    weight_block_size=[128, 128],
                )
                fp8_cfg.packed_modules_mapping = self.packed_modules_mapping
                self._fp8_cfg = fp8_cfg
            # Opt-in: convert loaded blockwise-FP8 dense side layers in-place to
            # NVFP4 W4A16 (B12xNvFp4W4A16LinearKernel on SM121) during
            # process_weights_after_loading (saves ~1.28 GiB VRAM & ~5.5 ms/step).
            if os.environ.get("VLLM_SIDE_FP8_TO_NVFP4", "0").strip().lower() in ("1", "true", "yes"):
                skip_raw = os.environ.get("VLLM_SIDE_NVFP4_SKIP_SUBSTRS", "").strip()
                skips = [s.strip() for s in skip_raw.split(",") if s.strip()]
                if not any(s in prefix for s in skips):
                    from vllm_extreme_quant import make_block_fp8_to_nvfp4_method
                    st = self.__dict__.setdefault("_nvfp4_side_count", 0) + 1
                    self.__dict__["_nvfp4_side_count"] = st
                    if st in (1, 50, 100, 150, 192, 200):
                        logger.info(
                            "fp8 hybrid -> nvfp4 W4A16: %d fused modules dispatched so far (e.g. %s)",
                            st, prefix,
                        )
                    return make_block_fp8_to_nvfp4_method(fp8_cfg)
            if os.environ.get("VLLM_FP8_HYBRID_DISPATCH", "0").strip().lower() in ("1", "true", "yes"):
                from vllm_extreme_quant import make_hybrid_b12x_cutlass_block_fp8_method
                st = self.__dict__.setdefault("_hybrid_disp_count", 0) + 1
                self.__dict__["_hybrid_disp_count"] = st
                if st in (1, 100, 200):
                    logger.info(
                        "fp8 hybrid (b12x decode + cutlass prefill): %d fused modules dispatched so far (e.g. %s)",
                        st, prefix,
                    )
                return make_hybrid_b12x_cutlass_block_fp8_method(fp8_cfg)
            st = self.__dict__.get("_fp8_stats")
            if st and st["fp8"] in (1, 50, 100, 150, 192, 200):
                logger.info("fp8 hybrid: %d fused modules dispatched to Fp8LinearMethod so far (e.g. %s)", st["fp8"], prefix)
            return fp8_cfg.get_quant_method(layer, prefix)
        return orig_gqm(self, layer, prefix)

    cfg_cls.apply_vllm_mapper = apply_vllm_mapper
    cfg_cls._is_fp8_layer = _is_fp8_layer
    cfg_cls.get_quant_method = get_quant_method
    setattr(cfg_cls, _SENTINEL, True)
    logger.info("fp8 hybrid patch applied to %s", cfg_cls.__name__)


# ---------------------------------------------------------------------------
# QSA qkv_proj: qsa.py builds it with ``model.without_modelopt_fp4(quant_config)``,
# which returns None for ModelOpt-FP4 checkpoints (bf16 path, shim never consulted).
# Dockerfile redirects that call here: we hand the layer a thin proxy that
# dispatches to blockwise fp8 when the checkpoint has fp8 q/k/v for that prefix,
# and to the plain bf16 method otherwise (identical to the original behaviour).
# ---------------------------------------------------------------------------
def qsa_requires_separate_projections(quant_config, prefix):
    """Keep existing blockwise-FP8 QKV/indexer weights in separate linears.

    v0.32 adds an indexer shard to the QKV packed-module mapping. Its
    quantization scheme can differ from Q/K/V, so sharing that mapping
    would choose the wrong allocation or load it with the QKV scales. The
    unfused upstream path retains both checkpoint layouts and still uses
    the fused pre-indexer kernels.
    """
    return bool(
        _enabled()
        and quant_config is not None
        and hasattr(quant_config, "_is_fp8_layer")
        and (
            quant_config._is_fp8_layer(f"{prefix}.qkv_proj")
            or quant_config._is_fp8_layer(f"{prefix}.indexer.index_qk_proj")
        )
    )


def excluded_quant_config(quant_config):
    if quant_config is None:
        return None
    if _enabled() and hasattr(quant_config, "_is_fp8_layer"):
        # v0.32 includes the (usually BF16) indexer in QKV's packed mapping.
        # Restore the three Q/K/V names before constructing the first linear:
        # otherwise the all-FP8 check incorrectly selects BF16 and the loader
        # has nowhere to put the checkpoint's weight_scale_inv tensors.
        mapping = quant_config.packed_modules_mapping
        if mapping and mapping.get("qkv_proj") == [
            "q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"
        ]:
            mapping["qkv_proj"] = ["q_proj", "k_proj", "v_proj"]
    if quant_config.get_name() != "modelopt_fp4":
        return quant_config
    if not _enabled() or not hasattr(quant_config, "_is_fp8_layer"):
        return None  # original without_modelopt_fp4 semantics
    return _ExcludedFp8Proxy(quant_config)


def _make_proxy_class():
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    class ExcludedFp8Proxy(QuantizationConfig):
        """QuantizationConfig standing in for ``None`` on ModelOpt-excluded layers."""

        def __init__(self, inner):
            super().__init__()
            self._inner = inner
            self.packed_modules_mapping = inner.packed_modules_mapping

        def get_name(self):
            return "fp8"

        def get_supported_act_dtypes(self):
            return self._inner.get_supported_act_dtypes()

        @classmethod
        def get_min_capability(cls):
            return 80

        @staticmethod
        def get_config_filenames():
            return []

        @classmethod
        def from_config(cls, config):
            raise NotImplementedError

        def get_quant_method(self, layer, prefix):
            if isinstance(layer, LinearBase) and self._inner._is_fp8_layer(prefix):
                logger.info("fp8 hybrid: excluded-path layer %s -> Fp8LinearMethod", prefix)
                return self._inner.get_quant_method(layer, prefix)
            return UnquantizedLinearMethod()

    return ExcludedFp8Proxy


class _LazyProxy:
    _cls = None

    def __new__(cls, inner):
        if _LazyProxy._cls is None:
            _LazyProxy._cls = _make_proxy_class()
        return _LazyProxy._cls(inner)


_ExcludedFp8Proxy = _LazyProxy
