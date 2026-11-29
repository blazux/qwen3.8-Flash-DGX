"""Explicit, text-only literal encoding mode for the pinned vLLM 0.33 image."""

_registered = False


def register():
    """Register an independent renderer; ordinary HF mode remains available."""
    global _registered
    if _registered:
        return
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry
    TokenizerRegistry.register("qwen_literal", "vllm.tokenizers.hf", "CachedHfTokenizer")
    RENDERER_REGISTRY.register("qwen_literal", "qwen_literal.renderer", "QwenLiteralRenderer")
    _registered = True
