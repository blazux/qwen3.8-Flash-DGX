"""Guarded request hooks for the pinned Chat preprocessing/parser boundary.

There is no sampler or model hook. Activation requires both the dedicated
renderer and a literal_encoding boolean in chat_template_kwargs.
"""
from functools import wraps
import hashlib
import inspect

_installed = False
_SOURCES = {
    "preprocess_chat": "f4885ea9b147b4c9667baa168ca82e08980bc1f941bbbdbe5373a4cc60f9cccb",
    "adjust_request": "cd2f85034d6a046e2963bb88079d99869a86d7f6011c5337ed1b735ff9107089",
}


def requested(request):
    kwargs = getattr(request, "chat_template_kwargs", None) or {}
    value = kwargs.get("literal_encoding", False)
    if type(value) is not bool:
        raise ValueError("literal_encoding must be a boolean")
    return value


def validate_preprocessing(online, request):
    if not requested(request):
        return
    renderer = online.renderer
    if (type(renderer).__module__, type(renderer).__name__) != (
        "qwen_literal.renderer", "QwenLiteralRenderer"
    ):
        raise ValueError("literal_encoding requires --tokenizer-mode qwen_literal")
    name = type(request).__name__
    if name not in {"ChatCompletionRequest", "TokenizeChatRequest"}:
        raise ValueError("literal_encoding currently supports Chat and Chat token counting only")
    if getattr(request, "truncate_prompt_tokens", None) is not None:
        raise ValueError("literal_encoding does not support prompt truncation")
    if getattr(request, "kv_transfer_params", None) is not None:
        raise ValueError("literal_encoding does not support forwarded KV/token metadata")
    kwargs = getattr(request, "chat_template_kwargs", None) or {}
    if any(key in kwargs for key in ("tools", "tokenize", "return_dict", "return_tensors")):
        raise ValueError("literal_encoding does not support template/tokenization overrides")
    for field in ("prompt_token_ids", "prompt_embeds", "input_token_ids"):
        if getattr(request, field, None) is not None:
            raise ValueError("literal_encoding requires text messages, not forwarded token IDs or embeddings")


def _guard(function, name):
    digest = hashlib.sha256(inspect.getsource(function).encode()).hexdigest()
    if digest != _SOURCES[name]:
        raise RuntimeError("qwen_literal refused changed vLLM source: " + name)


def install_hooks():
    global _installed
    if _installed:
        return
    from vllm.renderers.online_renderer import OnlineRenderer
    from vllm.parser.abstract_parser import DelegatingParser
    from vllm.exceptions import VLLMValidationError

    preprocess = OnlineRenderer.preprocess_chat
    adjust = DelegatingParser.adjust_request
    _guard(preprocess, "preprocess_chat")
    _guard(adjust, "adjust_request")

    @wraps(preprocess)
    async def preprocess_chat(self, request, *args, **kwargs):
        try:
            defaults = kwargs.get("default_template_kwargs") or {}
            if defaults.get("literal_encoding", False) is not False:
                raise ValueError("literal_encoding must be enabled explicitly on each request")
            validate_preprocessing(self, request)
        except ValueError as error:
            raise VLLMValidationError(str(error), parameter="chat_template_kwargs.literal_encoding") from error
        return await preprocess(self, request, *args, **kwargs)

    @wraps(adjust)
    def adjust_request(self, request):
        try:
            if not requested(request):
                return adjust(self, request)
            from .tools import adjust_chat_request
            return adjust_chat_request(self, request, lambda value: adjust(self, value))
        except ValueError as error:
            raise VLLMValidationError(str(error), parameter="chat_template_kwargs.literal_encoding") from error

    OnlineRenderer.preprocess_chat = preprocess_chat
    DelegatingParser.adjust_request = adjust_request
    _installed = True
