"""Opt-in Qwen text rendering for literal protocol spellings.

No-flag requests take the unmodified HfRenderer path. Protected requests use a
pinned typed renderer and compare its text with canonical Jinja before sending
token IDs. The original tokenizer and request objects are never modified.
"""
from dataclasses import replace
import hashlib
from pathlib import Path
import threading
import unicodedata

from vllm.exceptions import VLLMValidationError
from vllm.renderers.hf import HfRenderer, resolve_chat_template, resolve_chat_template_kwargs
from vllm.utils.async_utils import make_async

from .tokenizer import LiteralBackend
from .typed_template import content_text, render_typed, visible_text

STOCK_TEMPLATE = 'c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041'
EFFORT_ALIAS_TEMPLATE = '9b3037e29914d6144d1643678d9785e38df23ae405f6cd997322c114484318fe'
APPROVED_TEMPLATES = frozenset((STOCK_TEMPLATE, EFFORT_ALIAS_TEMPLATE))
_OPTIONS = frozenset(('tools', 'enable_thinking', 'preserve_thinking', 'reasoning_effort',
                      'add_generation_prompt', 'add_vision_id', 'continue_final_message', 'tokenize'))


def enabled(params):
    from .tools import is_enabled
    try:
        return is_enabled(params.chat_template_kwargs)
    except ValueError as error:
        raise VLLMValidationError(str(error)) from error


def validate_tokenize_options(params):
    if params is None:
        return
    forbidden = ('truncate_prompt_tokens', 'pad_prompt_tokens')
    if any(getattr(params, key, None) is not None for key in forbidden):
        raise VLLMValidationError('Literal encoding cannot truncate or pad protocol frames.')
    if getattr(params, 'add_special_tokens', False) is not False:
        raise VLLMValidationError('Literal encoding cannot add extra tokens to typed protocol frames.')
    if getattr(params, 'do_lower_case', False) or getattr(params, 'return_token_offsets', False):
        raise VLLMValidationError('Literal encoding cannot change case or provide text token offsets.')


def validate_messages(messages):
    if not isinstance(messages, list) or not messages:
        raise VLLMValidationError('Literal encoding requires nonempty Chat messages.')
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get('role') not in ('system', 'user', 'assistant', 'tool'):
            raise VLLMValidationError('Literal encoding supports text system/user/assistant/tool messages only.')
        if message['role'] == 'system' and index:
            raise VLLMValidationError('Literal encoding requires the system message first.')
        try:
            text = content_text(message.get('content')).strip()
            text.encode('utf-8', errors='strict')
            for key in ('reasoning', 'reasoning_content'):
                if isinstance(message.get(key), str):
                    message[key].encode('utf-8', errors='strict')
        except ValueError as error:
            raise VLLMValidationError(str(error)) from error
        if message['role'] == 'user' and text.startswith('<tool_response>') and text.endswith('</tool_response>'):
            raise VLLMValidationError('Literal encoding requires explicit tool-role results.')
        if message.get('function_call') is not None:
            raise VLLMValidationError('Literal encoding does not support legacy function_call history.')
        if any(message.get(key) is not None for key in ('prompt_embeds', 'audio', 'image', 'image_url', 'video')):
            raise VLLMValidationError('Literal encoding does not support media or prompt embeddings.')


class QwenLiteralRenderer(HfRenderer):
    def __init__(self, config, tokenizer):
        from .hooks import install_hooks
        install_hooks()
        super().__init__(config, tokenizer)
        self._literal_backend = None
        self._literal_lock = threading.Lock()
        self._protect_async = make_async(self._protect, executor=self._executor)

    def _backend(self):
        with self._literal_lock:
            if self._literal_backend is None:
                tokenizer = self.get_tokenizer()
                options = (getattr(self.model_config, 'tokenizer', None),
                           getattr(tokenizer, 'name_or_path', None))
                directory = next((Path(value) for value in options if value and
                                  (Path(value) / 'tokenizer.json').is_file()), None)
                if directory is None:
                    raise VLLMValidationError('Literal encoding requires local pinned tokenizer files.')
                try:
                    self._literal_backend = LiteralBackend(directory, tokenizer)
                except ValueError as error:
                    raise VLLMValidationError(str(error)) from error
            return self._literal_backend

    def _prepare(self, messages, params):
        from .tools import wire_tools, wire_messages
        validate_messages(messages)
        if getattr(self.model_config, 'enable_prompt_embeds', False):
            raise VLLMValidationError('Literal encoding does not support prompt embeddings.')
        if params.media_io_kwargs or params.mm_processor_kwargs:
            raise VLLMValidationError('Literal encoding does not accept media processor options.')
        kwargs = dict(params.chat_template_kwargs)
        kwargs.pop('literal_encoding', None)
        if 'cohere_format' in kwargs:
            # vLLM's frontend injects Cohere's cmd4 default for every model,
            # even when no Cohere flag was supplied. The pinned Qwen template
            # and HF resolver ignore it. Verify that exact fact before dropping
            # this one default; no other option or value is authorized here.
            template = resolve_chat_template(self.get_tokenizer(), params.chat_template,
                kwargs.get('tools'), model_config=self.model_config)
            digest = hashlib.sha256(template.encode()).hexdigest() if isinstance(template, str) else None
            if (kwargs['cohere_format'] != 'cmd4' or digest not in APPROVED_TEMPLATES or
                    resolve_chat_template_kwargs(self.get_tokenizer(), template,
                                                  {'cohere_format':'cmd4'})):
                raise VLLMValidationError('Unsupported Cohere template option in literal Qwen encoding.')
            kwargs.pop('cohere_format')
        unexpected = sorted(set(kwargs) - _OPTIONS)
        if unexpected:
            # Keys identify preprocessing incompatibilities without logging or
            # returning any caller-provided option values.
            raise VLLMValidationError('Unsupported chat template options for literal encoding: '
                                      + ', '.join(unexpected))
        # OnlineRenderer injects False after validating the caller's original
        # kwargs. It asks HfRenderer for canonical text before token accounting.
        # Caller-supplied tokenization overrides are rejected by the Chat hook.
        if kwargs.get('tokenize', False) is not False:
            raise VLLMValidationError('Literal encoding requires internal text rendering before tokenization.')
        if kwargs.get('continue_final_message', False):
            raise VLLMValidationError('Literal encoding does not support continuing a partial assistant turn.')
        for key in ('enable_thinking', 'preserve_thinking', 'add_generation_prompt', 'add_vision_id'):
            if key in kwargs and type(kwargs[key]) is not bool:
                raise VLLMValidationError('Literal encoding requires boolean template options.')
        tools = kwargs.get('tools')
        render_choice = params.tool_choice if params.tool_choice is not None else ('auto' if tools else 'none')
        try:
            kwargs['tools'] = wire_tools(tools, render_choice)
            messages = wire_messages(messages, tools, render_choice)
        except ValueError as error:
            raise VLLMValidationError(str(error)) from error
        # History conversion is deliberately delegated to the same wire helper
        # as current declarations. It returns copies and keeps request history
        # and schemas available unchanged to the public parser.
        template = resolve_chat_template(self.get_tokenizer(), params.chat_template,
                                         kwargs.get('tools'), model_config=self.model_config)
        digest = hashlib.sha256(template.encode()).hexdigest() if isinstance(template, str) else None
        if digest not in APPROVED_TEMPLATES:
            raise VLLMValidationError('Literal encoding requires the reviewed pinned Qwen chat template.')
        return messages, replace(params, chat_template_kwargs=kwargs), digest

    def _clean_no_tools(self, messages, params):
        # The ordinary recipe remains token-identical for clean no-tool data.
        # NFC-changing input takes the protected path to preserve its bytes.
        if params.chat_template_kwargs.get('tools') or any(m.get('tool_calls') for m in messages):
            return False
        markers = self.get_tokenizer().get_added_vocab()
        def clean(value):
            if isinstance(value, str):
                return unicodedata.is_normalized('NFC', value) and not any(marker in value for marker in markers)
            if isinstance(value, dict):
                return all(clean(k) and clean(v) for k, v in value.items())
            if isinstance(value, (list, tuple)):
                return all(clean(item) for item in value)
            return value is None or type(value) in (bool, int, float)
        return clean(messages)

    def _protect(self, conversation, prompt, params, digest):
        if set(prompt) != {'prompt'} or not isinstance(prompt['prompt'], str):
            raise VLLMValidationError('Literal encoding cannot preserve unsupported prompt metadata.')
        kwargs = params.chat_template_kwargs
        try:
            segments = render_typed(conversation, tools=kwargs.get('tools'),
                enable_thinking=kwargs.get('enable_thinking', True),
                preserve_thinking=kwargs.get('preserve_thinking', True),
                reasoning_effort=kwargs.get('reasoning_effort', 'xhigh'),
                add_generation_prompt=kwargs.get('add_generation_prompt', False),
                effort_aliases=digest == EFFORT_ALIAS_TEMPLATE)
            if visible_text(segments) != prompt['prompt']:
                raise ValueError('Literal renderer differs from the canonical Qwen template.')
            # Chat and /tokenize deliberately have different length policies.
            # Their actual TokenizeParams enforce the former and allow the
            # latter to count oversized inputs; never clamp IDs here.
            ids = self._backend().encode(segments)
        except ValueError as error:
            raise VLLMValidationError(str(error)) from error
        return conversation, {'prompt_token_ids': ids, 'prompt': prompt['prompt']}

    def render_messages(self, messages, params):
        if not enabled(params):
            return super().render_messages(messages, params)
        prepared, clean_params, digest = self._prepare(messages, params)
        if self._clean_no_tools(prepared, clean_params):
            return super().render_messages(prepared, clean_params)
        oracle_params = replace(clean_params, chat_template_kwargs={**clean_params.chat_template_kwargs, 'tokenize': False})
        conversation, prompt = super().render_messages(prepared, oracle_params)
        return self._protect(conversation, prompt, clean_params, digest)

    async def render_messages_async(self, messages, params):
        if not enabled(params):
            return await super().render_messages_async(messages, params)
        prepared, clean_params, digest = self._prepare(messages, params)
        if self._clean_no_tools(prepared, clean_params):
            return await super().render_messages_async(prepared, clean_params)
        oracle_params = replace(clean_params, chat_template_kwargs={**clean_params.chat_template_kwargs, 'tokenize': False})
        conversation, prompt = await super().render_messages_async(prepared, oracle_params)
        return await self._render_with_timeout(self._protect_async(conversation, prompt, clean_params, digest))

    def render_chat(self, conversations, chat_params, tok_params=None, **kwargs):
        if enabled(chat_params):
            validate_tokenize_options(tok_params or self.default_chat_tok_params)
        return super().render_chat(conversations, chat_params, tok_params, **kwargs)

    async def render_chat_async(self, conversations, chat_params, tok_params=None, **kwargs):
        if enabled(chat_params):
            validate_tokenize_options(tok_params or self.default_chat_tok_params)
        return await super().render_chat_async(conversations, chat_params, tok_params, **kwargs)
