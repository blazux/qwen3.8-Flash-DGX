"""Provenance-preserving mirror of the pinned Qwen text chat template.

The caller compares ``visible_text`` with the canonical Jinja result on EVERY
protected request. Caller fields are always data; only this renderer can emit
Control spans. Media and legacy text-wrapped tool responses are unsupported.
"""
from dataclasses import dataclass
import json
import re
from collections.abc import Mapping


@dataclass(frozen=True)
class Segment:
    text: str
    control: bool = False


HIGH = ('Reasoning effort is set to xhigh. Please think carefully through the task, '
        'validate key assumptions, consider plausible alternatives, and prioritize '
        'correctness, consistency, and clarity in the final answer.')
LOW = ('Reasoning effort is set to low. Keep your thinking brief and focused, '
       'moving directly to the conclusion without unnecessary elaboration.')
TOOL_INSTRUCTIONS = '''\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>'''

FRAME_MARKERS = ('<|im_start|>', '<|im_end|>', '<think>', '</think>',
                 '<tool_call>', '</tool_call>', '<tool_response>', '</tool_response>')
_FRAME_PATTERN = re.compile('(' + '|'.join(map(re.escape, FRAME_MARKERS)) + ')')
_NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_.:-]{0,127}\Z')


def json_text(value):
    """Match the HF template's non-HTML-escaping tojson filter."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def content_text(content):
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts = []
        for item in content:
            if not isinstance(item, Mapping) or set(item) - {'type', 'text'}:
                raise ValueError('Literal encoding supports text content items only.')
            if item.get('type', 'text') != 'text' or not isinstance(item.get('text'), str):
                raise ValueError('Literal encoding supports text content items only.')
            parts.append(item['text'])
        return ''.join(parts)
    raise ValueError('Literal encoding supports text content only.')


def safe_name(value):
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise ValueError('Literal encoding requires unambiguous function/parameter names.')
    return value


def render_typed(messages, *, tools=None, enable_thinking=True,
                 preserve_thinking=True, reasoning_effort='xhigh',
                 add_generation_prompt=True, effort_aliases=False):
    if not isinstance(messages, list) or not messages:
        raise ValueError('No messages provided.')
    for value in (enable_thinking, preserve_thinking, add_generation_prompt):
        if type(value) is not bool:
            raise ValueError('Literal encoding requires boolean template options.')
    if tools is not None and not isinstance(tools, list):
        raise ValueError('Literal encoding requires a list of tool declarations.')
    if effort_aliases:
        reasoning_effort = {'high': 'xhigh', 'max': 'xhigh', 'minimal': 'low'}.get(
            reasoning_effort, reasoning_effort)
    if enable_thinking and reasoning_effort not in ('xhigh', 'medium', 'low'):
        raise ValueError('Unsupported reasoning effort for the pinned Qwen template.')
    instructions = (HIGH if reasoning_effort == 'xhigh' else LOW if reasoning_effort == 'low' else '') if enable_thinking else ''
    out = []

    def data(text):
        if not isinstance(text, str):
            raise ValueError('Literal template data must be text.')
        if text:
            out.append(Segment(text))

    def trusted(text):
        # This function is called ONLY with this module's fixed scaffold, never
        # with mixed rendered prompts or caller-controlled text.
        for part in _FRAME_PATTERN.split(text):
            if part:
                out.append(Segment(part, part in FRAME_MARKERS))

    for index, message in enumerate(messages):
        if not isinstance(message, Mapping) or message.get('role') not in ('system', 'user', 'assistant', 'tool'):
            raise ValueError('Literal encoding supports system/user/assistant/tool roles only.')
        if message['role'] == 'system' and index != 0:
            raise ValueError('System message must be at the beginning.')
        content = content_text(message.get('content')).strip()
        if message['role'] == 'user' and content.startswith('<tool_response>') and content.endswith('</tool_response>'):
            raise ValueError('Literal encoding requires explicit tool-role results.')
    last_query = next((i for i in range(len(messages)-1, -1, -1) if messages[i]['role'] == 'user'), None)
    if last_query is None:
        raise ValueError('No user query found in messages.')

    system = content_text(messages[0].get('content')).strip() if messages[0]['role'] == 'system' else ''
    if tools:
        trusted('<|im_start|>system\n')
        if instructions:
            trusted(instructions + '\n\n')
        trusted('# Tools\n\nYou have access to the following functions:\n\n<tools>')
        for tool in tools:
            trusted('\n'); data(json_text(tool))
        trusted('\n</tools>'); trusted(TOOL_INSTRUCTIONS)
        if system:
            trusted('\n\n'); data(system)
        trusted('<|im_end|>\n')
    elif system or instructions:
        trusted('<|im_start|>system\n')
        if instructions:
            trusted(instructions)
            if system:
                trusted('\n\n')
        data(system); trusted('<|im_end|>\n')

    for index, message in enumerate(messages):
        role = message['role']; content = content_text(message.get('content')).strip()
        if role == 'system':
            continue
        if role == 'user':
            trusted('<|im_start|>user\n'); data(content); trusted('<|im_end|>\n')
        elif role == 'assistant':
            reason = message.get('reasoning_content', '')
            reason = reason.strip() if isinstance(reason, str) else ''
            trusted('<|im_start|>assistant\n')
            if preserve_thinking or index > last_query:
                trusted('<think>\n'); data(reason); trusted('\n</think>\n\n')
            data(content)
            calls = message.get('tool_calls') or []
            if not isinstance(calls, list):
                raise ValueError('Literal encoding requires a list of historical tool calls.')
            for number, call in enumerate(calls):
                if not isinstance(call, Mapping):
                    raise ValueError('Malformed historical tool call.')
                call = call.get('function', call)
                if not isinstance(call, Mapping):
                    raise ValueError('Malformed historical function.')
                name = safe_name(call.get('name'))
                if number or content:
                    trusted('\n' if number else '\n\n')
                trusted('<tool_call>\n<function='); data(name); trusted('>\n')
                args = call.get('arguments')
                if args not in (None, ''):
                    if not isinstance(args, Mapping):
                        raise ValueError('Historical arguments must be parsed JSON objects.')
                    for key, value in args.items():
                        key = safe_name(key)
                        trusted('<parameter='); data(key); trusted('>\n')
                        data(value if isinstance(value, str) else json_text(value))
                        trusted('\n</parameter>\n')
                trusted('</function>\n</tool_call>')
            trusted('<|im_end|>\n')
        elif role == 'tool':
            if index and messages[index-1]['role'] != 'tool':
                trusted('<|im_start|>user')
            trusted('\n<tool_response>\n'); data(content); trusted('\n</tool_response>')
            if index == len(messages)-1 or messages[index+1]['role'] != 'tool':
                trusted('<|im_end|>\n')
    if add_generation_prompt:
        trusted('<|im_start|>assistant\n<think>\n')
        if not enable_thinking:
            trusted('\n</think>\n\n')
    return out


def visible_text(segments):
    return ''.join(segment.text for segment in segments)
