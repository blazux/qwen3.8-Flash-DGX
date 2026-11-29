"""Installed Qwen parser byte fidelity with a local tokenizer, CPU only.

Run in the candidate image with QWEN_TOKENIZER pointing to cached metadata.
No model weights are loaded and no offered tool is executed.
"""
import hashlib
import json
import os
import re

from transformers import AutoTokenizer
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser import ParserManager

tok = AutoTokenizer.from_pretrained(os.environ['QWEN_TOKENIZER'], local_files_only=True)
cls = ParserManager.get_parser(tool_parser_name='qwen3_coder', reasoning_parser_name='qwen3',
                              enable_auto_tools=True, tokenizer=tok)
tools = [{'type': 'function', 'function': {'name': 'exec_command', 'parameters': {
    'type': 'object', 'properties': {'cmd': {'type': 'string'}}, 'required': ['cmd']}}}]


def encode(text):
    ids = []
    for part in re.split(r'(<\|im_end\|>|<\|endoftext\|>)', text):
        if part in ('<|im_end|>', '<|endoftext|>'):
            ids += tok.encode(part[:4], add_special_tokens=False)
            ids += tok.encode(part[4:], add_special_tokens=False)
        else:
            ids += tok.encode(part, add_special_tokens=False)
    assert tok.decode(ids, skip_special_tokens=False) == text
    return ids


def make(req, prompt):
    parser = cls(tok, tools=req.tools, chat_template_kwargs=req.chat_template_kwargs)
    parser.set_prompt_token_ids(prompt)
    return parser


def collect_stream(req, prompt, ids, size):
    parser = make(req, prompt)
    full = tok.decode(ids, skip_special_tokens=True)
    previous = ''
    start = 0
    reason, content, calls = [], [], {}
    for end in list(range(size, len(ids), size)) + [len(ids)]:
        text = tok.decode(ids[:end], skip_special_tokens=True)
        # Hold incomplete UTF-8 back until its decoded prefix is stable.
        if not full.startswith(text):
            continue
        assert text.startswith(previous)
        delta = parser.parse_delta(text[len(previous):], ids[start:end], req,
                                   prompt_token_ids=prompt, finished=end == len(ids))
        start, previous = end, text
        if delta:
            reason.append(delta.reasoning or '')
            content.append(delta.content or '')
            for call in delta.tool_calls or []:
                item = calls.setdefault(call.index, {'name': '', 'arguments': ''})
                if call.function:
                    item['name'] += call.function.name or ''
                    item['arguments'] += call.function.arguments or ''
    assert start == len(ids)
    return ''.join(reason), ''.join(content), [calls[k] for k in sorted(calls)]


checks = []
for marker in ['<|im_end|>', '<|endoftext|>', '<|im_end|><|endoftext|>']:
    for thinking in [True, False]:
        for mode in ['text', 'tool']:
            for ending in ['<|im_end|>', '<|endoftext|>']:
                value = 'ASCII français 中文 😀 ' + marker + ' preserved'
                reason = 'Considering ' + marker + '.' if thinking else ''
                payload = ('<tool_call>\n<function=exec_command>\n<parameter=cmd>\n' + value +
                           '\n</parameter>\n</function>\n</tool_call>') if mode == 'tool' else 'Answer ' + value
                text = reason + ('</think>' if thinking else '') + payload
                ids = encode(text) + [tok.convert_tokens_to_ids(ending)]
                prompt = tok.encode('<|im_start|>assistant\n' + ('<think>\n' if thinking else '<think>\n\n</think>\n\n'), add_special_tokens=False)
                req = ChatCompletionRequest(model='qwen', messages=[{'role': 'user', 'content': 'Synthetic fixture'}],
                    tools=tools, tool_choice='auto', chat_template_kwargs={'enable_thinking': thinking}, include_reasoning=True)
                parsed = make(req, prompt).parse(tok.decode(ids, skip_special_tokens=True), req,
                                               enable_auto_tools=True, model_output_token_ids=ids)
                outputs = [('full', parsed)]
                for size in [1, 2, 7, 32, 99999]:
                    rr, cc, calls = collect_stream(req, prompt, ids, size)
                    outputs.append((str(size), (rr, cc, calls)))
                for chunk, (rr, cc, calls) in outputs:
                    assert (rr or '') == reason, (marker, thinking, mode, ending, chunk, 'reason')
                    if mode == 'text':
                        assert (cc or '') == payload and not calls, (marker, thinking, mode, ending, chunk, 'text')
                    else:
                        assert len(calls) == 1, (marker, thinking, mode, ending, chunk, 'call count')
                        call = calls[0]
                        name = call['name'] if isinstance(call, dict) else call.name
                        args = call['arguments'] if isinstance(call, dict) else call.arguments
                        assert name == 'exec_command' and json.loads(args) == {'cmd': value}, (marker, thinking, mode, ending, chunk, 'arguments')
                    checks.append({'mode': mode, 'thinking': thinking, 'ending': ending, 'chunk': chunk})

# This repair must never manufacture an answer after a genuine reasoning EOS.
req = ChatCompletionRequest(model='qwen', messages=[{'role': 'user', 'content': 'Synthetic fixture'}],
                           chat_template_kwargs={'enable_thinking': True}, include_reasoning=True)
prompt = tok.encode('<|im_start|>assistant\n<think>\n', add_special_tokens=False)
ids = encode('Reasoning still open.') + [tok.eos_token_id]
rr, cc, calls = make(req, prompt).parse(tok.decode(ids, skip_special_tokens=True), req,
                                      enable_auto_tools=True, model_output_token_ids=ids)
assert not cc and not calls and rr == 'Reasoning still open.'
print(json.dumps({'checks': len(checks) + 1, 'passed': True, 'model_inference': False,
                  'source_sha256': hashlib.sha256(open(__file__, 'rb').read()).hexdigest()}))
