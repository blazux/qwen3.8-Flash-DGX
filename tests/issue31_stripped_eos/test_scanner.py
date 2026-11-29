"""Byte/channel invariance for stripped final EOS and ordinary lookalikes.

Loads only the standalone scanner source, not vLLM, torch, weights or a GPU.
Set VLLM_SCANNER_SOURCE to the installed file or an isolated candidate copy.
"""
import importlib.util
import os
import random
import sys
from pathlib import Path

import pytest


def load_scanner():
    path = Path(os.environ['VLLM_SCANNER_SOURCE'])
    spec = importlib.util.spec_from_file_location('scanner_under_test', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


M = load_scanner()
EOT, EOF, CLOSE = 248046, 248044, 248069
SPECIAL = {EOT: '<|im_end|>', EOF: '<|endoftext|>', CLOSE: '</think>'}


class Tokenizer:
    def decode(self, ids):
        return ''.join(SPECIAL[i] if i in SPECIAL else chr(i - 1000000) for i in ids)


def ordinary(text):
    return [1000000 + ord(c) for c in text]


def replay(ids, visible_eos, sizes):
    scanner = M.TokenIDScanner({EOT: M.DROP_TERMINAL, EOF: M.DROP_TERMINAL,
                               CLOSE: 'THINK_END'}, Tokenizer())
    reason, content = [], []
    in_reasoning = True
    previous = ''
    count = 0

    def consume(items):
        nonlocal in_reasoning, count
        for item in items:
            if isinstance(item, M.TextChunk):
                (reason if in_reasoning else content).append(item.text)
                count += item.token_count
            else:
                count += 1
                if item.terminal == 'THINK_END':
                    in_reasoning = False

    index = 0
    for size in sizes:
        if index >= len(ids):
            break
        end = min(len(ids), index + size)
        visible = [i for i in ids[:end] if visible_eos or i not in (EOT, EOF)]
        text = Tokenizer().decode(visible)
        assert text.startswith(previous)
        consume(scanner.scan(text[len(previous):], ids[index:end]))
        previous = text
        index = end
    assert index == len(ids)
    consume(scanner.flush_pending())
    return ''.join(reason), ''.join(content), count


@pytest.mark.parametrize('marker', ['<|im_end|>', '<|endoftext|>', '<|im_end|><|endoftext|>'])
@pytest.mark.parametrize('where', ['reasoning', 'content', 'both', 'unfinished-reasoning'])
@pytest.mark.parametrize('unicode_text', ['', 'français Ελληνικά 中文 😀'])
@pytest.mark.parametrize('ending', [[EOT], [EOF], [EOT, EOF]])
@pytest.mark.parametrize('visible_eos', [False, True])
def test_literal_bytes_channels_and_accounting(marker, where, unicode_text, ending, visible_eos):
    reason = 'Reason ' + unicode_text + (marker if where in ('reasoning', 'both', 'unfinished-reasoning') else '')
    answer = 'Answer ' + (marker if where in ('content', 'both') else '')
    closed = where != 'unfinished-reasoning'
    ids = ordinary(reason) + ([CLOSE] + ordinary(answer) if closed else []) + ending
    expected = (reason, answer if closed else '', len(ids))
    partitions = [[len(ids)], [1] * len(ids), [7] * len(ids), [32] * len(ids)]
    rng = random.Random(3174)
    partitions.append([rng.randint(1, 11) for _ in ids])
    for sizes in partitions:
        assert replay(ids, visible_eos, sizes) == expected


@pytest.mark.parametrize('ending', [[EOT], [EOF], [EOT, EOF]])
def test_empty_output_is_not_invented(ending):
    assert replay(ending, False, [len(ending)]) == ('', '', len(ending))


def test_holdback_prefix_stays_before_the_reasoning_boundary():
    # Text held by a detokenizer may arrive with the next special-token delta.
    scanner = M.TokenIDScanner({CLOSE: 'THINK_END', EOT: M.DROP_TERMINAL}, Tokenizer())
    ids = ordinary('value') + [CLOSE] + ordinary('answer') + [EOT]
    observed = scanner.scan('held value</think>answer', ids)
    text = ''.join(x.text for x in observed if isinstance(x, M.TextChunk))
    # The existing contextual fallback remains available; no prefix is lost.
    assert text == 'held valueanswer'
    assert any(isinstance(x, M.PreLexedTerminal) and x.terminal == 'THINK_END' for x in observed)
