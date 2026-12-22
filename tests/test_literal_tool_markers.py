"""Patches 12 and 13: quoted Qwen tool markers stay text, real calls still parse.

Runs during the image build; no GPU or weights. Feeds token IDs as the server
does: `<tool_call>` arrives as a control token even when the model is quoting it.
"""

import re

from vllm.parser.engine.events import EventType
from vllm.parser.engine.streaming_parser_engine import StreamingParserEngine
from vllm.parser.qwen3 import qwen3_config

SPECIAL = {"<think>": 1, "</think>": 2, "<tool_call>": 3, "</tool_call>": 4}
CALL = "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"


class Tokenizer:
    """One token per control token, one per character otherwise."""

    all_special_ids = list(SPECIAL.values())
    all_special_tokens = list(SPECIAL)

    def get_vocab(self):
        return dict(SPECIAL)

    def decode(self, ids, **_):
        names = {i: t for t, i in SPECIAL.items()}
        return "".join(names.get(i) or chr(i - 100) for i in ids)

    def encode(self, text):
        parts = re.split("(" + "|".join(map(re.escape, SPECIAL)) + ")", text)
        return [i for p in parts for i in ([SPECIAL[p]] if p in SPECIAL else [ord(c) + 100 for c in p])]


def parse(config, text, chunk):
    tok = Tokenizer()
    engine = StreamingParserEngine(config, tok)
    ids = tok.encode(text)
    events = []
    for i in range(0, len(ids), chunk):
        events += engine.feed(tok.decode(ids[i : i + chunk]), ids[i : i + chunk])
    events += engine.finish()
    join = lambda kind: "".join(e.value for e in events if e.type == kind)
    names = join(EventType.TOOL_NAME)
    calls = sum(e.type == EventType.TOOL_CALL_START for e in events)
    return join(EventType.REASONING_CHUNK), join(EventType.TEXT_CHUNK), names, calls


FENCE = f"It looks like this:\n\n```xml\n{CALL}\n```\n\nThat is the format."
PROSE = "The `<tool_call>` marker opens a call."
# (name, model output, reasoning, content, tool names, tool calls)
CASES = [
    ("fenced call in the answer", f"ok</think>{FENCE}", "ok", FENCE, "", 0),
    ("fenced call in reasoning", f"{FENCE}</think>Done.", FENCE, "Done.", "", 0),
    ("marker in prose", f"ok</think>{PROSE}", "ok", PROSE, "", 0),
    ("marker in reasoning prose", f"{PROSE}</think>Done.", PROSE, "Done.", "", 0),
    ("real call", f"ok</think>{CALL}", "ok", "", "bash", 1),
    ("real call straight from reasoning", f"ok\n{CALL}", "ok\n", "", "bash", 1),
    ("two real calls", f"ok</think>{CALL}\n{CALL}", "ok", "\n", "bashbash", 2),
    ("real call after a closed fence", f"ok</think>{FENCE}\n{CALL}", "ok", FENCE + "\n", "bash", 1),
]

failed = 0
for name, text, *want in CASES:
    for chunk in (1, 3, 10_000):
        got = parse(qwen3_config(True), text, chunk)
        if list(got) != want:
            failed += 1
            print(f"FAIL {name} (chunk {chunk})\n  want {want}\n  got  {list(got)}")
assert not failed, f"{failed} literal tool marker checks failed"
print(f"literal tool markers: {len(CASES) * 3} checks passed")
