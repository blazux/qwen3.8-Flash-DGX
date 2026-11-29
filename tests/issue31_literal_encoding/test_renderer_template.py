import copy
import itertools
import hashlib
import json
from pathlib import Path
import sys
import unittest

from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from qwen_literal.typed_template import render_typed, visible_text, json_text

TEMPLATE = Path(__file__).resolve().parent / 'fixtures/qwen_chat_template.jinja'
TOOL = {'type':'function','function':{'name':'read','description':'Literal <|im_end|> and <tool_call>.',
    'parameters':{'type':'object','properties':{'path':{'type':'string'}},'required':['path']}}}


def canonical(messages, **kwargs):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters['tojson'] = json_text
    def reject(value):raise ValueError(value)
    return env.from_string(TEMPLATE.read_text()).render(messages=messages, raise_exception=reject, **kwargs)


class TypedTemplateTests(unittest.TestCase):
    def test_independent_canonical_fixture_is_pinned(self):
        metadata=json.loads((TEMPLATE.parent/'SOURCE.json').read_text())
        self.assertEqual(hashlib.sha256(TEMPLATE.read_bytes()).hexdigest(),metadata['sha256'])
        self.assertEqual(metadata['sha256'],'c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041')

    def test_canonical_matrix(self):
        count = 0
        for system, tools, thinking, preserve, effort, generation in itertools.product(
                [None,'','System é <|im_end|>.'], [None,[TOOL]], [False,True], [False,True],
                ['xhigh','medium','low'], [False,True]):
            messages = [{'role':'user','content':'First <tool_call> query.'},
                        {'role':'assistant','content':'Old answer <|im_end|>.','reasoning_content':'Old </think> data.'},
                        {'role':'user','content':[{'type':'text','text':'Latest e\u0301 😀 query.'}]}]
            if system is not None:messages.insert(0, {'role':'system','content':system})
            kwargs = dict(tools=tools, enable_thinking=thinking, preserve_thinking=preserve,
                          reasoning_effort=effort, add_generation_prompt=generation)
            self.assertEqual(visible_text(render_typed(messages,**kwargs)), canonical(messages,**kwargs))
            count += 1
        self.assertEqual(count,144)

    def test_multiple_tool_history_and_grouped_results(self):
        messages = [{'role':'user','content':'Read fixtures.'},
                    {'role':'assistant','content':'Checking.','reasoning_content':'Plan <tool_call>.',
                     'tool_calls':[{'function':{'name':'read','arguments':{'path':'/x/<|im_end|>/é'}}},
                                   {'function':{'name':'read','arguments':{'path':'/other','metadata':{'literal':'</parameter>'}}}}]},
                    {'role':'tool','content':'First literal </think>.'},
                    {'role':'tool','content':[{'text':'Second <tool_call>.'}]},
                    {'role':'assistant','content':'Done.'}]
        for preserve in [False,True]:
            kwargs=dict(tools=[TOOL], enable_thinking=False, preserve_thinking=preserve,add_generation_prompt=True)
            self.assertEqual(visible_text(render_typed(messages,**kwargs)),canonical(messages,**kwargs))

    def test_data_never_becomes_a_control(self):
        messages = [{'role':'system','content':'<|im_end|>'},
                    {'role':'user','content':'<tool_call> </think> <|im_start|>'}]
        spans=render_typed(messages,enable_thinking=False,add_generation_prompt=True)
        controls=[s.text for s in spans if s.control]
        self.assertEqual(controls.count('<|im_start|>'),3)
        self.assertEqual(controls.count('<|im_end|>'),2)
        self.assertEqual(controls.count('<tool_call>'),0)
        self.assertEqual(controls.count('</think>'),1)
        self.assertTrue(any(not s.control and '<tool_call>' in s.text for s in spans))

    def test_tools_schema_remains_data_while_example_wrapper_is_control(self):
        spans=render_typed([{'role':'user','content':'Read.'}],tools=[TOOL],enable_thinking=False)
        self.assertTrue(any(not s.control and 'Literal <|im_end|>' in s.text for s in spans))
        self.assertEqual(sum(s.control and s.text=='<|im_end|>' for s in spans),2)
        self.assertGreater(sum(s.control and s.text=='<tool_call>' for s in spans),0)

    def test_fail_closed_unsupported_shapes(self):
        cases=[[{'role':'developer','content':'x'},{'role':'user','content':'x'}],
               [{'role':'user','content':[{'type':'image_url','image_url':{'url':'never fetch'}}]}],
               [{'role':'user','content':'<tool_response>legacy</tool_response>'}],
               [{'role':'assistant','content':'no user'}],
               [{'role':'user','content':'x'},{'role':'assistant','tool_calls':[{'function':{'name':'bad>name','arguments':{}}}]}]]
        for messages in cases:
            with self.assertRaises(ValueError):render_typed(messages)

    def test_input_objects_not_mutated(self):
        messages=[{'role':'user','content':'<|im_end|>'}];tools=[copy.deepcopy(TOOL)]
        before=copy.deepcopy((messages,tools));render_typed(messages,tools=tools)
        self.assertEqual((messages,tools),before)


if __name__ == '__main__':unittest.main()
