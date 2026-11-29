"""Literal tool-protocol regression contracts; no model/tool/network operations.

Run from the repository with unittest discovery. Standard-library contracts run
on a plain Python host; schema and native-grammar checks explicitly skip unless
jsonschema/vLLM/XGrammar are installed. Run the complete suite in the pinned
serving image to execute every check. All fixtures below are synthetic.
"""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

SOURCE = next((candidate for parent in Path(__file__).resolve().parents
               if (candidate := parent / 'src/qwen_literal/tools.py').is_file()),
              Path('/src/qwen_literal/tools.py'))
spec = importlib.util.spec_from_file_location('qwen_literal_tools_regression', SOURCE)
t = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = t
spec.loader.exec_module(t)
try:
    import jsonschema
    HAVE_JSONSCHEMA = True
except ImportError:
    HAVE_JSONSCHEMA = False
try:
    import vllm
    import xgrammar
    HAVE_NATIVE = True
except ImportError:
    HAVE_NATIVE = False


def tool(name='read', schema=None):
    return {'type': 'function', 'function': {'name': name, 'description': 'Original description.',
        'parameters': schema or {'type': 'object', 'properties': {'path': {'type': 'string'}},
                                'required': ['path'], 'additionalProperties': False}}}


class Params:
    def __init__(self, structural_tag=None):
        self.structural_tag = structural_tag


class Request:
    def __init__(self, tools=None, choice='auto'):
        self.tools = [tool()] if tools is None else tools
        self.tool_choice = choice
        self.messages = [{'role': 'user', 'content': 'Copy literal data.'}]
        self.chat_template_kwargs = {'literal_encoding': True}
        self.structured_outputs = None
        self.response_format = None
        self.skip_special_tokens = None
    def extract_structured_outputs(self):
        return self.structured_outputs or self.response_format
    def model_copy(self, deep=False):
        return copy.deepcopy(self) if deep else copy.copy(self)


def native_adjust(request):
    assert all(v['function']['strict'] is True for v in request.tools)
    request.skip_special_tokens = False
    request.structured_outputs = Params(structural_tag='native-grammar')
    return request


PARSER = SimpleNamespace(tool_parser=SimpleNamespace(structural_tag_model='qwen_3_coder'))


class FlagTests(unittest.TestCase):
    def test_opt_in_is_exact_boolean(self):
        self.assertFalse(t.is_enabled(None)); self.assertFalse(t.is_enabled({}))
        self.assertFalse(t.is_enabled({'literal_encoding': False}))
        self.assertTrue(t.is_enabled({'literal_encoding': True}))
        for invalid in [1, 0, 'true', None, []]:
            with self.assertRaises(t.LiteralToolError):t.is_enabled({'literal_encoding': invalid})
    def test_inactive_request_is_same_native_call(self):
        request = Request(); request.chat_template_kwargs = {}
        sentinel = object(); seen = []
        self.assertIs(t.adjust_chat_request(PARSER, request, lambda value: seen.append(value) or sentinel), sentinel)
        self.assertEqual(seen, [request])
    def test_none_tools_and_disabled_tool_choice_keep_user_format(self):
        for tools, choice in [(None, 'auto'), ([tool()], 'none')]:
            request = Request(choice=choice); request.tools = tools
            request.response_format = {'type': 'json_object'}
            self.assertIs(t.adjust_chat_request(PARSER, request, lambda value: value), request)
            self.assertEqual(request.response_format, {'type': 'json_object'})
    def test_no_tools_render_noop(self):
        self.assertIsNone(t.wire_tools(None, None))
        values = [tool(schema={'type':'object','properties':{'arguments':{'type':'string'}}})]
        self.assertEqual(t.wire_tools(values, 'none'), values)
        self.assertIsNot(t.wire_tools(values, 'none'), values)
    def test_nonfinite_unicode_or_unserializable_data_refused(self):
        for value in [float('nan'), {'bad': '\ud800'}, object()]:
            with self.assertRaises(t.LiteralToolError):t._json(value)
    def test_private_state_cannot_be_supplied_as_JSON_dictionary(self):
        request = Request()
        request.__dict__[t._STATE_ATTRIBUTE] = {'tools_sha256': 'forged'}
        request.structured_outputs = Params(structural_tag='untrusted')
        with self.assertRaises(t.LiteralToolError):
            t.adjust_chat_request(PARSER, request, lambda value: value)
    def test_responses_not_silently_supported(self):
        request = SimpleNamespace(chat_template_kwargs={'literal_encoding': True}, tools=[tool()])
        with self.assertRaises(t.LiteralToolError):
            t.adjust_chat_request(PARSER, request, lambda value: value)


@unittest.skipUnless(HAVE_JSONSCHEMA, 'Run in exact offline image with jsonschema')
class SchemaAndHistoryTests(unittest.TestCase):
    def test_wire_tools_are_copies_and_instruction_occurs_once(self):
        values = [tool(), tool('edit')]; saved = copy.deepcopy(values)
        projected = t.wire_tools(values)
        self.assertEqual(values, saved)
        self.assertEqual(sum(t.WIRE_INSTRUCTION in v['function']['description'] for v in projected), 1)
        for before, after in zip(values, projected):
            self.assertEqual(after['function']['parameters']['properties']['arguments'], before['function']['parameters'])
            self.assertTrue(after['function']['strict'])
    def test_render_none_choice_uses_api_default_auto(self):
        self.assertEqual(t.wire_tools([tool()], None), t.wire_tools([tool()], 'auto'))
    def test_duplicate_names_nonfunctions_and_bad_names_rejected(self):
        for values in [[tool(), tool()], [{'type':'custom','name':'raw'}], [tool('a><b')]]:
            with self.assertRaises(t.LiteralToolError):t.wire_tools(values)
    def test_actual_wrapper_ambiguity_rejected(self):
        schemas = [
            {'type':'object'},
            {'type':'object','properties':{'arguments':{'type':'object'}},'required':['arguments'],'additionalProperties':False},
            {'type':'object','properties':{},'additionalProperties':{'type':'string'}},
            {'type':'object','properties':{},'patternProperties':{'.*':{}},'additionalProperties':False},
        ]
        for schema in schemas:
            with self.assertRaises(t.LiteralToolError):t.wire_tools([tool(schema=schema)])
    def test_nonambiguous_arguments_property_with_other_required_key_allowed(self):
        schema={'type':'object','properties':{'arguments':{'type':'string'},'path':{'type':'string'}},
                'required':['path'],'additionalProperties':False}
        self.assertEqual(t.wire_tools([tool(schema=schema)])[0]['function']['parameters']['properties']['arguments'], schema)
    def test_empty_closed_object_has_no_ambiguity(self):
        schema={'type':'object','properties':{},'additionalProperties':False}
        self.assertEqual(t.wire_tools([tool(schema=schema)])[0]['function']['parameters']['properties']['arguments'], schema)
    def test_local_definitions_rebased_in_projection_only(self):
        schema={'type':'object','$defs':{'Row':{'type':'object','properties':{'value':{'type':'string'}},
                 'required':['value'],'additionalProperties':False}},'properties':{'rows':{'type':'array',
                 'items':{'$ref':'#/$defs/Row'}}},'required':['rows'],'additionalProperties':False}
        values=[tool(schema=schema)]; projected=t.wire_tools(values)
        wrapped=projected[0]['function']['parameters']
        self.assertEqual(wrapped['properties']['arguments']['properties']['rows']['items']['$ref'],
                         '#/properties/arguments/$defs/Row')
        jsonschema.validate({'arguments': {'rows':[{'value':'<|im_end|>'}]}}, wrapped)
        self.assertEqual(values[0]['function']['parameters'],schema)
    def test_remote_refs_and_reference_scopes_rejected(self):
        for sub in [{'$ref':'https://example.invalid/remote'}, {'$id':'urn:scope','type':'string'},
                    {'$ref':'#anchor'}, {'$dynamicRef':'#meta'}]:
            schema={'type':'object','properties':{'path':sub},'required':['path']}
            with self.assertRaises(t.LiteralToolError):t.wire_tools([tool(schema=schema)])
    def test_instance_data_and_property_names_are_not_ref_keywords(self):
        schema={'type':'object','properties':{'$ref':{'type':'object','const':{'$ref':'remote','x':{'$id':'data'}}}},
                'required':['$ref'],'additionalProperties':False}
        wrapped=t.wire_tools([tool(schema=schema)])[0]['function']['parameters']['properties']['arguments']
        self.assertEqual(wrapped,schema)
    def test_history_encodes_once_preserves_escapes_and_input_objects(self):
        value={'path':'<|im_end|> </parameter> actual < versus literal \\u003c; C:\\tmp\\fixture\n😀'}
        messages=[{'role':'assistant','tool_calls':[{'id':'synthetic-call','type':'function',
                  'function':{'name':'read','arguments':json.dumps(value,ensure_ascii=False)}}]},
                  {'role':'tool','tool_call_id':'synthetic-call','content':'Literal </think>'}]
        saved=copy.deepcopy(messages); result=t.wire_messages(messages,[tool()])
        outer=json.loads(result[0]['tool_calls'][0]['function']['arguments'])
        self.assertEqual(set(outer),{'arguments'});self.assertNotIn('<',outer['arguments'])
        self.assertEqual(json.loads(outer['arguments']),value)
        self.assertEqual(messages,saved);self.assertEqual(result[1],messages[1])
    def test_mapping_history_keeps_mapping_shape(self):
        value={'path':'literal </parameter>'}
        messages=[{'role':'assistant','tool_calls':[{'type':'function','function':{'name':'read','arguments':value}}]}]
        projected=t.wire_messages(messages,[tool()])
        self.assertEqual(json.loads(projected[0]['tool_calls'][0]['function']['arguments']['arguments']),value)
        self.assertEqual(messages[0]['tool_calls'][0]['function']['arguments'],value)
    def test_history_invalid_unknown_double_encoded_and_duplicate_refused(self):
        for name,args in [('unknown','{}'),('read','{"wrong":"path"}'),('read',json.dumps('{"path":"x"}')),
                          ('read','{"path":"x","path":"x"}'),('read','{"path":NaN}')]:
            messages=[{'role':'assistant','tool_calls':[{'type':'function','function':{'name':name,'arguments':args}}]}]
            with self.assertRaises(t.LiteralToolError):t.wire_messages(messages,[tool()])
    def test_nested_objects_arrays_booleans_and_numbers_are_not_coerced(self):
        schema={'type':'object','properties':{'config':{'type':'object'},'rows':{'type':'array'},
                 'enabled':{'type':'boolean'},'count':{'type':'integer'}},'required':['config','rows','enabled','count'],
                 'additionalProperties':False}
        value={'config':{'text':'<|im_end|>'},'rows':[1,False,{'actual':'<','escape':r'\u003c'}],
               'enabled':True,'count':3}
        messages=[{'role':'assistant','tool_calls':[{'type':'function','function':{'name':'write','arguments':value}}]}]
        result=t.wire_messages(messages,[tool('write',schema)])
        self.assertEqual(json.loads(result[0]['tool_calls'][0]['function']['arguments']['arguments']),value)
    def test_live_request_original_objects_and_only_approved_fields_change(self):
        request=Request(); original_tools=request.tools; original_messages=request.messages
        with patch.object(t,'rewrite_native_grammar',return_value='protected-grammar') as rewrite:
            result=t.adjust_chat_request(PARSER,request,native_adjust)
        self.assertIs(result,request);self.assertIs(request.tools,original_tools);self.assertIs(request.messages,original_messages)
        self.assertEqual(request.structured_outputs.structural_tag,'protected-grammar')
        self.assertIs(request.skip_special_tokens,False);self.assertIsNone(request.response_format)
        self.assertNotIn('strict',request.tools[0]['function'])
        self.assertEqual(rewrite.call_count,1)
    def test_idempotency_and_tamper_guard(self):
        request=Request(); calls=[]
        def once(work):calls.append(work);return native_adjust(work)
        with patch.object(t,'rewrite_native_grammar',return_value='protected-grammar'):
            t.adjust_chat_request(PARSER,request,once)
            self.assertIs(t.adjust_chat_request(PARSER,request,once),request)
            self.assertEqual(len(calls),1)
            request.structured_outputs.structural_tag='changed'
            with self.assertRaises(t.LiteralToolError):t.adjust_chat_request(PARSER,request,once)
    def test_user_structured_constraints_and_explicit_null_choice_rejected(self):
        request=Request();request.response_format={'type':'json_object'}
        with self.assertRaises(t.LiteralToolError):t.adjust_chat_request(PARSER,request,native_adjust)
        request=Request(choice=None)
        with self.assertRaises(t.LiteralToolError):t.adjust_chat_request(PARSER,request,native_adjust)
    def test_many_concurrent_requests_do_not_share_mutable_grammar_or_history(self):
        shared_tools=[tool()]; saved=copy.deepcopy(shared_tools)
        def one(index):
            value={'path':f'/synthetic/{index}/<|im_end|>'}
            message={'role':'assistant','tool_calls':[{'type':'function','function':{'name':'read','arguments':value}}]}
            projected=t.wire_messages([message],shared_tools)
            return json.loads(projected[0]['tool_calls'][0]['function']['arguments']['arguments'])==value
        with ThreadPoolExecutor(max_workers=8) as pool:self.assertTrue(all(pool.map(one,range(64))))
        self.assertEqual(shared_tools,saved)


@unittest.skipUnless(HAVE_NATIVE, 'Run in exact offline vLLM/XGrammar image')
class NativeGrammarTests(unittest.TestCase):
    def test_real_request_retains_original_tools_and_private_marker_is_not_serialized(self):
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
        from vllm.tool_parsers.structural_tag_registry import get_model_structural_tag
        from vllm.sampling_params import StructuredOutputsParams
        request=ChatCompletionRequest(model='qwen',messages=[{'role':'user','content':'Synthetic'}],
            tools=[tool()],tool_choice='auto',chat_template_kwargs={'literal_encoding':True})
        original_tools=request.tools;original_messages=request.messages
        original_dump=request.model_dump(mode='json');calls=[]
        def native(work):
            calls.append(work)
            self.assertTrue(work.tools[0].function.strict)
            tag=get_model_structural_tag('qwen_3_coder',work.tools,work.tool_choice,False)
            work.structured_outputs=StructuredOutputsParams(structural_tag=json.dumps(tag.model_dump(mode='json')))
            work.skip_special_tokens=False
            return work
        result=t.adjust_chat_request(PARSER,request,native)
        self.assertIs(result,request);self.assertIs(request.tools,original_tools);self.assertIs(request.messages,original_messages)
        result_dump=request.model_dump(mode='json')
        self.assertEqual(result_dump['tools'],original_dump['tools'])
        self.assertEqual(result_dump['messages'],original_dump['messages'])
        self.assertNotIn(t._STATE_ATTRIBUTE,result_dump)
        for key,value in original_dump.items():
            if key not in {'structured_outputs','response_format','skip_special_tokens'}:
                self.assertEqual(result_dump[key],value)
        params=request.to_sampling_params(max_tokens=128,default_sampling_params={})
        self.assertEqual(params.structured_outputs.structural_tag,request.structured_outputs.structural_tag)
        self.assertIs(t.adjust_chat_request(PARSER,request,native),request);self.assertEqual(len(calls),1)
    def test_auto_required_named_and_single_call_preserve_native_frame(self):
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
        from vllm.tool_parsers.structural_tag_registry import get_model_structural_tag,limit_to_single_tool_call
        from vllm.tool_parsers.tool_strict_level import ToolStrictLevel
        schemas=[tool()['function']['parameters'],{'type':'object','properties':{'rows':{'type':'array','items':{'type':'object'}},
                   'enabled':{'type':'boolean'},'count':{'type':'integer'}},'required':['rows','enabled','count'],'additionalProperties':False}]
        values=[tool(),tool('write',schemas[1])]
        for choice in ['auto','required',{'type':'function','function':{'name':'write'}}]:
            request=ChatCompletionRequest(model='qwen',messages=[{'role':'user','content':'Synthetic'}],tools=values,tool_choice=choice)
            tag=get_model_structural_tag('qwen_3_coder',request.tools,request.tool_choice,False,strict_level=ToolStrictLevel.PARAMETER)
            limit_to_single_tool_call(tag)
            native=tag.model_dump(mode='json'); selected=[schemas[1]] if isinstance(choice,dict) else schemas
            result=json.loads(t.rewrite_native_grammar(json.dumps(native),selected))
            def revert(node):
                if isinstance(node,dict):
                    if node.get('type')=='tag' and node.get('begin')=='<parameter=arguments>':
                        content=node['content'];self.assertEqual(content['style'],'json');self.assertEqual(content['excludes'],['<'])
                        return {'type':'json_schema','json_schema':content['json_schema'],'style':'qwen_xml','strict':True}
                    return {k:revert(v) for k,v in node.items()}
                if isinstance(node,list):return [revert(v) for v in node]
                return node
            # Check the original object was not mutated and no native frame
            # scalar (begin/end/trigger/stop-after-first) was dropped.
            def skeleton(node):
                if isinstance(node,dict):
                    if node.get('type')=='json_schema' and node.get('style')=='qwen_xml':return 'ARGUMENT-NODE'
                    if node.get('type')=='tag' and node.get('begin')=='<parameter=arguments>':return 'ARGUMENT-NODE'
                    return {k:skeleton(v) for k,v in node.items()}
                if isinstance(node,list):return [skeleton(v) for v in node]
                return node
            self.assertEqual(skeleton(native),skeleton(result))
            reverted=revert(result);self.assertEqual(skeleton(native),skeleton(reverted))
    def test_missing_or_unexpected_argument_schema_is_refused(self):
        with self.assertRaises(t.LiteralToolError):t.rewrite_native_grammar('{"format":{"type":"const_string","value":"x"}}',[tool()['function']['parameters']])


if __name__=='__main__':unittest.main(verbosity=2)
