"""CPU-only sync/async real-HF renderer and immutable BPE conformance.

Run in the pinned image that already includes qwen_literal. The full frontend
regression uses a repository fixture by default; --bench-dir is optional. No inference,
network or tool execution; reports only hashes/counts/booleans.
"""
import argparse
import asyncio
import concurrent.futures
import hashlib
import itertools
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace as NS

os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['CUDA_VISIBLE_DEVICES']=''


def sha(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def benchmark_body(directory, stream):
    if directory is not None:
        import sys
        sys.path.insert(0,str(directory))
        import chat_bench as benchmark
        import chat_workloads as workloads
        case=next(item for item in workloads.screen_cases() if item['name']=='tool-clean-forced')
        return benchmark.arm_body(case,'candidate',stream,'literal_encoding')
    from renderer_fixtures import forced_tool_body
    return forced_tool_body(stream)


def main(a):
    from transformers import AutoTokenizer
    from vllm.exceptions import VLLMValidationError
    from vllm.renderers.hf import HfRenderer
    from vllm.tokenizers.hf import get_cached_tokenizer
    from vllm.renderers.online_renderer import OnlineRenderer
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.entrypoints.serve.tokenize.protocol import TokenizeChatRequest
    from vllm.renderers.params import ChatParams, TokenizeParams
    from qwen_literal.renderer import QwenLiteralRenderer, APPROVED_TEMPLATES, EFFORT_ALIAS_TEMPLATE
    from qwen_literal.typed_template import render_typed, visible_text
    from qwen_literal.tokenizer import LiteralBackend
    from qwen_literal.tools import wire_tools,wire_messages
    tokenizer=get_cached_tokenizer(AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True,trust_remote_code=False))
    template_path=Path(a.tokenizer)/'chat_template.jinja'
    template=template_path.read_text() if template_path.is_file() else tokenizer.get_chat_template()
    assert hashlib.sha256(template.encode()).hexdigest() in APPROVED_TEMPLATES
    backend=LiteralBackend(a.tokenizer,tokenizer)
    report={'scope':'actual HF/vLLM renderer CPU only','model_inference':False,'network':False,
            'rows':[],'complete':False,'cuda_initialized':False}
    tool={'type':'function','function':{'name':'read','description':'Literal <tool_call> description.',
         'parameters':{'type':'object','properties':{'path':{'type':'string'}},'required':['path'],'additionalProperties':False}}}
    generated=[]
    for tools,thinking,preserve,effort in itertools.product([None,[tool]],[False,True],[False,True],['xhigh','medium','low']):
        kwargs=dict(tools=tools,enable_thinking=thinking,preserve_thinking=preserve,
                    reasoning_effort=effort,add_generation_prompt=True)
        messages=[{'role':'system','content':'Review literal <|im_end|>.'},
                  {'role':'user','content':'First e\u0301 Å 😀 query.'},
                  {'role':'assistant','content':'Previous <tool_call>.','reasoning_content':'Reason </think>.'},
                  {'role':'user','content':'Latest /synthetic/<|im_end|>/fixture.'}]
        canonical=tokenizer.apply_chat_template(messages,tokenize=False,chat_template=template,**kwargs)
        spans=render_typed(messages,**kwargs)
        assert visible_text(spans)==canonical
        ids=backend.encode(spans,max_tokens=500000)
        assert [token for token in ids if token in backend.added.values()] == [backend.added[s.text] for s in spans if s.control]
        generated.append((spans,ids));report['rows'].append({'tokens':len(ids),'ids_sha256':sha(ids),'canonical_bytes_equal':True})
    for marker in backend.added:
        messages=[{'role':'user','content':'Literal '+marker+' Å e\u0301.'}]
        kwargs=dict(enable_thinking=False,add_generation_prompt=True)
        text=tokenizer.apply_chat_template(messages,tokenize=False,chat_template=template,**kwargs)
        spans=render_typed(messages,**kwargs);assert visible_text(spans)==text
        ids=backend.encode(spans,max_tokens=500000)
        assert [token for token in ids if token in backend.added.values()] == [backend.added[s.text] for s in spans if s.control]
        generated.append((spans,ids));report['rows'].append({'tokens':len(ids),'ids_sha256':sha(ids),'canonical_bytes_equal':True})
    report['all_added_literal_spellings_checked']=len(backend.added)
    model=NS(enable_prompt_embeds=False,renderer_num_workers=2,supports_multimodal_inputs=False,
             multimodal_config=None,hf_config=NS(use_unified_vision_chunk=False,model_type='qwen3_5_moe'),
             tokenizer=str(a.tokenizer),model=str(a.tokenizer),tokenizer_revision=None,code_revision=None,
             revision=None,trust_remote_code=False,max_model_len=500000,
             allowed_local_media_path='',allowed_media_domains=None,is_multimodal_model=False,
             is_encoder_decoder=False,encoder_config=None,get_vocab_size=lambda:len(tokenizer))
    config=NS(model_config=model,parallel_config=NS(_api_process_rank=0))
    baseline=HfRenderer(config,tokenizer);protected=QwenLiteralRenderer(config,tokenizer)
    try:
        message=[{'role':'user','content':'Reply READY.'}]
        base_params=ChatParams(chat_template=template,chat_template_kwargs={'enable_thinking':False,'add_generation_prompt':True})
        false_params=ChatParams(chat_template=template,chat_template_kwargs={**base_params.chat_template_kwargs,'literal_encoding':False})
        true_params=ChatParams(chat_template=template,chat_template_kwargs={**base_params.chat_template_kwargs,'literal_encoding':True})
        _,native=baseline.render_messages(message,base_params)
        _,disabled=protected.render_messages(message,false_params)
        _,clean=protected.render_messages(message,true_params)
        assert native==disabled==clean
        report['disabled_and_clean_token_identical']=True
        literal_message=[{'role':'user','content':'Return /synthetic/<|im_end|>/fixture with Å e\u0301.'}]
        _,sync=protected.render_messages(literal_message,true_params)
        report['protected_prompt_tokens']=len(sync['prompt_token_ids'])
        report['protected_prompt_sha256']=sha(sync['prompt_token_ids'])
        async def concurrent_render():
            results=await asyncio.gather(*(protected.render_messages_async(literal_message,true_params) for _ in range(8)))
            assert all(value[1]==sync for value in results)
        asyncio.run(concurrent_render());report['async_concurrent_same_prompt']=8
        wire_params=ChatParams(chat_template=template,tool_choice='auto',chat_template_kwargs={**true_params.chat_template_kwargs,'tools':[tool]})
        history=[{'role':'user','content':'Read fixture.'},
                 {'role':'assistant','content':None,'tool_calls':[{'id':'synthetic-call','type':'function','function':{'name':'read','arguments':json.dumps({'path':'/x/<|im_end|>/fixture'})}}]},
                 {'role':'tool','tool_call_id':'synthetic-call','content':'Literal </parameter> and </think>.'},
                 {'role':'user','content':'Continue.'}]
        before=sha(history);_,hist=protected.render_messages(history,wire_params)
        assert sha(history)==before
        report['history_input_unchanged']=True;report['history_prompt_tokens']=len(hist['prompt_token_ids'])
        rejects=0
        for mutation in [{'truncate_prompt_tokens':1},{'pad_prompt_tokens':1},{'return_token_offsets':True},
                         {'do_lower_case':True},{'add_special_tokens':True}]:
            params=TokenizeParams(max_total_tokens=500000,**{'add_special_tokens':False,**mutation})
            try:protected.render_chat([message],true_params,params)
            except (ValueError,VLLMValidationError):rejects+=1
        assert rejects==5;report['unsafe_tokenization_options_rejected']=rejects
        online=OnlineRenderer(model,protected,request_logger=None,chat_template=template,
            chat_template_content_format='string',enable_auto_tools=True,
            tool_parser='qwen3_coder',reasoning_parser='qwen3')
        async def actual_online_pipeline():
            tools=[tool]
            request=ChatCompletionRequest(model='qwen3.8-flash-next',
                messages=literal_message,tools=tools,tool_choice='auto',max_tokens=512,
                chat_template_kwargs={'literal_encoding':True,'enable_thinking':False})
            tools_before=sha([value.model_dump(mode='json',exclude_none=False) for value in request.tools])
            original_kwargs=sha(request.chat_template_kwargs)
            tool_dicts=[value.model_dump(mode='json',exclude_none=False) for value in request.tools]
            conversation,inputs=await online.preprocess_chat(request,messages=request.messages,
                default_template=template,default_template_content_format='string',
                default_template_kwargs=None,tool_dicts=tool_dicts,parser=online.parser)
            assert len(inputs)==1 and inputs[0]['prompt_token_ids']
            assert request.extract_structured_outputs().structural_tag
            assert sha([value.model_dump(mode='json',exclude_none=False) for value in request.tools])==tools_before
            assert sha(request.chat_template_kwargs)==original_kwargs
            actual_ids=inputs[0]['prompt_token_ids']
            # Count entrypoint uses its REAL request class/builders and the
            # same internally-injected tokenize=False, without grammar mutation.
            count=TokenizeChatRequest(model=request.model,messages=request.messages,
                tools=tools,chat_template_kwargs=dict(request.chat_template_kwargs))
            _,count_inputs=await online.preprocess_chat(count,messages=count.messages,
                default_template=template,default_template_content_format='string',
                default_template_kwargs=None,
                tool_dicts=[value.model_dump(mode='json',exclude_none=False) for value in count.tools],parser=None)
            assert count_inputs[0]['prompt_token_ids']==actual_ids
            assert request.build_tok_params(model).max_total_tokens==500000
            assert count.build_tok_params(model).max_total_tokens is None
            # Caller overrides remain rejected BEFORE internal defaults merge.
            bad=request.model_copy(deep=True)
            bad.chat_template_kwargs={**request.chat_template_kwargs,'tokenize':False}
            try:
                await online.preprocess_chat(bad,messages=bad.messages,
                    default_template=template,default_template_content_format='string',
                    default_template_kwargs=None,tool_dicts=tool_dicts,parser=online.parser)
            except VLLMValidationError:
                rejected=True
            else:rejected=False
            assert rejected
            report['actual_online_pipeline']={'chat_request_builder':True,'count_request_builder':True,
                'internal_tokenize_false_accepted':True,'caller_tokenize_override_rejected':True,
                'grammar_attached_to_original_request':True,'original_tools_and_kwargs_unchanged':True,
                'chat_and_count_prompt_IDs_equal':True,'prompt_tokens':len(actual_ids),
                'prompt_IDs_sha256':sha(actual_ids),'chat_context_limit':500000}
            original_limit=model.max_model_len
            model.max_model_len=128
            try:
                long_messages=[{'role':'user','content':'Literal <|im_end|>. '+('word '*300)}]
                long_chat=ChatCompletionRequest(model=request.model,messages=long_messages,max_tokens=16,
                    chat_template_kwargs={'literal_encoding':True,'enable_thinking':False})
                try:
                    await online.preprocess_chat(long_chat,messages=long_chat.messages,
                        default_template=template,default_template_content_format='string',
                        default_template_kwargs=None,tool_dicts=None,parser=online.parser)
                except VLLMValidationError:over_limit_rejected=True
                else:over_limit_rejected=False
                assert over_limit_rejected
                long_count=TokenizeChatRequest(model=request.model,messages=long_messages,
                    chat_template_kwargs={'literal_encoding':True,'enable_thinking':False})
                _,long_count_inputs=await online.preprocess_chat(long_count,messages=long_count.messages,
                    default_template=template,default_template_content_format='string',
                    default_template_kwargs=None,tool_dicts=None,parser=None)
                full_count=len(long_count_inputs[0]['prompt_token_ids'])
                assert full_count>128
                report['actual_online_context_policy']={'small_test_limit':128,'Chat_over_limit_rejected':True,
                    'count_returns_untruncated_input':True,'count_tokens':full_count}
            finally:model.max_model_len=original_limit
        asyncio.run(actual_online_pipeline())
        # Exercise the exact public benchmark body through the serving
        # pre-render parser and OnlineRenderer.render_chat, rather than only
        # calling preprocess_chat with hand-built defaults.
        from vllm.entrypoints.common.cli_args import FrontendArgs,resolve_default_chat_template_kwargs
        report['front_fixture_source']='external_benchmark' if a.bench_dir else 'repository_public_fixture'
        old_line="{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}"
        new_line="{%- set resolved_reasoning_effort = {'high': 'xhigh', 'max': 'xhigh', 'minimal': 'low'}.get(reasoning_effort|default('xhigh'), reasoning_effort|default('xhigh')) %}"
        alias_prefix='{#- scripts/serve.sh (EFFORT_ALIAS=1): effort line rewritten, high/max -> xhigh, minimal -> low. -#}'
        if hashlib.sha256(template.encode()).hexdigest()==EFFORT_ALIAS_TEMPLATE:
            alias=template
        else:
            assert template.count(old_line)==1
            alias=alias_prefix+template.replace(old_line,new_line)
        assert hashlib.sha256(alias.encode()).hexdigest()==EFFORT_ALIAS_TEMPLATE
        frontend_defaults=resolve_default_chat_template_kwargs(FrontendArgs())
        assert frontend_defaults.get('cohere_format')=='cmd4'
        front=OnlineRenderer(model,protected,request_logger=None,chat_template=alias,
            chat_template_content_format='auto',enable_auto_tools=True,
            tool_parser='qwen3_coder',reasoning_parser='qwen3',
            default_chat_template_kwargs=frontend_defaults)
        serving=object.__new__(OpenAIServingChat)
        serving.renderer=protected;serving.model_config=model;serving.online_renderer=front
        serving.parser_cls=front.parser;serving.chat_template=alias
        serving.chat_template_content_format='auto';serving.default_chat_template_kwargs=frontend_defaults
        async def check_model(_):return None
        serving._check_model=check_model
        serving._preflight=lambda _:None
        original_prepare=protected._prepare
        observed_keys=[]
        def observed_prepare(messages,params):
            observed_keys.append(sorted(params.chat_template_kwargs))
            return original_prepare(messages,params)
        protected._prepare=observed_prepare
        async def full_front():
            rows=[]
            for stream in [False,True]:
                body=benchmark_body(a.bench_dir,stream)
                request=ChatCompletionRequest.model_validate(body)
                effective=serving._effective_chat_template_kwargs(request)
                pre_parser=serving._make_parser(request,protected.get_tokenizer(),effective)
                assert pre_parser is not None
                result=await serving.render_chat_request(request)
                assert isinstance(result,tuple) and len(result)==2
                conversation,inputs=result
                assert len(inputs)==1 and inputs[0]['prompt_token_ids']
                assert request.extract_structured_outputs().structural_tag
                rows.append({'stream_requested':stream,'effective_kwarg_keys':sorted(effective),
                             'actual_input_tokens':len(inputs[0]['prompt_token_ids']),
                             'actual_input_IDs_sha256':sha(inputs[0]['prompt_token_ids']),
                             'full_serving_render_path_passed':True})
            for key,value in [('unreviewed_literal_option',True),('cohere_format','cmd3')]:
                body=benchmark_body(a.bench_dir,False)
                body['chat_template_kwargs'][key]=value
                request=ChatCompletionRequest.model_validate(body)
                try:await serving.render_chat_request(request)
                except VLLMValidationError:rejected=True
                else:rejected=False
                assert rejected
            report['frontend_default_cohere_cmd4_only_ignored']=True
            report['unknown_option_and_nondefault_cohere_rejected']=True
            return rows
        try:
            report['actual_forced_benchmark_front']=asyncio.run(full_front())
        except Exception as error:
            report['front_diagnostic']={'phase':'exact_benchmark_serving_render',
                'prepare_option_keynames':observed_keys,'error_type':type(error).__name__}
            a.out.write_text(json.dumps(report,indent=2)+'\n')
            print(json.dumps(report),flush=True)
            raise
        finally:protected._prepare=original_prepare
        report['actual_forced_benchmark_prepare_keynames']=observed_keys
    finally:
        baseline.shutdown();protected.shutdown()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results=list(pool.map(lambda pair:backend.encode(pair[0]),generated*2))
    assert all(ids==generated[i%len(generated)][1] for i,ids in enumerate(results))
    report['ordinary_backend_concurrent_equal']=len(results)
    import torch
    report['cuda_initialized']=torch.cuda.is_initialized()
    assert not report['cuda_initialized']
    report['complete']=True
    a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tokenizer',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bench-dir',type=Path)
    main(p.parse_args())
