"""Actual installed registry/hooks contracts, without a model or network."""
import asyncio
import json
from types import SimpleNamespace as NS


def main():
    from vllm.renderers.hf import HfRenderer
    from vllm.renderers.online_renderer import OnlineRenderer
    from vllm.parser.abstract_parser import DelegatingParser
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.serve.tokenize.protocol import TokenizeChatRequest
    from vllm.exceptions import VLLMValidationError
    import qwen_literal
    from qwen_literal.hooks import install_hooks, validate_preprocessing, requested, _guard
    from vllm.plugins import load_general_plugins
    from importlib.metadata import entry_points

    before = (HfRenderer.render_messages, OnlineRenderer.preprocess_chat, DelegatingParser.adjust_request)
    assert any(e.name=='qwen_literal_dgx' for e in entry_points(group='vllm.general_plugins'))
    load_general_plugins()
    qwen_literal.register(); qwen_literal.register()
    after = (HfRenderer.render_messages, OnlineRenderer.preprocess_chat, DelegatingParser.adjust_request)
    assert before == after
    cls = RENDERER_REGISTRY.load_renderer_cls('qwen_literal')
    optional = NS(renderer=object.__new__(cls))
    ordinary = NS(renderer=object.__new__(HfRenderer))
    request = ChatCompletionRequest(model='synthetic', messages=[{'role':'user','content':'x'}],
                                    chat_template_kwargs={'literal_encoding':True})
    validate_preprocessing(optional, request)
    rejected = []
    def reject(name, action, errors=(ValueError, VLLMValidationError)):
        try:action()
        except errors:rejected.append(name)
        else:raise AssertionError(name + '_accepted')
    reject('ordinary_renderer', lambda: validate_preprocessing(ordinary, request))
    for key, value in [('truncate_prompt_tokens',1),('kv_transfer_params',{'prompt_token_ids':[248046]})]:
        copy=request.model_copy(deep=True,update={key:value})
        reject(key,lambda copy=copy:validate_preprocessing(optional,copy))
    for key in ['tools','tokenize','return_dict','return_tensors']:
        copy=request.model_copy(deep=True,update={'chat_template_kwargs':{'literal_encoding':True,key:False}})
        reject('override_'+key,lambda copy=copy:validate_preprocessing(optional,copy))
    bad=request.model_copy(deep=True,update={'chat_template_kwargs':{'literal_encoding':'true'}})
    reject('non_boolean',lambda:requested(bad))
    count=TokenizeChatRequest(model='synthetic',messages=[{'role':'user','content':'x'}],
                              chat_template_kwargs={'literal_encoding':True})
    validate_preprocessing(optional,count)
    inactive=request.model_copy(deep=True,update={'chat_template_kwargs':{'literal_encoding':False}})
    validate_preprocessing(ordinary,inactive)
    reject('source_drift',lambda:_guard(lambda:None,'adjust_request'),(RuntimeError,))
    install_hooks(); installed=(OnlineRenderer.preprocess_chat,DelegatingParser.adjust_request)
    install_hooks(); assert installed==(OnlineRenderer.preprocess_chat,DelegatingParser.adjust_request)
    assert HfRenderer.render_messages is before[0]
    reject('server_default',lambda:asyncio.run(OnlineRenderer.preprocess_chat(
        optional,inactive,[],default_template_kwargs={'literal_encoding':True})))
    import torch
    assert not torch.cuda.is_initialized()
    print(json.dumps({'complete':True,'default_functions_unchanged_by_plugin_registration':True,
                      'installed_entry_point_discovered_and_loaded':True,
                      'guard_rejections':rejected,'Chat_and_token_count_guard_passed':True,
                      'optional_hook_installation_idempotent':True,'cuda_initialized':False}))


if __name__=='__main__':main()
