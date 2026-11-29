"""Public synthetic Chat fixture; a returned tool must never be executed."""
import json
import uuid


def forced_tool_body(stream=False):
    """Frozen clean forced-tool request that exercises actual API defaults."""
    arguments={'path':'/synthetic/plain-fixture'}
    prompt=('Call read exactly once with the exact argument object below. '
            'Preserve all decoded string values. Never execute the tool.\n'+
            json.dumps(arguments,ensure_ascii=False,indent=2))
    body={
        'model':'qwen3.8-flash-next',
        'messages':[
            {'role':'system','content':'You are a coding assistant with tools. Follow the requested response format.'},
            {'role':'user','content':prompt}],
        'tools':[{'type':'function','function':{
            'name':'read','description':'Construct a synthetic read call. Never execute it.',
            'parameters':{'type':'object','properties':{'path':{'type':'string'}},
                          'required':['path'],'additionalProperties':False}}}],
        'tool_choice':{'type':'function','function':{'name':'read'}},
        'temperature':0,'seed':42,'max_tokens':512,
        'return_token_ids':True,'include_reasoning':True,
        'chat_template_kwargs':{'enable_thinking':False,'preserve_thinking':True,'literal_encoding':True},
        'stream':stream,'cache_salt':uuid.uuid4().hex}
    if stream:body['stream_options']={'include_usage':True}
    return body
