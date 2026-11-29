"""Model-free, stdlib-only reproduction of a stripped-EOS anchor collision.

Usage: python3 repro_scanner.py PATH_TO_VLLM_TOKEN_ID_SCANNER.py
Uses a minimal vocabulary fixture, not a model or tokenizer download. The
fixture IDs and spellings were checked with the actual GX10 tokenizer.
No generation, model weights, private history, or network is needed.
Exit 1 means the byte/channel invariance assertion failed (bug reproduced).
"""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path

VOCAB={1596:'We',4123:' discuss',220:' ',27:'<',91:'|',316:'im',62:'_',400:'end',29:'>',1532:' here',13:'.',198:'\n',248069:'</think>',271:'\n\n',19:'4',248046:'<|im_end|>'}
IDS=[1596,4123,220,27,91,316,62,400,91,29,1532,13,198,248069,271,19]
EXPECTED_REASONING='We discuss <|im_end|> here.\n'
EXPECTED_CONTENT='\n\n4'

class FixtureTokenizer:
 def decode(self,ids):return ''.join(VOCAB[i] for i in ids)

def load(path):
 spec=importlib.util.spec_from_file_location('scanner_under_test',path);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m

def run(path):
 m=load(path);reports=[]
 for name,ids,strip_eos in [('eos-stripped',IDS+[248046],True),('no-eos-id',IDS,True),('eos-visible',IDS+[248046],False)]:
  for size in [1,2,7,len(ids)]:
   scanner=m.TokenIDScanner({248069:'THINK_END',248046:m.DROP_TERMINAL},FixtureTokenizer());reason=[];content=[];state='reasoning';previous='';trace=[]
   def process(items):
    nonlocal state
    for item in items:
     if isinstance(item,m.TextChunk):
      (reason if state=='reasoning' else content).append(item.text)
      trace.append({'type':'text','text':item.text})
     else:
      trace.append({'type':item.terminal,'id':item.token_id})
      if item.terminal=='THINK_END':state='content'
   for index in range(0,len(ids),size):
    end=min(len(ids),index+size);visible=[i for i in ids[:end] if not (strip_eos and i==248046)];text=FixtureTokenizer().decode(visible)
    assert text.startswith(previous)
    process(scanner.scan(text[len(previous):],ids[index:end]));previous=text
   process(scanner.flush_pending());rr=''.join(reason);cc=''.join(content)
   reports.append({'case':name,'chunk_tokens':size,'passed':rr==EXPECTED_REASONING and cc==EXPECTED_CONTENT,'reasoning':rr,'content':cc,'scanner_trace':trace})
 result={'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'expected_reasoning':EXPECTED_REASONING,'expected_content':EXPECTED_CONTENT,'replays':reports,'all_passed':all(x['passed'] for x in reports)}
 print(json.dumps(result,indent=2));return 0 if result['all_passed'] else 1

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('scanner',type=Path);raise SystemExit(run(ap.parse_args().scanner))
