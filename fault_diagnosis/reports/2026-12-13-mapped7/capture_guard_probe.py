"""Execute only reviewed pure control-flow nodes from two pinned upstream files.

No vLLM import, GPU capture, model, request, timing, or engine reproduction.
The graph lookup is a synthetic map containing the configured captured sizes.
"""
import argparse,ast,copy,hashlib,json,platform
from pathlib import Path
from types import SimpleNamespace as NS
r=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
refs=['f205c09854853172a446c92aa81eb7199da324ab','c334b1898b68812af73a6d491010d929ffdb9862']
def load(index):
 p=r/f'source_{index}_response.json';raw=json.loads(p.read_text(encoding='utf-8'))['structuredContent'];s=raw['content'];t=ast.parse(s)
 assert refs[index] in raw['display_url']
 # Only these literal/list assignments and three inspected pure functions run.
 names={'_BATCH_SIZE_ALIGNMENT','_BATCH_SIZES_TO_CAPTURE'};functions={'_get_graph_batch_size','_use_captured_graph','_get_max_graph_batch_size'}
 nodes=[n for n in t.body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id in names for x in n.targets)]
 nodes += [n for n in ast.walk(t) if isinstance(n,ast.FunctionDef) and n.name in functions]
 assert len(nodes)==(4 if index==0 else 5)
 for n in nodes:
  assert not any(isinstance(x,(ast.Import,ast.ImportFrom,ast.With,ast.AsyncWith,ast.Global,ast.Nonlocal)) for x in ast.walk(n))
  for x in ast.walk(n):
   if isinstance(x,ast.Call):assert isinstance(x.func,ast.Name) and x.func.id in {'range','_get_graph_batch_size'}
 ns={'__builtins__':{'range':range,'int':int,'bool':bool}};exec(compile(ast.fix_missing_locations(ast.Module(body=copy.deepcopy(nodes),type_ignores=[])),raw['display_url'],'exec'),ns)
 return ns,dict(ref=refs[index],blob_sha=raw['sha'],source_sha256=sha(s.encode()),response_sha256=sha(p.read_bytes()),url=raw['display_url'],extracted_nodes=[dict(name=n.name if isinstance(n,ast.FunctionDef) else n.targets[0].id,start_line=n.lineno,end_line=n.end_lineno,sha256=sha(ast.get_source_segment(s,n).encode())) for n in nodes])
def scenario(ns,max_seqs,batch,decode=True,eager=False,length=16):
 sizes=ns['_BATCH_SIZES_TO_CAPTURE'];cap=ns.get('_get_max_graph_batch_size',ns['_get_graph_batch_size'])(max_seqs)
 captured={x:'captured' for x in sizes if x<=cap}
 obj=NS(decode_only=decode,runner=NS(model_config=NS(enforce_eager=eager),max_batchsize_to_capture=cap,max_seq_len_to_capture=32768))
 use=ns['_use_captured_graph'](obj,batch,length);padded=ns['_get_graph_batch_size'](batch)
 try:result=captured[padded] if use else 'eager_fallback'
 except KeyError:result='missing_graph_key'
 return dict(max_num_seqs=max_seqs,batch_size=batch,padded_size=padded,actual_largest_captured=max(captured),use_graph=use,result=result)
all_results=[];receipts=[]
limits=[1,2,3,4,5,8,16,31,32,33,64,256,512,8192,8193];batches=list(range(1,1101))+[8192,8193]
for i in [0,1]:
 ns,receipt=load(i);receipts.append(receipt);rows=[scenario(ns,a,b) for a in limits for b in batches]
 controls=[scenario(ns,32,40,decode=False),scenario(ns,32,40,eager=True),scenario(ns,32,40,length=32769)]
 assert all(x['result']=='eager_fallback' for x in controls)
 if i==1:assert not any(x['result']=='missing_graph_key' for x in rows)
 case=scenario(ns,32,40);assert case['result']==('missing_graph_key' if i==0 else 'eager_fallback')
 all_results.append(dict(revision='before' if i==0 else 'after',issue_shaped_case=case,sweep_cases=len(rows),missing_graph_cases=sum(x['result']=='missing_graph_key' for x in rows),negative_controls=controls,rows_sha256=sha(json.dumps(rows,sort_keys=True).encode())))
parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=r/'capture_guard_result.json');out=parser.parse_args().out;assert not out.exists()
result=dict(scope='CPU-only execution of extracted pinned upstream graph selection functions with a synthetic captured-size map; not full engine/GPU reproduction or model accuracy evaluation.',python=platform.python_version(),source_receipts=receipts,maximum_sequences_grid=limits,batch_grid=dict(range_inclusive=[1,1100],extra=[8192,8193]),results=all_results,passed=True,gpu_used=False,new_model_runs=0)
out.write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode());print(json.dumps(all_results))
