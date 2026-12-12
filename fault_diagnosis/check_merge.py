"""Check greedy outputs on train/dev before using an FP16 merged adapter."""
import argparse
from pathlib import Path
from .experiment import load_dataset, tokenizer_at, load_model, generate
from .modeling import prompt_ids,parse_output
from .data_audit import write_json

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True);p.add_argument('--model',required=True)
    p.add_argument('--adapter',required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    rows,frozen=load_dataset(a.data);rows=[r for r in rows if r['split'] in ('train','dev')]
    tokenizer=tokenizer_at(a.model);model=load_model(a.model,a.adapter)
    prompts=[prompt_ids(tokenizer,r['input'],'evidence') for r in rows]
    generate(model,tokenizer,prompts[0])
    before=[generate(model,tokenizer,ids) for ids in prompts]
    model=model.merge_and_unload(safe_merge=True);model.eval()
    generate(model,tokenizer,prompts[0])
    after=[generate(model,tokenizer,ids) for ids in prompts]
    records=[dict(id=r['id'],split=r['split'],input_tokens=len(ids),before_output=b[0],after_output=c[0],
                  exact_output_equal=b[0]==c[0],before_seconds=b[1],after_seconds=c[1],
                  valid_before=parse_output(b[0])[1],valid_after=parse_output(c[0])[1])
             for r,ids,b,c in zip(rows,prompts,before,after)]
    passed=all(r['exact_output_equal'] and r['valid_before'] and r['valid_after'] for r in records)
    write_json(a.out/'checks.json',dict(passed=passed,records=records,freeze=frozen,
               scope='Train/dev greedy output equality; FP16 merge can change rounding. Not all-input numerical equivalence; sequential microtimings are exploratory, use HTTP replay for performance.'))
    if not passed:raise RuntimeError('Merged greedy output changed; keep unmerged service')
    print('Merged exact output checks passed',len(records),flush=True)

if __name__=='__main__':main()
