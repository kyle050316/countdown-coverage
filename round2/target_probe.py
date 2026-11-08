"""Paired teacher-forcing diagnostic: does changing only target change answer preference?"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys

import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import prompt, solutions, verify
from train_v2 import setup, token_logps


@torch.no_grad()
def score(model, tokenizer, row, answer):
    text=tokenizer.apply_chat_template(prompt(row),tokenize=False,add_generation_prompt=True)
    prefix=tokenizer(text,add_special_tokens=False)['input_ids']
    suffix=tokenizer(answer,add_special_tokens=False)['input_ids']+[tokenizer.eos_token_id]
    ids=torch.tensor([prefix+suffix],device='cuda')
    return token_logps(model,ids,torch.ones_like(ids),len(prefix)).sum().item()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model-path',required=True);p.add_argument('--init',required=True)
    p.add_argument('--file',required=True);p.add_argument('--out',required=True)
    p.add_argument('--max-tokens',type=int,default=128)
    a=p.parse_args()
    groups=defaultdict(list)
    for line in Path(a.file).read_text().splitlines():
        row=json.loads(line);groups[tuple(row['nums'])].append(row)
    pairs=[(rs[0],rs[1]) for rs in groups.values() if len(rs)>=2]
    random.Random(20261108).shuffle(pairs);pairs=pairs[:32]
    model,tokenizer,_,_=setup(a);model.eval()
    results=[]
    for left,right in pairs:
        first=solutions(left['nums'],left['target']);second=solutions(right['nums'],right['target'])
        assert verify(first,left['nums'],left['target'])[0]
        assert verify(second,right['nums'],right['target'])[0]
        aa,ab=score(model,tokenizer,left,first),score(model,tokenizer,right,first)
        bb,ba=score(model,tokenizer,right,second),score(model,tokenizer,left,second)
        results.append({'nums':left['nums'],'targets':[left['target'],right['target']],'answers':[first,second],
                        'logps':[aa,ab,bb,ba],'symmetric_target_margin':(aa-ab+bb-ba)/2})
    obj={'pairs':len(results),'mean_margin':statistics.mean(r['symmetric_target_margin'] for r in results) if results else None,
         'positive_margin_pairs':sum(r['symmetric_target_margin']>0 for r in results),
         'definition':'mean over two answers of log pi(answer|matching target)-log pi(answer|swapped target); positive means target-sensitive likelihood, not proof of reasoning',
         'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'results':results}
    Path(a.out).write_text(json.dumps(obj,indent=2));print(json.dumps({k:v for k,v in obj.items() if k!='results'}),flush=True)


if __name__=='__main__':main()
