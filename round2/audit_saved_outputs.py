"""CPU-only scoring audit; never changes training rewards or model outputs."""
import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import verify


def independently_correct(text, nums, target):
    """Independent shunting-yard evaluator, without Python AST or eval."""
    text = text.strip()
    if not text or len(text)>512 or not re.fullmatch(r'[0-9+*/()\s-]+', text):
        return False
    tokens = re.findall(r'\d+|[+*/()-]', text)
    values, operators, leaves = [], [], []
    precedence = {'+':1, '-':1, '*':2, '/':2}
    operand = True
    def reduce():
        op=operators.pop(); b=values.pop(); a=values.pop()
        values.append(a+b if op=='+' else a-b if op=='-' else a*b if op=='*' else a/b)
    try:
        for token in tokens:
            if token.isdigit():
                if not operand or (len(token)>1 and token[0]=='0') or int(token)>10000:return False
                leaves.append(int(token)); values.append(Fraction(token)); operand=False
            elif token=='(':
                if not operand:return False
                operators.append(token)
            elif token==')':
                if operand:return False
                while operators and operators[-1]!='(':reduce()
                if not operators:return False
                operators.pop(); operand=False
            else:
                if operand:return False
                while operators and operators[-1]!='(' and precedence[operators[-1]]>=precedence[token]:reduce()
                operators.append(token); operand=True
        if operand:return False
        while operators:
            if operators[-1]=='(':return False
            reduce()
        return (len(values)==1 and 3*len(leaves)-1<=64 and sorted(leaves)==sorted(nums)
                and values[0]==Fraction(target))
    except (ZeroDivisionError, IndexError, ValueError):
        return False


def presentation_only(text, target):
    """Strip explicit wrappers or one expr=target; never search for a lucky subexpression."""
    text=text.strip()
    fence=re.fullmatch(r'```(?:python|text|math)?\s*\n?(.*?)\n?```',text,re.S)
    if fence:text=fence.group(1).strip()
    answer=re.fullmatch(r'<answer>\s*(.*?)\s*</answer>',text,re.S)
    if answer:text=answer.group(1).strip()
    for left,right in [('\\(','\\)'),('\\[','\\]'),('$$','$$'),('$','$')]:
        if text.startswith(left) and text.endswith(right):text=text[len(left):-len(right)].strip()
    for old,new in [('\\times','*'),('\\cdot','*'),('×','*'),('÷','/'),('−','-')]:text=text.replace(old,new)
    if text.count('=')==1:
        left,right=map(str.strip,text.split('='))
        if right==str(target):text=left
        elif left==str(target):text=right
    return text


def audit(path):
    data=[json.loads(s) for s in path.read_text().splitlines()]
    reasons=Counter(); disagreements=[]; rescues=[]; wrong_examples=[]; lengths=[]
    strict=independent=relaxed=total=0
    for row in data:
        for sample in row['samples']:
            text=sample['text']; total+=1; reasons[sample['reason']]+=1; lengths.append(sample['length'])
            original=verify(text,row['nums'],row['target'])[0]
            other=independently_correct(text,row['nums'],row['target'])
            # Recorded truncations remain failures under either diagnostic scorer.
            terminated=sample['reason']!='truncated'
            strict+=sample['correct']; independent+=other and terminated
            normalized=presentation_only(text,row['target'])
            recovered=independently_correct(normalized,row['nums'],row['target']) and terminated
            relaxed+=recovered
            if other!=original:disagreements.append({'nums':row['nums'],'target':row['target'],'text':text})
            if recovered and not sample['correct']:rescues.append({'nums':row['nums'],'target':row['target'],'text':text,'expression':normalized})
            if sample['reason']=='wrong_value' and len(wrong_examples)<3:wrong_examples.append({'nums':row['nums'],'target':row['target'],'text':text})
    return {'questions':len(data),'samples':total,'strict_q':strict/total,
            'independent_q':independent/total,'presentation_normalized_q':relaxed/total,
            'reasons':dict(reasons),'reason_rates':{k:v/total for k,v in reasons.items()},
            'mean_tokens':sum(lengths)/total,'max_tokens':max(lengths),
            'independent_disagreement_count':len(disagreements),'disagreements':disagreements[:5],
            'recovered_count':len(rescues),'recovered_examples':rescues[:5],
            'wrong_value_examples':wrong_examples}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('files',nargs='+',type=Path);a=p.parse_args()
    result={str(path):audit(path) for path in a.files}
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
