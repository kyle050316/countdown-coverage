"""Small, isolated prompt diagnostic. Never changes the main training protocol."""
import argparse
import ast
from collections import Counter
import gc
from fractions import Fraction
import json
from pathlib import Path
import random
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import metrics, prompt as legacy_prompt, verify

QUESTIONS = 16
SAMPLES = 4
SELECTION_SEED = 2026110817
MODES = ('legacy_direct', 'tagged_direct', 'reasoning')
MAX_TOKENS = {'legacy_direct': 128, 'tagged_direct': 128, 'reasoning': 512}
MAX_TOKENS.update({'fewshot_direct': 128, 'fewshot_reasoning': 512})
EXAMPLES = []


def worked_example(row):
    steps = []
    def visit(node):
        if isinstance(node, ast.Constant):
            return Fraction(node.value)
        a, b = visit(node.left), visit(node.right)
        if isinstance(node.op, ast.Add): value, op = a + b, '+'
        elif isinstance(node.op, ast.Sub): value, op = a - b, '-'
        elif isinstance(node.op, ast.Mult): value, op = a * b, '*'
        elif isinstance(node.op, ast.Div): value, op = a / b, '/'
        else: raise ValueError('Invalid example operator')
        steps.append(f'({a}) {op} ({b}) = {value}.')
        return value
    assert verify(row['answer'], row['nums'], row['target'])[0]
    assert visit(ast.parse(row['answer'], mode='eval').body) == row['target']
    return ' '.join(steps) + ' This equals the target and uses each given number once. '


def prompt(row, mode):
    if mode.startswith('fewshot_'):
        reasoning = mode == 'fewshot_reasoning'
        def question(r):
            return (f'Find an arithmetic expression equal to {r["target"]} using the numbers {r["nums"]}. '
                    'Use each supplied number exactly once, including repeated numbers. '
                    'The expression may use only +, -, *, / and parentheses. Negative or fractional intermediate values are allowed. '
                    + ('You may explain your calculations in ordinary text. Solve and check the result briefly before answering. ' if reasoning else 'Give the answer directly. ')
                    + 'Finish with exactly one <answer>final expression</answer> block, as in the examples. Do not put an equals sign inside it.')
        messages = [{'role': 'system', 'content': 'You solve arithmetic puzzles carefully and follow the requested answer format.'}]
        for example in EXAMPLES:
            messages.extend([{'role': 'user', 'content': question(example)},
                             {'role': 'assistant', 'content': (worked_example(example) if reasoning else '') + '<answer>' + example['answer'] + '</answer>'}])
        return messages + [{'role': 'user', 'content': question(row)}]
    if mode == 'legacy_direct':
        return legacy_prompt(row)
    rules = (f'Use all these numbers exactly once: {row["nums"]}. Target: {row["target"]}. '
             'Use only binary +, -, *, / and parentheses. Intermediate values may be '
             'negative or fractional. ')
    ending = ('End with exactly one <answer>expression</answer> block. '
              'Inside that block put only the final arithmetic expression, not an equation.')
    if mode == 'tagged_direct':
        instruction = 'Give the answer directly, without explanation. '
    else:
        instruction = ('Work through the problem step by step. Try a candidate, check its value, '
                       'and revise it if it does not equal the target. Verify that every given '
                       'number is used exactly once. Keep the reasoning concise. ')
    return [{'role': 'user', 'content': rules + instruction + ending}]


def score(text, row, mode):
    if mode == 'legacy_direct':
        expression = text
    else:
        # Only one explicitly submitted answer counts; never search the rationale
        # for an expression that happens to be correct.
        if text.count('<answer>') != 1 or text.count('</answer>') != 1:
            return False, None, 'answer_format', None
        match = re.search(r'<answer>\s*([^<>]+?)\s*</answer>\s*$', text, re.S)
        if not match:
            return False, None, 'answer_format', None
        expression = match.group(1)
    ok, signature, reason = verify(expression, row['nums'], row['target'])
    return ok, signature, reason, expression


def dump(path, obj):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--deadline', type=float, required=True)
    p.add_argument('--model-half', required=True)
    p.add_argument('--fewshot', action='store_true')
    p.add_argument('--questions', type=int, default=QUESTIONS)
    a = p.parse_args()
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig, StoppingCriteria, StoppingCriteriaList
    from peft import PeftModel

    class BudgetStop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return time.time() >= a.deadline or (a.root / 'STOP_REQUESTED').exists()

    a.out.mkdir(parents=True, exist_ok=True)
    source = [json.loads(s) for s in (a.root / 'code/round2/data/val.jsonl').read_text().splitlines()]
    assert 1 <= a.questions <= QUESTIONS
    selected = random.Random(SELECTION_SEED).sample(source, QUESTIONS)[:a.questions]
    model_one = json.loads((a.root / 'model.json').read_text())['path']
    models = [('1p5_raw', model_one, None), ('0p5_raw', a.model_half, None),
              ('1p5_warm', model_one, str(a.root / 'runs/shared_warm/epoch_2'))]
    modes = MODES
    if a.fewshot:
        modes = ('fewshot_direct', 'fewshot_reasoning')
        models = models[:2]
        warm = [json.loads(s) for s in (a.root / 'code/round2/data/warm.jsonl').read_text().splitlines()]
        for row in warm:
            if not any(x['nums'] == row['nums'] and x['target'] == row['target'] for x in EXAMPLES):
                EXAMPLES.append(row)
            if len(EXAMPLES) == 2: break
        for row in EXAMPLES: worked_example(row)
    dump(a.out / 'protocol.json', {'questions': selected, 'samples': SAMPLES, 'modes': modes, 'examples': EXAMPLES,
         'max_tokens': MAX_TOKENS, 'temperature': 1., 'top_p': 1., 'top_k': 0,
         'models': models, 'dtype': 'bfloat16', 'backend': 'cuda_sdpa',
         'deadline': a.deadline, 'purpose': 'Small validation-only diagnostic; not the main comparison.'})
    summaries = {}
    for label, path, adapter in models:
        if time.time() > a.deadline - 20:
            break
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
                  torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        if adapter:
            model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
        model.eval()
        eos = model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos[0]
        results = {mode: [] for mode in modes}
        with (a.out / (label + '.jsonl')).open('x') as f:
            # Interleave prompt conditions so a time limit leaves matched pairs.
            for index, row in enumerate(selected):
                if time.time() >= a.deadline - 10:
                    break
                for mode in modes:
                    if time.time() >= a.deadline - 5:
                        break
                    torch.manual_seed(18000 + index)
                    torch.cuda.manual_seed_all(18000 + index)
                    text = tokenizer.apply_chat_template(prompt(row, mode), tokenize=False, add_generation_prompt=True)
                    encoded = tokenizer(text, add_special_tokens=False, return_tensors='pt').to('cuda')
                    gen = GenerationConfig(do_sample=True, temperature=1., top_p=1., top_k=0,
                          repetition_penalty=1., max_new_tokens=MAX_TOKENS[mode], num_beams=1,
                          eos_token_id=eos, pad_token_id=pad, use_cache=True)
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    start = time.monotonic()
                    with torch.inference_mode():
                        output = model.generate(**encoded, generation_config=gen, num_return_sequences=SAMPLES,
                                    stopping_criteria=StoppingCriteriaList([BudgetStop()]))
                    torch.cuda.synchronize()
                    seconds = time.monotonic() - start
                    samples = []
                    signatures = []
                    for sequence in output[:, encoded['input_ids'].shape[1]:].tolist():
                        end = next((i for i, x in enumerate(sequence) if x in eos), len(sequence))
                        terminated = end < len(sequence)
                        response = tokenizer.decode(sequence[:end], skip_special_tokens=False)
                        ok, sig, reason, expression = score(response, row, mode)
                        submitted_correct = ok
                        if not terminated:
                            ok, sig, reason = False, None, 'truncated'
                        signatures.append(sig if ok else None)
                        samples.append({'text': response, 'expression': expression, 'correct': ok,
                            'submitted_correct_before_termination_check': submitted_correct,
                            'signature': sig, 'reason': reason, 'length': end + int(terminated)})
                    record = {**row, 'model': label, 'mode': mode, 'samples': samples,
                              'metrics': metrics(signatures), 'seconds': seconds,
                              'peak_gb': torch.cuda.max_memory_allocated() / 1e9}
                    f.write(json.dumps(record, ensure_ascii=False) + '\n'); f.flush()
                    results[mode].append(record)
                    for m, rs in results.items():
                        if not rs:
                            continue
                        ns = sum(len(x['samples']) for x in rs)
                        tokens = sum(s['length'] for x in rs for s in x['samples'])
                        elapsed = sum(x['seconds'] for x in rs)
                        summaries[label + '/' + m] = {'questions': len(rs), 'expected_questions': a.questions,
                            'samples': ns, 'q': sum(s['correct'] for x in rs for s in x['samples']) / ns,
                            'pass4': sum(x['metrics']['pass4'] for x in rs) / len(rs),
                            'D4': sum(x['metrics']['D4'] for x in rs) / len(rs),
                            'reasons': dict(Counter(s['reason'] for x in rs for s in x['samples'])),
                            'mean_tokens': tokens / ns, 'generation_seconds': elapsed,
                            'tokens_per_second': tokens / elapsed, 'responses_per_second': ns / elapsed,
                            'peak_gb': max(x['peak_gb'] for x in rs), 'complete': len(rs) == a.questions}
                    dump(a.out / 'summary.json', summaries)
                    dump(a.out / 'progress.json', {'model': label, 'mode': mode, 'question': index + 1,
                                                 'time': time.time(), 'remaining': a.deadline - time.time()})
                    print(label, mode, index + 1, summaries[label + '/' + mode]['q'], round(seconds, 2), flush=True)
                    del output, encoded
        del model, tokenizer
        gc.collect(); torch.cuda.empty_cache()
    dump(a.out / 'completed.json', {'time': time.time(), 'complete': len(summaries) == len(models)*len(modes) and
            all(x['complete'] for x in summaries.values()), 'cells': len(summaries)})


if __name__ == '__main__':
    main()
