"""Inference-only GSM8K calibration and held-aside Countdown prompt comparison."""
import argparse
from collections import Counter
from fractions import Fraction
import gc
import hashlib
import json
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import metrics, prompt as legacy_prompt, verify
from audit_reasoning_outputs import normalize

# Small development screen, followed by separate confirmation; no weight updates.
PROMPTS = ('legacy', 'boxed_direct', 'boxed_cot', 'boxed_search')
DECODERS = {
    'greedy': dict(do_sample=False),
    'focused': dict(do_sample=True, temperature=.7, top_p=.8, top_k=20),
    'explore': dict(do_sample=True, temperature=1., top_p=1., top_k=0),
}
REASONING_TOKENS = 1024
GSM_TOKENS = 2048
SAMPLING_REPEATS = 4
SEED = 2026110821


def read(path): return json.loads(path.read_text())


def rows(path): return [json.loads(s) for s in path.read_text().splitlines()]


def dump(path, value):
    temp = Path(str(path) + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def boxes(text):
    found = []
    for m in re.finditer(r'\\boxed\s*\{', text):
        start, depth = m.end(), 1
        for i in range(start, len(text)):
            depth += (text[i] == '{') - (text[i] == '}')
            if not depth:
                found.append(text[start:i]); break
    return found


def numeric(text):
    s = re.sub(r'\\(?:text|mathrm)\{[^{}]*\}', '', text)
    s = re.sub(r'\\(?:dfrac|tfrac|frac)\{([+-]?\d+)\}\{([+-]?\d+)\}', r'\1/\2', s)
    s = s.strip().replace(',', '').replace('$', '').replace('\\!', '').rstrip('.% ')
    if not re.fullmatch(r'[+-]?\d+(?:\.\d+)?(?:/[+-]?\d+)?', s): return None
    try: return Fraction(s)
    except (ValueError, ZeroDivisionError): return None


def score_gsm(text, row):
    # Select the final submitted answer, never search for the reference value.
    submitted = boxes(text)
    if submitted:
        candidate, kind = submitted[-1], 'last_boxed'
    else:
        matches = re.findall(r'[-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?', text)
        candidate, kind = (matches[-1], 'last_numeric_fallback') if matches else ('', 'missing')
    prediction, target = numeric(candidate), numeric(row['answer'].split('####')[-1])
    assert target is not None
    ok = prediction is not None and prediction == target
    return dict(correct=ok, strict_correct=ok, signature=None, reason='correct' if ok else 'wrong_value',
                expression=candidate, extraction=kind)


def score_countdown(text, row, mode):
    submitted = boxes(text)
    expression = submitted[-1] if submitted else (text if mode == 'legacy' else '')
    if not expression:
        return dict(correct=False, strict_correct=False, signature=None, reason='answer_format', expression=None)
    if '**' in expression or '//' in expression:
        return dict(correct=False, strict_correct=False, signature=None, reason='format', expression=expression)
    strict = verify(expression, row['nums'], row['target'])[0]
    # Formatting normalization only: no arithmetic repair or ground-truth search.
    expression = normalize(expression)
    ok, sig, reason = verify(expression, row['nums'], row['target'])
    return dict(correct=ok, strict_correct=strict, signature=sig, reason=reason,
                expression=expression, submitted_blocks=len(submitted))


def messages(row, mode):
    if mode == 'gsm':
        return [{'role': 'system', 'content': r'Please reason step by step, and put your final answer within \boxed{}.'},
                {'role': 'user', 'content': row['question']}]
    if mode == 'legacy': return legacy_prompt(row)
    problem = (f'Using the numbers {row["nums"]}, make an arithmetic expression equal to {row["target"]}. '
               'Use every supplied number exactly once, including each copy of a repeated number. '
               'The final expression may contain only the supplied numbers, +, -, *, /, and parentheses. '
               'Intermediate negative numbers and fractions are allowed. ')
    instruction = {
        'boxed_direct': 'Give the final expression directly, without explanation. ',
        'boxed_cot': 'Please reason step by step. ',
        'boxed_search': ('Please reason step by step. Track the remaining numbers after each operation. '
                         'Try to work backwards from the target, then check your candidate. '
                         'If a candidate fails, revise it. Expand intermediate results back into the original '
                         'supplied numbers in your final expression. '),
    }[mode]
    return [{'role': 'system', 'content': 'You are a helpful assistant.'},
            {'role': 'user', 'content': problem + instruction +
             r'Put the final expression inside exactly one \boxed{} at the end. Do not include an equals sign inside the box.'}]


def config(mode, decoder): return {'prompt': mode, 'decoder': decoder}


def cell_summary(rs, label, stage, cfg, expected_questions):
    samples = [s for r in rs for s in r['samples']]
    return dict(config=cfg, model=label, stage=stage, questions=len(rs),
        expected_questions=expected_questions, samples=len(samples),
        correct=sum(s['correct'] for s in samples),
        q=sum(s['correct'] for s in samples)/len(samples),
        strict_q=sum(s['strict_correct'] for s in samples)/len(samples),
        reasons=dict(Counter(s['reason'] for s in samples)),
        mean_tokens=sum(s['tokens'] for s in samples)/len(samples),
        generation_seconds=sum(r['generation_seconds'] for r in rs),
        complete=len(rs)==expected_questions)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--deadline', type=float, required=True)
    p.add_argument('--resume-confirmation', action='store_true',
                   help='Only finish frozen confirmation cells; preserve original partial outputs.')
    a = p.parse_args()
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig, StoppingCriteria, StoppingCriteriaList
    from peft import PeftModel

    def stop(): return time.time() >= a.deadline or (a.root / 'STOP_REQUESTED').exists()
    class Deadline(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs): return stop()

    data = a.out / 'inputs'
    gsm, dev, confirm = [rows(data / name) for name in ['gsm8k_32.jsonl', 'countdown_dev.jsonl', 'countdown_confirm.jsonl']]
    assert not ({r['id'] for r in dev} & {r['id'] for r in confirm})
    source = read(a.root / 'model.json')
    init = a.root / 'runs/shared_warm/epoch_2'
    protocol = dict(source=source, adapter=str(init), gsm_sources=read(data / 'sources.json'),
        prompts=PROMPTS, decoders=DECODERS, repetition_penalty=1., reasoning_tokens=REASONING_TOKENS,
        gsm_tokens=GSM_TOKENS, sampling_repeats=SAMPLING_REPEATS, seed=SEED,
        dev_ids=[r['id'] for r in dev], confirm_ids=[r['id'] for r in confirm],
        deadline=a.deadline, training=False, main_final_test_access=False,
        selection='Per model: greedy screen all 4 prompts, sample the best boxed prompt at focused/explore, select highest dev mean correctness, tie-break by fewer truncations then shorter output. Cross-evaluate both selected configurations and legacy/explore on both models on confirmation rows.',
        gsm_note='Official Math-series prompt/greedy recipe adapted to ordinary Qwen2.5-1.5B-Instruct; not exact reproduction of reported 73.2%.',
        data_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in data.glob('*.jsonl')},
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if a.resume_confirmation:
        original = read(a.out / 'protocol.json')
        selection = read(a.out / 'selection.json')
        assert selection['complete'] and len(selection['selected']) == 2
        for key in ['source', 'adapter', 'data_sha256', 'seed', 'decoders', 'repetition_penalty', 'reasoning_tokens']:
            assert original[key] == protocol[key], key
        assert not (a.out / 'confirmation_resume_protocol.json').exists(), 'Do not repeat a continuation'
        preserved = a.out/'before_confirmation_resume'
        preserved.mkdir(exist_ok=True)
        (preserved/'summary.json').write_bytes((a.out/'summary.json').read_bytes())
        dump(a.out / 'confirmation_resume_protocol.json', dict(time=time.time(), deadline=a.deadline,
             original_protocol_sha256=hashlib.sha256((a.out/'protocol.json').read_bytes()).hexdigest(),
             script_sha256=protocol['script_sha256'], selected=selection['selected'],
             policy='Keep completed cells and completed question batches; preserve original partial files. Re-run only a final batch cut short by the wall-clock deadline. No new selection or training.'))
    else:
        assert not (a.out / 'protocol.json').exists(), 'Never overwrite a previous diagnostic'
        dump(a.out / 'protocol.json', protocol)
    tokenizer = AutoTokenizer.from_pretrained(source['path'], local_files_only=True)
    results = read(a.out/'summary.json') if a.resume_confirmation else {}

    def cell_finished(name):
        if not results.get(name, {}).get('complete'):
            return False
        mode = results[name]['config']['prompt']
        cap = 128 if mode in ('legacy', 'boxed_direct') else REASONING_TOKENS
        last = rows(a.out/(name+'.jsonl'))[-1]
        return not any(not s['terminated'] and s['tokens'] < cap for s in last['samples'])

    def status(stage, **other):
        dump(a.out / 'progress.json', dict(stage=stage, time=time.time(), remaining=a.deadline-time.time(), **other))

    def load_model(label):
        m = AutoModelForCausalLM.from_pretrained(source['path'], local_files_only=True,
              torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        if label == 'warm': m = PeftModel.from_pretrained(m, str(init), is_trainable=False)
        m.eval()
        return m

    def evaluate(model, label, stage, cfg, dataset):
        mode, decoder = cfg['prompt'], cfg['decoder']
        count = 1 if decoder == 'greedy' else SAMPLING_REPEATS
        cap = GSM_TOKENS if mode == 'gsm' else (128 if mode in ('legacy', 'boxed_direct') else REASONING_TOKENS)
        eos = model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        name = '_'.join([stage, label, mode, decoder])
        if a.resume_confirmation and cell_finished(name):
            return results[name]
        rs = []
        output = a.out / (name + '.jsonl')
        if a.resume_confirmation and output.exists():
            rs = rows(output)
            preserved = a.out/'before_confirmation_resume'
            preserved.mkdir(exist_ok=True)
            output.rename(preserved/output.name)
            # Deadline can stop the final question before its configured token limit.
            if rs and any(not s['terminated'] and s['tokens'] < cap for s in rs[-1]['samples']):
                rs.pop()
            assert [r['id'] for r in rs] == [r['id'] for r in dataset[:len(rs)]]
            assert all(r['config'] == cfg and r['model'] == label for r in rs)
        with output.open('x') as stream:
            for saved in rs:
                stream.write(json.dumps(saved, ensure_ascii=False)+'\n')
            for index, row in enumerate(dataset):
                if index < len(rs):
                    continue
                if stop(): break
                torch.manual_seed(SEED + index); torch.cuda.manual_seed_all(SEED + index)
                rendered = tokenizer.apply_chat_template(messages(row, mode), tokenize=False, add_generation_prompt=True)
                encoded = tokenizer(rendered, add_special_tokens=False, return_tensors='pt').to('cuda')
                generation = GenerationConfig(**DECODERS[decoder], max_new_tokens=cap, repetition_penalty=1.,
                    eos_token_id=eos, pad_token_id=tokenizer.pad_token_id, use_cache=True)
                torch.cuda.synchronize(); started = time.monotonic()
                with torch.inference_mode():
                    generated = model.generate(**encoded, generation_config=generation, num_return_sequences=count,
                                               stopping_criteria=StoppingCriteriaList([Deadline()]))
                torch.cuda.synchronize(); seconds = time.monotonic() - started
                samples = []
                for sequence in generated[:, encoded['input_ids'].shape[1]:].tolist():
                    end = next((i for i, token in enumerate(sequence) if token in eos), len(sequence))
                    terminated = end < len(sequence)
                    text = tokenizer.decode(sequence[:end], skip_special_tokens=False)
                    s = score_gsm(text, row) if mode == 'gsm' else score_countdown(text, row, mode)
                    s.update(text=text, tokens=end+int(terminated), terminated=terminated)
                    if not terminated: s.update(correct=False, strict_correct=False, signature=None, reason='truncated')
                    samples.append(s)
                row_result = dict(id=row['id'], prompt=rendered, question=row, model=label, stage=stage,
                    config=cfg, samples=samples, generation_seconds=seconds,
                    prompt_tokens=encoded['input_ids'].shape[1], metrics=metrics([s['signature'] if s['correct'] else None for s in samples]) if mode != 'gsm' else {})
                rs.append(row_result)
                stream.write(json.dumps(row_result, ensure_ascii=False) + '\n'); stream.flush()
                summary = cell_summary(rs, label, stage, cfg, len(dataset))
                results[name] = summary
                dump(a.out / 'summary.json', results)
                status(name, question=index+1, total=len(dataset))
                print(name, index+1, summary['q'], round(seconds,2), flush=True)
                del generated, encoded
        if rs:
            results[name] = cell_summary(rs, label, stage, cfg, len(dataset))
            dump(a.out/'summary.json', results)
        return results.get(name)

    def rank(s):
        return (s['q'], -s['reasons'].get('truncated', 0)/s['samples'], -s['mean_tokens'])

    selected = read(a.out/'selection.json')['selected'] if a.resume_confirmation else {}
    for label in ([] if a.resume_confirmation else ['raw', 'warm']):
        if stop(): break
        model = load_model(label)
        if label == 'raw': evaluate(model, label, 'gsm', config('gsm', 'greedy'), gsm)
        screen = []
        for mode in PROMPTS:
            if stop(): break
            s = evaluate(model, label, 'dev', config(mode, 'greedy'), dev)
            if s and s['complete']: screen.append(s)
        if len(screen) == len(PROMPTS) and not stop():
            boxed = max((s for s in screen if s['config']['prompt'] != 'legacy'), key=rank)['config']['prompt']
            for decoder in ['focused', 'explore']:
                if stop(): break
                s = evaluate(model, label, 'dev', config(boxed, decoder), dev)
                if s and s['complete']: screen.append(s)
            if len(screen) == len(PROMPTS)+2:
                selected[label] = max(screen, key=rank)['config']
        del model; gc.collect(); torch.cuda.empty_cache()
    if not a.resume_confirmation:
        dump(a.out / 'selection.json', dict(selected=selected, time=time.time(), based_only_on='countdown_dev',
              confirmation_accessed=False, complete=len(selected)==2))
    # Freeze selected settings before opening the confirmation questions in inference.
    if len(selected)==2 and not stop():
        configurations = [config('legacy', 'explore')]
        for cfg in selected.values():
            if cfg not in configurations: configurations.append(cfg)
        for label in ['raw', 'warm']:
            if stop(): break
            if all(cell_finished('_'.join(['confirm', label, c['prompt'], c['decoder']]))
                   for c in configurations):
                continue
            model = load_model(label)
            for cfg in configurations:
                if stop(): break
                evaluate(model, label, 'confirm', cfg, confirm)
            del model; gc.collect(); torch.cuda.empty_cache()
        expected = 2*len(configurations)
        completed = [s for name, s in results.items() if s['stage']=='confirm' and cell_finished(name)]
        complete = len(completed)==expected
    else: complete = False
    if a.resume_confirmation:
        preserved = a.out/'before_confirmation_resume'
        preserved.mkdir(exist_ok=True)
        if (a.out/'completed.json').exists():
            (a.out/'completed.json').rename(preserved/'completed.json')
    dump(a.out / 'completed.json', dict(complete=complete, time=time.time(), budget_exhausted=stop(), selected=selected,
         confirmation_resumed=a.resume_confirmation))


if __name__ == '__main__': main()
