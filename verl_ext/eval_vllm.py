"""Held-out coverage evaluation: M i.i.d. samples per problem with vLLM, scored like training.

    python -m verl_ext.eval_vllm --model qwen25_3b --model-path models/qwen25_3b \
        --adapter runs_verl/<run>/final_adapter --split test --samples 64 --seed 1000 \
        --out eval_verl/<run>_test.jsonl

Omit --adapter to evaluate the initial (pre-RL) model. The adapter is the one verl
saves under checkpoints/global_step_<k>/actor/lora_adapter and is served through
vLLM's LoRA path, as during verl rollouts. Sampling: temperature 1, top_p 1, no
top_k, same chat template and max response length as training. Output rows are
compatible with analyze.py compare.
"""
import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

from verl_ext.task import MODELS, ROOT, build_messages, core, judge

SUMMARY_KEYS = ['q', 'D1', 'D2', 'D4', 'D8', 'D16', 'D32', 'pass16', 'pass32', 'unique',
                'length', 'invalid', 'truncated', 'format']


def prepare_adapter(adapter, workdir):
    """Validate a verl-saved PEFT adapter; strip FSDP wrapper prefixes if any are present."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    adapter = Path(adapter)
    config = json.loads((adapter / 'adapter_config.json').read_text())
    if not config.get('lora_alpha'):
        raise ValueError(f'{adapter}: lora_alpha missing or zero; this is not the adapter verl saved during training')
    with safe_open(str(adapter / 'adapter_model.safetensors'), 'pt') as f:
        keys = list(f.keys())
        if not keys or not all('lora_' in k for k in keys):
            raise ValueError(f'{adapter}: unexpected tensor names, e.g. {keys[:3]}')
        if not any('_fsdp_wrapped_module.' in k for k in keys):
            return str(adapter), int(config['r'])
        tensors = {k.replace('_fsdp_wrapped_module.', ''): f.get_tensor(k) for k in keys}
    fixed = Path(workdir) / 'adapter'
    fixed.mkdir()
    save_file(tensors, str(fixed / 'adapter_model.safetensors'))
    shutil.copy(adapter / 'adapter_config.json', fixed / 'adapter_config.json')
    return str(fixed), int(config['r'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=sorted(MODELS), required=True)
    ap.add_argument('--model-path', required=True, help='Local directory of the pinned base snapshot')
    ap.add_argument('--adapter', help='verl lora_adapter directory; omit for the initial model')
    ap.add_argument('--split', choices=['val', 'test'], default='test')
    ap.add_argument('--data', default=str(ROOT / 'data'))
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--samples', type=int, default=64)
    ap.add_argument('--seed', type=int, default=1000)
    ap.add_argument('--max-tokens', type=int, default=1024, help='= data.max_response_length in training')
    ap.add_argument('--tp', type=int, default=1)
    ap.add_argument('--gpu-mem', type=float, default=0.85)
    ap.add_argument('--keep-text', action='store_true', help='Store response texts (large files)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--wandb-project', help='Also log the summary to W&B (only when logged in)')
    ap.add_argument('--wandb-group', help='W&B group, normally the training run name')
    args = ap.parse_args()
    out = Path(args.out)
    assert not out.exists(), 'Use a new output path to prevent mixing evaluations.'
    out.parent.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    rows = [json.loads(s) for s in (Path(args.data) / f'{args.split}.jsonl').read_text().splitlines() if s]
    if args.limit:
        rows = rows[:args.limit]
    spec = MODELS[args.model]
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    prompts = [tokenizer.apply_chat_template(build_messages(r['nums'], r['target']), add_generation_prompt=True,
                                             tokenize=False, **spec['chat_template_kwargs']) for r in rows]
    prompt_len = max(len(tokenizer(p, add_special_tokens=False)['input_ids']) for p in prompts)

    with tempfile.TemporaryDirectory() as workdir:
        lora, rank = (prepare_adapter(args.adapter, workdir) if args.adapter else (None, None))
        llm = LLM(model=args.model_path, tokenizer=args.model_path, dtype='bfloat16', seed=args.seed,
                  tensor_parallel_size=args.tp, gpu_memory_utilization=args.gpu_mem,
                  max_model_len=prompt_len + args.max_tokens + 8,
                  enable_lora=lora is not None, max_lora_rank=rank or 16, max_loras=1)
        params = SamplingParams(n=args.samples, temperature=1.0, top_p=1.0, top_k=-1, max_tokens=args.max_tokens)
        start = time.perf_counter()
        outputs = llm.generate(prompts, params, lora_request=LoRARequest('policy', 1, lora) if lora else None)
        seconds = time.perf_counter() - start

    results = []
    with out.open('x') as f:
        for row, output in zip(rows, outputs, strict=True):
            records = []
            for o in output.outputs:
                fmt, ok, sig, reason = judge(o.text, row['nums'], row['target'])
                record = {'reason': reason, 'format': fmt, 'length': len(o.token_ids),
                          'truncated': o.finish_reason == 'length', 'signature': sig}
                if args.keep_text:
                    record['text'] = o.text
                records.append(record)
            assert len(records) == args.samples
            stats = core.metrics([r['signature'] for r in records])
            M = len(records)
            stats.update(length=sum(r['length'] for r in records) / M,
                         invalid=sum(r['reason'] not in ('correct', 'wrong_value') for r in records) / M,
                         truncated=sum(r['truncated'] for r in records) / M,
                         format=sum(r['format'] for r in records) / M)
            result = {**row, 'metrics': stats, 'samples': records}
            f.write(json.dumps(result) + '\n')
            results.append(result)
    means = {k: sum(r['metrics'][k] for r in results) / len(results) for k in SUMMARY_KEYS if k in results[0]['metrics']}
    means.update(problems=len(rows), samples=args.samples, seed=args.seed, model=args.model,
                 model_path=str(args.model_path), adapter=args.adapter, generation_seconds=seconds)
    print('EVAL', json.dumps(means), flush=True)
    Path(str(out) + '.summary.json').write_text(json.dumps(means, indent=2))
    if args.wandb_project:
        log_wandb(args, out, means)


def log_wandb(args, out, means):
    import os
    try:
        import wandb
    except ImportError:
        print('wandb not installed; summary not logged')
        return
    mode = os.environ.get('WANDB_MODE') or ('online' if os.environ.get('WANDB_API_KEY') or _netrc_has_wandb() else 'offline')
    run = wandb.init(project=args.wandb_project, group=args.wandb_group, name=f'{args.wandb_group}-{args.split}',
                     job_type='eval', mode=mode, dir=str(out.parent), config={k: means[k] for k in
                     ('problems', 'samples', 'seed', 'model', 'adapter')})
    run.summary.update({f'{args.split}/{k}': v for k, v in means.items() if isinstance(v, (int, float))})
    run.finish()


def _netrc_has_wandb():
    path = Path.home() / '.netrc'
    return path.exists() and 'api.wandb.ai' in path.read_text()


if __name__ == '__main__':
    main()
