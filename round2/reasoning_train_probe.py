"""Use the existing trainer with isolated few-shot reasoning prompts and final-answer scoring."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reasoning_probe as probe
import train_v2 as trainer


if __name__ == '__main__':
    root = Path(sys.argv[sys.argv.index('--root') + 1])
    warm = [json.loads(s) for s in (root / 'code/round2/data/warm.jsonl').read_text().splitlines()]
    for row in warm:
        if not any(x['nums'] == row['nums'] and x['target'] == row['target'] for x in probe.EXAMPLES):
            probe.EXAMPLES.append(row)
        if len(probe.EXAMPLES) == 2:
            break
    trainer.prompt = lambda row: probe.prompt(row, 'fewshot_reasoning')
    trainer.verify = lambda text, nums, target: probe.score(text, {'nums': nums, 'target': target}, 'fewshot_reasoning')[:3]
    trainer.main()
