"""Countdown task definition shared by the verl reward, data conversion and evaluation.

Prompt: TinyZero (Jiayi-Pan/TinyZero, examples/data_preprocess/countdown.py,
template_type='qwen-instruct'), verbatim, except for the assistant prefill
"Let me solve this step by step.\\n<think>": verl builds prompts from chat
messages with add_generation_prompt=True and cannot express a prefill.

Correctness: the repository's strict verifier (core.verify) applied to the LAST
<answer>...</answer> span. This is stricter than TinyZero's eval()-based check
(exact Fraction arithmetic, no unary minus, decimals, '**' or '//').
"""
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_core():
    """Load the repository's core.py under a unique name (a generic `core` may clash in verl workers)."""
    name = 'countdown_coverage_core'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / 'core.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


core = _load_core()
verify = core.verify

DATA_SOURCE = 'countdown_coverage'

SYSTEM_PROMPT = ('You are a helpful assistant. You first thinks about the reasoning process '
                 'in the mind and then provides the user with the answer.')
USER_TEMPLATE = (' Using the numbers {numbers}, create an equation that equals {target}. '
                 'You can use basic arithmetic operations (+, -, *, /) and each number can only '
                 'be used once. Show your work in <think> </think> tags. And return the final '
                 'answer in <answer> </answer> tags, for example <answer> (1 + 2) / 3 </answer>.')

# Pinned Hugging Face snapshots. Download them with scripts/setup_verl.sh --models.
MODELS = {
    'qwen25_3b': {'repo': 'Qwen/Qwen2.5-3B-Instruct',
                  'revision': 'aa8e72537993ba99e69dfaafa59ed015b17504d1',
                  'chat_template_kwargs': {}},
    'qwen3_4b': {'repo': 'Qwen/Qwen3-4B',
                 'revision': '1cfa9a7208912126459214e8b04321603b3df60c',
                 # Non-thinking mode: the TinyZero prompt asks for its own <think> block.
                 'chat_template_kwargs': {'enable_thinking': False}},
}

ANSWER_RE = re.compile(r'<answer>(.*?)</answer>', re.DOTALL)


def build_messages(nums, target):
    return [{'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': USER_TEMPLATE.format(numbers=list(nums), target=target)}]


def extract_answer(text):
    """Content of the last complete <answer>...</answer> span, or None."""
    matches = ANSWER_RE.findall(text)
    return matches[-1].strip() if matches else None


def judge(text, nums, target):
    """Returns (has_answer_tag, correct, signature_or_None, reason)."""
    answer = extract_answer(text)
    if answer is None:
        return 0., False, None, 'no_answer'
    ok, sig, reason = verify(answer, [int(x) for x in nums], int(target))
    return 1., ok, (sig if ok else None), reason
