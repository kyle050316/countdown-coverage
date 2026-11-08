"""Optional integration sketch for exactly TRL 0.26.0, ONE GPU only.

The primary executable path is train.py. This adapter is source-audited, not a
GPU-tested alternative. Pass Dataset rows containing prompt, nums, target, id.
TRL calls this function on the full local generation batch before shuffling.
"""
from collections import Counter
from core import verify

B = 8
EOS_IDS = {151643, 151645}  # Verified pinned Qwen2.5-0.5B-Instruct config.


def collision_reward(completions, completion_ids, nums, target, id, **kwargs):
    import torch.distributed as dist
    assert not dist.is_initialized() or dist.get_world_size() == 1, 'Gather full groups before reward on multiple GPUs'
    assert len(completions) % B == 0
    rewards = []
    for start in range(0, len(completions), B):
        stop = start + B
        assert len(set(id[start:stop])) == 1, 'A group crossed problem boundaries'
        signatures = []
        for j in range(start, stop):
            text = completions[j]
            if isinstance(text, list): text = text[0]['content']
            ended = bool(completion_ids[j]) and completion_ids[j][-1] in EOS_IDS
            signatures.append(verify(text, nums[j], target[j])[1] if ended else None)
        counts = Counter(s for s in signatures if s is not None)
        for s in signatures:
            c = float(s is not None)
            ell = (counts[s] - 1) / (B - 1) if s is not None else 0.
            # TRL subtracts group mean exactly ONCE after this function returns.
            rewards.append(B / (B - 1) * c - B / (B - 2) * ell)
    return rewards


def config(output_dir):
    import trl
    from trl import GRPOConfig
    assert trl.__version__ == '0.26.0'
    return GRPOConfig(output_dir=output_dir, per_device_train_batch_size=2,
        gradient_accumulation_steps=32, generation_batch_size=64,
        num_generations=B, max_completion_length=64, num_iterations=1,
        loss_type='dr_grpo', scale_rewards='none', beta=0.,
        temperature=1., top_p=1., top_k=0, repetition_penalty=1.,
        disable_dropout=True, mask_truncated_completions=False,
        use_vllm=False, learning_rate=5e-5, max_steps=300,
        bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant':False}, report_to='none')

# Before adopting TRL, compare its raw tokens and decoded completions against
# train.py: the trainer's tokenizer EOS handling and special-token removal may
# differ. The primary train.py path preserves non-terminal special tokens and
# marks them invalid. Never mix pipelines in the primary experiment.
