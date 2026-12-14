"""Singleton rewards with a fixed or adaptive accuracy multiplier."""

import json
import math
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from run_experiment import initial_policy, metrics, softmax

ROOT = Path(__file__).resolve().parent
N = 8
STEPS = 3000
SEEDS = 20
RATE = 0.3
DUAL_RATE = 0.05
DELTA = 0.02
METHODS = ("singleton_only", "singleton_fixed", "singleton_adaptive")


def policy_step(p, counts, coefficient):
    k = len(p) - 1
    advantage = {i: coefficient + float(n == 1) if i < k else 0.0 for i, n in counts.items()}
    mean_a = sum(counts[i] * advantage[i] for i in counts) / N
    return [counts.get(i, 0) * advantage.get(i, 0) / N - p[i] * mean_a for i in range(k + 1)]


def run_configuration(job):
    q, shape, tasks, qmin = job
    rows = []
    feedback = []
    final = []
    for method in METHODS:
        for seed in range(SEEDS):
            states = []
            for index, task in tasks:
                p = initial_policy(task["K"], q, shape)
                states.append(
                    dict(
                        task=task,
                        z=list(map(math.log, p)),
                        rng=random.Random(seed + 10000 * index),
                        minimum=q,
                        zero=0,
                    )
                )
            # The multiplier is shared by all tasks in this seed.
            coefficient = 0.0 if method == "singleton_only" else 1.0
            smoothed = None
            for step in range(STEPS + 1):
                correct_sum = singleton_sum = 0
                for state in states:
                    task = state["task"]
                    k = task["K"]
                    p = softmax(state["z"])
                    m = metrics(p)
                    state["minimum"] = min(state["minimum"], m["accuracy"])
                    if step % 25 == 0:
                        row = dict(
                            task_id=task["id"],
                            K=k,
                            task_group=task["group"],
                            initial_accuracy=q,
                            shape=shape,
                            method=method,
                            seed=seed,
                            step=step,
                            **m,
                        )
                        row.update(
                            D8=sum(1 - (1 - v) ** 8 for v in p[:-1]),
                            minimum_accuracy=state["minimum"],
                            lambda_used=coefficient,
                            q_min=qmin,
                        )
                        rows.append(row)
                        if step == STEPS:
                            final.append({**row, "zero_signal_fraction": state["zero"] / STEPS})
                    if step == STEPS:
                        continue
                    counts = Counter(state["rng"].choices(range(k + 1), weights=p, k=N))
                    correct_sum += N - counts.get(k, 0)
                    singleton_sum += sum(n == 1 for i, n in counts.items() if i < k)
                    gradient = policy_step(p, counts, coefficient)
                    state["zero"] += all(abs(g) < 1e-12 for g in gradient)
                    state["z"] = [z + RATE * g for z, g in zip(state["z"], gradient)]
                if step == STEPS:
                    break
                batch_accuracy = correct_sum / (N * len(states))
                smoothed = (
                    batch_accuracy if smoothed is None else 0.9 * smoothed + 0.1 * batch_accuracy
                )
                next_coefficient = (
                    max(0.0, coefficient + DUAL_RATE * (qmin - smoothed))
                    if method == "singleton_adaptive"
                    else coefficient
                )
                if step % 25 == 0 or step == STEPS - 1:
                    feedback.append(
                        dict(
                            initial_accuracy=q,
                            shape=shape,
                            method=method,
                            seed=seed,
                            step=step,
                            batch_accuracy=batch_accuracy,
                            ema_accuracy=smoothed,
                            lambda_used=coefficient,
                            lambda_next=next_coefficient,
                            q_min=qmin,
                            singleton_among_correct=(
                                singleton_sum / correct_sum if correct_sum else float("nan")
                            ),
                        )
                    )
                coefficient = next_coefficient
        print(f"Completed q0={q}, {shape}, {method}", flush=True)
    tag = f"{q}_{shape}"
    pd.DataFrame(rows).to_csv(ROOT / "results" / f"trajectories_{tag}.csv", index=False)
    pd.DataFrame(feedback).to_csv(ROOT / "results" / f"feedback_{tag}.csv", index=False)
    pd.DataFrame(final).to_csv(ROOT / "results" / f"final_{tag}.csv", index=False)
    return dict(
        initial_accuracy=q,
        shape=shape,
        q_min=qmin,
        tasks=len(tasks),
        updates_per_task=STEPS,
        training_draws_per_method_seed=len(tasks) * STEPS * N,
    )


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    tasks = json.loads((ROOT / "tasks.json").read_text())
    baseline = pd.read_csv(ROOT / "experiment_results" / "trajectories.csv")
    jobs = []
    for q in (0.3, 0.8):
        for shape in ("balanced", "concentrated"):
            selected = [(i, t) for i, t in enumerate(tasks) if shape == "balanced" or t["K"] > 1]
            reference = baseline[
                (baseline.initial_accuracy == q)
                & (baseline["shape"] == shape)
                & (baseline.method == "correctness")
                & (baseline.step == STEPS)
            ].accuracy.mean()
            jobs.append((q, shape, selected, max(0.0, reference - DELTA)))
    with ProcessPoolExecutor(max_workers=4) as pool:
        configurations = list(pool.map(run_configuration, jobs))
    config = dict(
        group_size=N,
        steps=STEPS,
        seeds=SEEDS,
        learning_rate=RATE,
        dual_rate=DUAL_RATE,
        delta=DELTA,
        configurations=configurations,
    )
    (ROOT / "results/config.json").write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
