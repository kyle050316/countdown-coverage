"""Categorical policies with correctness and collision rewards."""

import csv
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = 20
UPDATES = 3000
GROUP_SIZE = 8
LEARNING_RATE = 0.3
METHODS = ("correctness", "collision_centered", "collision_corrected")


def softmax(z):
    a = max(z)
    e = [math.exp(v - a) for v in z]
    s = sum(e)
    return [v / s for v in e]


def initial_policy(k, q, shape):
    if shape == "balanced" or k == 1:
        pc = [q / k] * k
    else:
        pc = [q * 0.85] + [q * 0.15 / (k - 1)] * (k - 1)
    return pc + [1 - q]


def metrics(p):
    q = sum(p[:-1])
    pc = p[:-1]
    return {
        "accuracy": q,
        "D16": sum(-math.expm1(16 * math.log1p(-min(v, 1 - 1e-16))) for v in pc),
        "D32": sum(-math.expm1(32 * math.log1p(-min(v, 1 - 1e-16))) for v in pc),
        "conditional_collision": sum((v / q) ** 2 for v in pc),
    }


def train(k, q, shape, method, seed):
    p = initial_policy(k, q, shape)
    z = [math.log(v) for v in p]
    rng = random.Random(seed)
    zero = 0
    homogeneous_correct = 0
    all_wrong = 0
    trajectory = []
    for step in range(UPDATES + 1):
        p = softmax(z)
        if step % 25 == 0 or step == UPDATES:
            trajectory.append({"step": step, **metrics(p)})
        if step == UPDATES:
            break
        counts = Counter(rng.choices(range(k + 1), weights=p, k=GROUP_SIZE))
        cbar = 1 - counts.get(k, 0) / GROUP_SIZE
        ell = {i: (n - 1) / (GROUP_SIZE - 1) if i < k else 0.0 for i, n in counts.items()}
        lbar = sum(counts[i] * ell[i] for i in counts) / GROUP_SIZE
        A = {}
        for i in counts:
            c = float(i < k)
            if method == "correctness":
                a = GROUP_SIZE / (GROUP_SIZE - 1) * (c - cbar)
            elif method == "collision_centered":
                a = (c - cbar) - (ell[i] - lbar)
            else:
                a = GROUP_SIZE / (GROUP_SIZE - 1) * (c - cbar) - GROUP_SIZE / (GROUP_SIZE - 2) * (
                    ell[i] - lbar
                )
            A[i] = a
        zero += all(abs(a) < 1e-12 for a in A.values())
        all_wrong += counts.get(k, 0) == GROUP_SIZE
        homogeneous_correct += len(counts) == 1 and k not in counts
        meanA = sum(counts[i] * A[i] for i in counts) / GROUP_SIZE
        # Score-function gradient for categorical softmax, including baseline term.
        for i in range(k + 1):
            g = counts.get(i, 0) * A.get(i, 0) / GROUP_SIZE - p[i] * meanA
            z[i] += LEARNING_RATE * g
    return trajectory, {
        "zero_signal_fraction": zero / UPDATES,
        "all_wrong_fraction": all_wrong / UPDATES,
        "same_correct_class_fraction": homogeneous_correct / UPDATES,
    }


def main():
    tasks = json.loads((ROOT / "tasks.json").read_text())
    out = ROOT / "experiment_results"
    out.mkdir(exist_ok=True)
    finals = []
    trajfields = [
        "task_id",
        "K",
        "task_group",
        "initial_accuracy",
        "shape",
        "method",
        "seed",
        "step",
        "accuracy",
        "D16",
        "D32",
        "conditional_collision",
    ]
    with (out / "trajectories.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=trajfields)
        w.writeheader()
        for ti, t in enumerate(tasks):
            for q in (0.3, 0.8):
                # One-class tasks have no distinct balanced/concentrated conditions.
                for shape in ("balanced",) if t["K"] == 1 else ("balanced", "concentrated"):
                    for seed in range(SEEDS):
                        for method in METHODS:
                            base = {
                                "task_id": t["id"],
                                "K": t["K"],
                                "task_group": t["group"],
                                "initial_accuracy": q,
                                "shape": shape,
                                "method": method,
                                "seed": seed,
                            }
                            trajectory, diag = train(t["K"], q, shape, method, seed + 10000 * ti)
                            for row in trajectory:
                                w.writerow({**base, **row})
                            finals.append({**base, **trajectory[-1], **diag})
            print(f"Completed {ti+1}/{len(tasks)} tasks", flush=True)
    with (out / "final_per_run.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(finals[0]))
        w.writeheader()
        w.writerows(finals)
    keys = ["task_group", "initial_accuracy", "shape", "method"]
    ms = [
        "accuracy",
        "D16",
        "D32",
        "conditional_collision",
        "zero_signal_fraction",
        "all_wrong_fraction",
        "same_correct_class_fraction",
    ]
    groups = {}
    for row in finals:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    summary = []
    for key, rows in groups.items():
        row = dict(zip(keys, key))
        row["tasks"] = len(set(r["task_id"] for r in rows))
        row["seeds"] = SEEDS
        # Average tasks within each seed before computing the standard deviation.
        for metric in ms:
            seedmeans = [
                statistics.mean(r[metric] for r in rows if r["seed"] == s) for s in range(SEEDS)
            ]
            row[metric + "_mean"] = statistics.mean(seedmeans)
            row[metric + "_seed_sd"] = statistics.stdev(seedmeans) if SEEDS > 1 else 0.0
        summary.append(row)
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"Done. {len(finals)} runs. Results: {out}")


if __name__ == "__main__":
    main()
