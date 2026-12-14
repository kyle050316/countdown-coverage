"""Frequency updates under flat and factorized policies."""

import argparse
import csv
import itertools
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path

B, LR, K, Q0 = 8, 0.3, 10, 0.99
WEIGHTS = (1.0,)
PARAMETERIZATIONS = ("flat", "factorized")
SHARES = (0.99, 0.999)
SPREAD = 0.75


def softmax(z):
    e = [math.exp(x - max(z)) for x in z]
    return [x / sum(e) for x in e]


def exact_gradient(p, weight):
    scores = [1 - weight * x for x in p[:-1]] + [0.0]
    mean = sum(x * a for x, a in zip(p, scores))
    return [x * (a - mean) for x, a in zip(p, scores)]


def group_gradient(p, counts, weight):
    size = sum(counts.values())
    error = len(p) - 1
    cbar = 1 - counts.get(error, 0) / size
    collisions = {i: (n - 1) / (size - 1) if i != error else 0.0 for i, n in counts.items()}
    lbar = sum(counts[i] * ell for i, ell in collisions.items()) / size
    a = {
        i: size / (size - 1) * (float(i != error) - cbar)
        - weight * size / (size - 2) * (ell - lbar)
        for i, ell in collisions.items()
    }
    mean = sum(counts[i] * a[i] for i in counts) / size
    g = [counts.get(i, 0) * a.get(i, 0.0) / size - x * mean for i, x in enumerate(p)]
    return g, all(abs(v) < 1e-12 for v in a.values())


def check_gradient():
    # Exact expectation over every ordered group in a small K=2, B=4 case.
    p = [0.61, 0.17, 0.22]
    for weight in WEIGHTS:
        actual = [0.0] * len(p)
        for group in itertools.product(range(len(p)), repeat=4):
            mass = math.prod(p[i] for i in group)
            g, _ = group_gradient(p, Counter(group), weight)
            for i, x in enumerate(g):
                actual[i] += mass * x
        assert max(abs(a - b) for a, b in zip(actual, exact_gradient(p, weight))) < 1e-12


def run(parameterization, rho, mode, seed, budgets):
    weight = 1.0
    p0 = [Q0 * rho] + [Q0 * (1 - rho) / (K - 1)] * (K - 1) + [1 - Q0]
    z = [math.log(x) for x in p0]
    gate = math.log(Q0 / (1 - Q0))
    conditional_logits = [math.log(x / Q0) for x in p0[:-1]]
    rng = random.Random(seed)
    first_spread = first_joint = None
    min_q = 1.0
    zero = 0
    checkpoints, trajectory = [], []
    stop = max(budgets)
    for step in range(stop + 1):
        if parameterization == "flat":
            p = softmax(z)
        else:
            q_gate = 1 / (1 + math.exp(-gate))
            conditional = softmax(conditional_logits)
            p = [q_gate * x for x in conditional] + [1 - q_gate]
        q = sum(p[:-1])
        share = max(p[:-1]) / q
        min_q = min(min_q, q)
        spread = share <= SPREAD
        joint = spread and q >= 0.98
        if spread and first_spread is None:
            first_spread = step
        if joint and first_joint is None:
            first_joint = step
        if step % 100 == 0 or step in budgets:
            collision = sum(x * x for x in p[:-1])
            row = dict(
                parameterization=parameterization,
                rho=rho,
                mode=mode,
                seed=seed,
                step=step,
                accuracy=q,
                dominant_share=share,
                D16=sum(-math.expm1(16 * math.log1p(-x)) for x in p[:-1]),
                D2=2 * q - collision,
                objective=q - weight * collision / 2,
                min_accuracy=min_q,
                spread=int(spread),
                joint=int(joint),
            )
            trajectory.append(row)
            if step in budgets:
                checkpoints.append(
                    dict(
                        row,
                        first_spread=first_spread,
                        first_joint=first_joint,
                        zero_fraction=zero / step if mode == "sampled" else None,
                    )
                )
        if step == stop:
            break
        if mode == "expected":
            gradient = exact_gradient(p, weight)
        else:
            counts = Counter(rng.choices(range(K + 1), weights=p, k=B))
            gradient, is_zero = group_gradient(p, counts, weight)
            zero += is_zero
        if parameterization == "flat":
            z = [x + LR * g for x, g in zip(z, gradient)]
        else:
            # Chain rule through equivalent flat logits:
            # z_i = gate + log conditional_i and z_error = 0.
            gate_gradient = sum(gradient[:-1])
            gate += LR * gate_gradient
            conditional_logits = [
                x + LR * (g - pi * gate_gradient)
                for x, g, pi in zip(conditional_logits, gradient[:-1], conditional)
            ]
    return checkpoints, trajectory


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    check_gradient()
    budgets = (100, 300) if args.quick else (3000, 10000)
    seeds = 2 if args.quick else 20
    out = Path(__file__).resolve().parent / (
        "factorized_quick" if args.quick else "factorized_results"
    )
    out.mkdir(exist_ok=True)
    checkpoints, trajectory, summary = [], [], []
    for rho, parameterization, mode in itertools.product(
        SHARES, PARAMETERIZATIONS, ("expected", "sampled")
    ):
        rows = []
        for seed in (-1,) if mode == "expected" else range(seeds):
            checks, trace = run(parameterization, rho, mode, seed, budgets)
            rows.extend(checks)
            trajectory.extend(trace)
        checkpoints.extend(rows)
        for step in budgets:
            batch = [r for r in rows if r["step"] == step]
            result = dict(
                parameterization=parameterization, rho=rho, mode=mode, step=step, runs=len(batch)
            )
            for key in (
                "accuracy",
                "dominant_share",
                "D16",
                "D2",
                "min_accuracy",
                "spread",
                "joint",
            ):
                result[key + "_mean"] = statistics.mean(r[key] for r in batch)
            for key in ("first_spread", "first_joint"):
                hits = [r[key] for r in batch if r[key] is not None]
                result[key + "_hits"] = len(hits)
                result[key + "_median_among_hits"] = statistics.median(hits) if hits else None
            summary.append(result)
        print(
            f"Completed rho={rho}, parameterization={parameterization}, mode={mode}", flush=True
        )
    write_csv(out / "summary.csv", summary)
    write_csv(out / "per_run.csv", checkpoints)
    write_csv(out / "trajectories.csv", trajectory)
    (out / "config.json").write_text(
        json.dumps(
            dict(
                K=K,
                B=B,
                lr=LR,
                initial_accuracy=Q0,
                rho=SHARES,
                weight=1.0,
                parameterizations=PARAMETERIZATIONS,
                budgets=budgets,
                sampled_seeds=list(range(seeds)),
                spread_threshold=SPREAD,
                joint_accuracy_threshold=0.98,
                note="Expected runs deterministic. Checkpoints are prefixes of the same trajectory.",
            ),
            indent=2,
        )
    )
    print("Done. Results:", out)


if __name__ == "__main__":
    main()
