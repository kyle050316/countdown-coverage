"""Reproduce the paper's aggregate diagnostics. Python 3.10+, standard library."""

import csv
import json
import math
import statistics as st
from collections import defaultdict
from itertools import combinations_with_replacement as combs
from itertools import pairwise, product
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / "data" / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def averages(xs):
    return st.mean(xs), st.stdev(xs)


def index_patterns(batch=16):
    # List every possible collection of nonsingleton classes. Groups with no
    # repeat can accommodate any number from 0 to 5 correct singletons.
    index = defaultdict(list)
    types = [(2,), (3,), (4,), (5,), (2, 2), (3, 2)]
    for g in range(batch + 1):
        for groups in combs(types, g):
            flat = sum(groups, ())
            key = (g, len(flat), sum(flat), sum(math.comb(n, 2) for n in flat))
            free = sorted([5 - sum(v) for v in groups if sum(v) < 5], reverse=True)
            index[key].append((free, groups.count((3, 2))))
    return index


def bounds(index, batch, c, p, s, u, g, frequency):
    options = []
    for free, n32 in index[g, u - s, c - s, p]:
        required = max(0, s - (batch - g) * 5)
        if required > sum(free):
            continue
        lo = 0
        while required > 0:
            required -= free[lo]
            lo += 1
        extra = n32 if frequency else 0
        options.append((lo + extra, min(s, len(free)) + extra))
    assert options, (batch, c, p, s, u, g)
    return min(a for a, b in options), max(b for a, b in options)


def check_small():
    # Independent exhaustive check of the bounds over every 3-group batch.
    parts = [v for n in range(6) for v in combs(range(1, 6), n) if sum(v) <= 5]
    ix = index_patterns(3)
    for freq in [True, False]:
        cases = defaultdict(list)
        for groups in combs(parts, 3):
            flat = sum(groups, ())
            key = (
                sum(flat),
                sum(math.comb(n, 2) for n in flat),
                flat.count(1),
                len(flat),
                sum(max(v, default=0) > 1 for v in groups),
            )
            cases[key].append(sum(len(set(v)) > 1 and (freq or 1 in v) for v in groups))
        for key, opts in cases.items():
            assert bounds(ix, 3, *key, freq) == (min(opts), max(opts))


def check_scores():
    # Enumerate every small batch. Compute score contributions to all logits.
    probs = (0.37, 0.23, 0.11, 0.29)
    for b in [3, 4, 5, 6]:
        for d in range(2, b + 1):
            raw = [0.0] * 4
            centered = [0.0] * 4
            for y in product(range(4), repeat=b):
                prob = math.prod(probs[i] for i in y)
                w = [
                    math.comb(b - y.count(a), d - 1) / math.comb(b - 1, d - 1) if a < 3 else 0
                    for a in y
                ]
                for j in range(4):
                    v = prob * ((y[0] == j) - probs[j])
                    raw[j] += w[0] * v
                    centered[j] += (w[0] - sum(w) / b) * v * b / (b - 1)
            for j in range(4):

                def grad(t):
                    return sum(
                        (1 - probs[i]) ** (t - 1) * probs[i] * ((i == j) - probs[j])
                        for i in range(3)
                    )

                a = (d - 1) / (b - 1)
                assert abs(grad(d) - raw[j]) < 1e-12
                assert abs((1 - a) * grad(d) + a * grad(d - 1) - centered[j]) < 1e-12


def normalized_auc(curve, metric):
    """Trapezoidal area divided by the length of the training interval."""
    points = [(int(r["step"]), float(r[metric])) for r in curve]
    area = sum((t1 - t0) * (y0 + y1) / 2 for (t0, y0), (t1, y1) in pairwise(points))
    return area / (points[-1][0] - points[0][0])


def validation_table():
    print("Validation (Table 6): normalized AUC and first checkpoint at 40% accuracy")
    curves = defaultdict(list)
    for row in rows("dev"):
        curves[row["method"]].append(row)

    first = {}
    for method, curve in curves.items():
        curve.sort(key=lambda r: int(r["step"]))
        acc, d4, d16 = (normalized_auc(curve, k) for k in ("accuracy", "D4", "D16"))
        step = next((int(r["step"]) for r in curve if float(r["accuracy"]) >= 0.40), None)
        first[method] = step
        print(
            f"{method:10} accuracy={acc:.2%}  D4={d4:.3f}  D16={d16:.3f}  "
            f"step={step if step is not None else 'not reached'}"
        )
    if first["GRPO"] is not None and first["Frequency"] is not None:
        lead = first["GRPO"] - first["Frequency"]
        print(f"Frequency lead over GRPO at 40% accuracy: {lead} steps")


def tables():
    print("Test results (Table 2)")
    for row in rows("test"):
        print(
            f"{row['method']:10} q={float(row['q']):.2%}  D16={float(row['D16']):.4f}  D32={float(row['D32']):.4f}"
        )
    # A class occurring n times is missed by C(64-n, N) of the C(64, N) subsets.
    counts = [
        json.loads(line)["counts"]
        for line in (ROOT / "data/entropy_counts.jsonl").read_text().splitlines()
    ]
    for N in (1, 2, 4, 8, 16, 32, 64):
        d = st.mean(
            sum(1 - math.comb(64 - n, N) / math.comb(64, N) for n in task) for task in counts
        )
        print(f"Entropy D{N} = {d:.5f}")
    print("Categorical policies (Table 3)")
    for step in (300, 3000):
        records = [r for r in rows("toy_checkpoints") if int(r["step"]) == step]
        for method in sorted({r["method"] for r in records}):
            group = [r for r in records if r["method"] == method]
            q = st.mean(float(r["accuracy"]) for r in group)
            d, sd = averages([float(r["D16"]) for r in group])
            print(f"{step} {method:20} q={q:.3%}  D16={d:.3f} ± {sd:.3f}")
    print("Extreme concentration (Table 5)")
    for r in rows("factorized"):
        print(
            f"{r['parameterization']} rho={r['rho']} step={r['step']}  "
            f"min q={float(r['min_accuracy_mean']):.2%}  q={float(r['accuracy_mean']):.2%}  "
            f"D16={float(r['D16_mean']):.3f}",
        )
    validation_table()
    print("Small model (Table 11)")
    for method in ("initial", "binary", "coverage"):
        group = [r for r in rows("pilot_05B") if r["model"].startswith(method)]
        stats = []
        for key in ("q", "D16", "D32", "extraD32"):
            values = [float(r[key]) for r in group]
            fmt = ".3%" if key == "q" else ".4f"
            result = f"{key}={st.mean(values):{fmt}}"
            if len(values) > 1 and key != "extraD32":
                result += f" ± {st.stdev(values):{fmt}}"
            stats.append(result)
        print(method, *stats)


def main_text():
    for p in [(0.2, 0.15, 0.15), (0.8, 0.0375, 0.0375), (0.35, 0.2625, 0.2625)]:
        print(
            "Theorem 1, correct masses, accuracy and D16",
            p,
            sum(p),
            sum(1 - (1 - x) ** 16 for x in p),
        )
    for step in [300, 3000]:
        a = [
            r
            for r in rows("toy_checkpoints")
            if r["initial_accuracy"] == "0.3"
            and r["shape"] == "concentrated"
            and int(r["step"]) == step
        ]

        def cov(m):
            v = [float(r["D16"]) for r in a if r["method"] == m]
            return st.mean(v)

        print(
            "Step",
            step,
            "corrected with rescaling minus raw centered",
            cov("collision_corrected") - cov("collision_centered"),
        )
    dev = rows("dev")
    train = rows("train")
    for m in ("GRPO", "Frequency", "Entropy", "Adaptive"):
        v = [r for r in dev if r["method"] == m]
        t = [r for r in train if r["method"] == m]
        for lo, hi in [(176, 225), (351, 400)]:
            print(
                m,
                lo,
                hi,
                "mean training accuracy",
                st.mean(float(r["accuracy"]) for r in t[lo - 1 : hi]),
            )
        if m in ("GRPO", "Frequency"):
            r = min(v, key=lambda r: abs(float(r["accuracy"]) - 0.35))
            print(m, "nearest 35% (post hoc)", r["step"], r["accuracy"], r["D16"])
        for r in v:
            if int(r["step"]) in (350, 375):
                print(m, r["step"], r["accuracy"], r["D16"])
        if m == "Adaptive":
            cap = [r for r in t if float(r["weight"]) == 5]
            print(
                "First step at cap, EMA, total capped steps",
                cap[0]["step"],
                cap[0]["ema"],
                len(cap),
            )
    d = {r["method"]: r for r in rows("test")}

    def diff(k, ref="GRPO"):
        return float(d["Frequency"][k]) - float(d[ref][k])

    print(
        "Figure 3b, Frequency minus GRPO",
        [diff(k) for k in ("q", "D2", "D4", "D8", "D16", "D32", "unique")],
    )
    print("Frequency minus entropy, q and D16", diff("q", "Entropy"), diff("D16", "Entropy"))
    print(
        "Two-draw change, twice the accuracy gain and extra collisions",
        2 * diff("q"),
        2 * diff("q") - diff("D2"),
    )
    print(
        "Gap beyond first solution, share",
        diff("D16") - diff("pass16"),
        1 - diff("pass16") / diff("D16"),
    )
    print(
        "Tasks with multiple classes",
        sum(x > 1 for x in json.loads((ROOT / "data" / "test_K.json").read_text())),
    )


def main():
    tables()
    main_text()
    check_scores()
    check_small()
    index = index_patterns()
    for name in ["Frequency", "Adaptive", "GRPO", "Entropy"]:
        batches = [
            tuple(int(r[k]) for k in "CPSUG") for r in rows("batch_counts") if r["method"] == name
        ]
        print(
            name, "repeated groups, lower & upper bounds for Frequency and Constrained contrasts"
        )
        for lo, hi in [(0, 100), (100, 200), (200, 300), (300, 400), (0, 400)]:
            counts = [
                (b[-1], *bounds(index, 16, *b, True), *bounds(index, 16, *b, False))
                for b in batches[lo:hi]
            ]
            totals = list(map(sum, zip(*counts)))
            print(lo + 1, hi, totals, [round(t * 100 / (16 * (hi - lo)), 3) for t in totals])
    data = rows("test")
    for row in data:
        q, d2, d16, p16, d32, p32 = [
            float(row[k]) for k in ["q", "D2", "D16", "pass16", "D32", "pass32"]
        ]
        print(
            row["method"],
            "pair match, additional classes @16 and @32, repeats @16:",
            2 * q - d2,
            d16 - p16,
            d32 - p32,
            16 * q - d16,
        )
    for k in ["toy", "test"]:
        if k == "toy":
            tasks = json.loads((ROOT.parent / "toy/tasks.json").read_text())
            counts = [t["K"] for t in tasks if t["K"] > 1]
        else:
            counts = json.loads((ROOT / "data/test_K.json").read_text())
        print(
            k,
            len(counts),
            st.median(counts),
            sum(counts),
            st.mean(i * (1 - (1 - 1 / i) ** 16) for i in counts),
        )
    data = rows("toy_matched")
    for q in [0.3, 0.8]:
        for shape in ["balanced", "concentrated"]:
            records = [
                r for r in data if r["shape"] == shape and float(r["initial_accuracy"]) == q
            ]
            methods = sorted(set(r["method"] for r in records))
            for m in methods:
                print(
                    q,
                    shape,
                    m,
                    *[
                        averages([float(r[key]) for r in records if r["method"] == m])
                        for key in ["accuracy", "D16", "D32", "conditional_collision"]
                    ],
                )
            if q == 0.3 and shape == "concentrated":
                for key in ["D16", "accuracy"]:

                    def paired(m):
                        return {r["seed"]: float(r[key]) for r in records if r["method"] == m}

                    a = paired("singleton_adaptive")
                    f = paired("singleton_fixed")
                    mean, sd = averages([a[k] - f[k] for k in a])
                    err = 2.093024054 * sd / math.sqrt(len(a))
                    print("paired", key, mean, mean - err, mean + err)


if __name__ == "__main__":
    main()
