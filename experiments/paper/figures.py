"""Replot the five report figures from archived data. Requires NumPy and Matplotlib."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from analyze import ROOT, bounds, index_patterns, rows

out = ROOT / "figures"
out.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "font.size": 8.7,
        "axes.titlesize": 9.3,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "text.color": "#192D41",
        "axes.labelcolor": "#22364B",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#9AA8B4",
        "axes.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.color": "#304056",
        "ytick.color": "#304056",
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.frameon": False,
        "legend.fontsize": 8.4,
        "pdf.fonttype": 42,
        "lines.linewidth": 1.55,
        "mathtext.fontset": "stixsans",
    }
)
F, A, G, E = "Frequency", "Adaptive", "GRPO", "Entropy"
allm = [G, E, F, A]
C = {G: "#273F64", F: "#007B72", A: "#C14A12", E: "#91589E"}
S = {G: "-", F: "-", A: (0, (4, 1.6)), E: (0, (1.5, 1.3))}
M = {G: "o", F: "^", A: "D", E: "s"}


def legend(f, ms=allm, toy=False):
    names = {
        G: "Correctness" if toy else G,
        E: "GRPO + entropy",
        A: "Constrained",
        F: "Frequency",
    }
    f.legend(
        [Line2D([0], [0], color=C[m], ls=S[m], marker=M[m], ms=3.8) for m in ms],
        [names[m] for m in ms],
        loc="upper center",
        bbox_to_anchor=(0.51, 1.015),
        ncol=len(ms),
        columnspacing=1.35,
        handlelength=2.0,
        handletextpad=0.45,
    )


def save(f, n):
    f.savefig(out / (n + ".pdf"), metadata={"Creator": "CIS 6200"})
    plt.close(f)


def style(a, title, x, y, pct=False, label=None):
    a.set_title(title, pad=5)
    a.set_xticks(x)
    a.set_xlim(x[0], x[-1])
    a.set_ylim(*y)
    a.grid(axis="y", color="#D9E1E7", lw=0.55)
    if pct:
        a.yaxis.set_major_formatter(PercentFormatter(1, 0))
    if label:
        a.set_xlabel(label, labelpad=1.5)


def line(a, x, y, m, mk=1, **kw):
    a.plot(
        x,
        y,
        color=C[m],
        ls=S[m],
        marker=M[m],
        markevery=mk,
        ms=3.2,
        markeredgewidth=0.45,
        clip_on=False,
        **kw,
    )


def data(t, m, k):
    return np.array([float(d[k]) for d in t if d["method"] == m])


def ema(x):
    a = [x[0]]
    for v in x[1:]:
        a.append(0.9 * a[-1] + 0.1 * v)
    return a


train, dev, test, toy, counts = [
    rows(n) for n in ["train", "dev", "test", "synthetic", "batch_counts"]
]
f, ax = plt.subplots(1, 2, figsize=(6.35, 2.06))
f.subplots_adjust(left=0.078, right=0.98, bottom=0.214, top=0.702, wspace=0.20)
legend(f, [G, F, A], True)
for j, k in enumerate(["accuracy", "D16"]):
    a = ax[j]
    style(
        a,
        ["(a)  Accuracy", r"(b)  Distinct solutions $D_{16}$"][j],
        [0, 1000, 2000, 3000],
        [(0.25, 1.035), (0, 8.1)][j],
        j == 0,
        "Updates per task",
    )
    if j == 0:
        a.set_yticks([0.3, 0.5, 0.75, 1])
        a.axhline(0.97944369, ls=":", lw=0.95, color="#596775")
        ins = a.inset_axes([0.37, 0.17, 0.585, 0.46])
        ins.set(xlim=(0, 300), ylim=(0.27, 1.05), xticks=[0, 150, 300], yticks=[0.3, 1])
        ins.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ins.tick_params(labelsize=7, pad=1)
        ins.set_title("First 300 updates", fontsize=7.3, pad=2)
    else:
        a.set_yticks([0, 2, 4, 6, 8])
    for m in [G, F, A]:
        x = np.arange(0, 3001, 25)
        v = np.array(
            [[float(r[k]) for r in toy if r["method"] == m and int(r["step"]) == t] for t in x]
        )
        a.fill_between(
            x, v.mean(1) - v.std(1, ddof=1), v.mean(1) + v.std(1, ddof=1), color=C[m], alpha=0.2
        )
        line(a, x, v.mean(1), m, 20)
        if not j:
            line(ins, x[:13], v.mean(1)[:13], m, 6, lw=1.1)
save(f, "synthetic")

# Figure 3. The same held-out samples support all budgets.
budgets = np.array([1, 2, 4, 8, 16, 32, 64])


def curve(method):
    return np.array(
        [data(test, method, key)[0] for key in ["q", "D2", "D4", "D8", "D16", "D32", "unique"]]
    )


def budget_axis(ax, title, limits):
    ax.set_xscale("log", base=2)
    style(ax, title, budgets, limits, False, "Draws per task")
    ax.set_xticks(budgets, labels=budgets)


f, (a, b) = plt.subplots(1, 2, figsize=(6.65, 2.46))
f.subplots_adjust(left=0.065, right=0.976, bottom=0.20, top=0.735, wspace=0.32)
legend(f)
budget_axis(a, r"(a)  Test coverage $D_N$", (0, 4.2))
for m in allm:
    line(a, budgets, curve(m), m)
budget_axis(b, "(b)  Frequency minus GRPO", (-0.088, 0.023))
b.set_yticks([-0.08, -0.04, 0, 0.02])
b.axhline(0, color=C[G], lw=0.85)
diff = curve(F) - curve(G)
line(b, budgets, diff, F)
for ix, dx, dy in [(1, -12, -17), (4, -39, -5), (6, -38, -2)]:
    b.annotate(
        f"{diff[ix]:+.3f}".replace("-", "−"),
        (budgets[ix], diff[ix]),
        xytext=(dx, dy),
        textcoords="offset points",
        color=C[F],
        fontsize=8,
    )
save(f, "tradeoff")
f, ax = plt.subplots(2, 2, figsize=(6.35, 3.79))
f.subplots_adjust(left=0.069, right=0.978, bottom=0.112, top=0.854, wspace=0.245, hspace=0.515)
legend(f)
for j, (a, title, y) in enumerate(
    zip(
        ax.flat,
        [
            "(a)  Training accuracy",
            "(b)  Validation accuracy",
            r"(c)  Validation coverage $D_{16}$",
            "(d)  Policy entropy (nats per token)",
        ],
        [0.62, 0.52, 3, 1.35],
    )
):
    style(a, title, np.arange(0, 401, 100), (0, y), j < 2, "Training step" if j > 1 else None)
    if j < 2:
        a.set_yticks(np.arange(0, y, 0.2))
    a.axvline(350, color="#76869B", lw=0.8, ls=(0, (2.5, 2.5)), zorder=1)
    for m in allm:
        if j in [0, 3]:
            x = data(train, m, "step")
            v = data(train, m, ["accuracy", "entropy"][j == 3])
            a.plot(x, v, color=C[m], lw=0.35, alpha=0.15)
            if j == 0:
                line(a, x, ema(v), m, 60)
            else:
                line(a, x[9::10], v.reshape(-1, 10).mean(1), m, 6)
        else:
            line(a, data(dev, m, "step"), data(dev, m, "accuracy" if j == 1 else "D16"), m, 1)
save(f, "main")
f, (a, b) = plt.subplots(1, 2, figsize=(6.35, 1.98))
f.subplots_adjust(left=0.079, right=0.98, bottom=0.22, top=0.82, wspace=0.23)
for j, (ax, ttl) in enumerate(
    zip([a, b], ["(a)  Smoothed training accuracy", r"(b)  Accuracy multiplier $\lambda_t$"])
):
    style(
        ax,
        ttl,
        np.arange(0, 401, 100),
        (0, 0.47) if j == 0 else (0, 5.6),
        j == 0,
        "Training step",
    )
    line(ax, data(train, A, "step"), data(train, A, "ema" if j == 0 else "weight"), A, 55)
a.axhline(0.3835, color=C[G], ls=":", lw=1.2)
a.text(14, 0.405, "Target 38.35%", color=C[G], fontsize=8)
b.axvline(96, ls=":", lw=1, color=C[G])
b.text(112, 3.78, "First at cap, step 96", fontsize=8, color=C[G])
save(f, "adaptive")

# Figure 4. Recover tight upper bounds from aggregate counts as in Appendix G.
index = index_patterns()
f, (a, b, c) = plt.subplots(1, 3, figsize=(8.55, 2.72))
f.subplots_adjust(left=0.058, right=0.982, bottom=0.22, top=0.75, wspace=0.37)
legend(f)
budget_axis(a, "(a)  Gain vs. Entropy", (-0.05, 0.60))
a.axhline(0, lw=0.9, color=C[E], ls=":")
style(
    b, r"(b)  Validation $D_{16}$", [0, 0.15, 0.30, 0.45], (0, 3.05), False, "Validation accuracy"
)
b.set_xlim(0, 0.51)
b.xaxis.set_major_formatter(PercentFormatter(1, 0))
b.axvspan(0.34, 0.365, color="#829BBE", alpha=0.22)
for m in allm:
    if m != E:
        line(a, budgets, curve(m) - curve(E), m)
    u, v = data(dev, m, "accuracy"), data(dev, m, "D16")
    b.scatter(u, v, c=C[m], marker=M[m], alpha=0.75, s=15, linewidths=0)
    b.scatter(u[-1], v[-1], facecolors="none", edgecolors=C[m], s=67, lw=1.1)
style(c, "(c)  Group signal", [0, 1, 2, 3], (0, 0.55), True, "Training step block")
c.set_xlim(-0.56, 3.56)
c.set_xticks(range(4), ["1–100", "101–200", "201–300", "301–400"], fontsize=7, rotation=14)
c.set_yticks([0, 0.15, 0.30, 0.45])
for m, offset in [(F, -0.18), (A, 0.18)]:
    batches = [tuple(int(r[k]) for k in "CPSUG") for r in counts if r["method"] == m]
    totals = np.array([(t[-1], bounds(index, 16, *t, m == F)[1]) for t in batches])
    repeat, upper = totals.reshape(4, 100, 2).sum(1).T
    centers = np.arange(4) + offset
    c.bar(centers, repeat / 1600, width=0.34, color=C[m], alpha=0.32)
    c.bar(centers, upper / 1600, width=0.34, color=C[m])

c.legend(
    handles=[
        Patch(facecolor="#B4C0CF", label="Repeat rate"),
        Patch(facecolor="#415572", label="Upper bound"),
    ],
    loc="upper left",
    borderaxespad=0.12,
    handlelength=1.0,
    handletextpad=0.45,
    fontsize=8,
)
save(f, "late")
