"""Static figures for the README, in a light and a dark version (assets/*.png).

    python make_readme_assets.py

Reads only saved results (../results) and closed forms (kyle.py); runs no simulation.
"""
import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyBboxPatch
import kyle as K

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE.parent / "results"
OUT = HERE.parent / "assets"

BLUE, ORANGE = "#2a78d6", "#eb6834"
RAMP = ["#e3eefc", "#b5d1f5", "#7aaeec", "#3d86de", "#1d5fae", "#0f3d75"]
THEMES = {
    "light": dict(ink="#1f2328", muted="#59636e", grid="#d1d9e0", card="#f6f8fa", line="#d1d9e0"),
    "dark": dict(ink="#e6edf3", muted="#9198a1", grid="#3d444d", card="#151b23", line="#3d444d"),
}
SIGS, Q, SIG = np.array([0.5, 2.0]), np.array([0.5, 0.5]), 1.0
LIM = {k: f(SIGS, Q, SIG) for k, f in [("A", K.limit_A), ("K", K.limit_K), ("B", K.limit_B)]}


def style(t, base=12):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": base, "axes.titlesize": base + 1,
        "axes.labelsize": base, "xtick.labelsize": base - 1, "ytick.labelsize": base - 1,
        "legend.fontsize": base - 1, "text.color": t["ink"], "axes.labelcolor": t["ink"],
        "axes.edgecolor": t["muted"], "xtick.color": t["muted"], "ytick.color": t["muted"],
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
        "axes.titlepad": 10, "legend.frameon": False, "savefig.transparent": True,
        "pdf.fonttype": 42, "lines.linewidth": 2.0})


def lum(c):
    r, g, b = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in to_rgb(c)]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def text_on(c, t):
    return "#ffffff" if lum(c) < 0.32 else "#1f2328"


CMAP = LinearSegmentedColormap.from_list("ramp", RAMP)


def shade(v):
    lo, hi = LIM["A"]["PI"] - 0.03, LIM["B"]["PI"] + 0.01
    return CMAP((v - lo) / (hi - lo))


# --------------------------------------------------------------------------------------
def teaser(t):
    style(t, 12)
    fig = plt.figure(figsize=(11.5, 4.3))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.28)

    # (a) the result as a 2x2 table: rows = follower, columns = leader
    ax = fig.add_subplot(gs[0]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("Who adapts faster decides who pays", x=0.0)
    x0, y0, w, h, g = 0.27, 0.12, 0.36, 0.31, 0.012
    cells = [  # (col, row, span, key, mean-name)
        (0, 1, 1, "K", "arithmetic mean"), (1, 1, 1, "A", "geometric mean"),
        (0, 0, 2, "B", "root-mean-square")]
    for col, row, span, key, mname in cells:
        v = LIM[key]["PI"]; c = shade(v)
        xx, yy, ww = x0 + col * w + g, y0 + row * h + g, span * w - 2 * g
        ax.add_patch(FancyBboxPatch((xx, yy), ww, h - 2 * g, boxstyle="round,pad=0,rounding_size=0.025",
                                    fc=c, ec="none", transform=ax.transAxes))
        tc = text_on(c, t)
        ax.text(xx + ww / 2, yy + h * 0.78, f"$R_{key}$", ha="center", va="center", fontsize=12, color=tc)
        ax.text(xx + ww / 2, yy + h * 0.50, f"{v:.3f}", ha="center", va="center", fontsize=22,
                color=tc, fontweight="bold")
        ax.text(xx + ww / 2, yy + h * 0.22, mname, ha="center", va="center", fontsize=11, color=tc)
    ax.text(x0 + w / 2, y0 + 2 * h + 0.03, "leader\ntracks regime", ha="center", va="bottom", fontsize=11, color=t["muted"])
    ax.text(x0 + 1.5 * w, y0 + 2 * h + 0.03, "leader\naverages", ha="center", va="bottom", fontsize=11, color=t["muted"])
    ax.text(x0 - 0.02, y0 + 1.5 * h, "follower\ntracks", ha="right", va="center", fontsize=11, color=t["muted"])
    ax.text(x0 - 0.02, y0 + 0.5 * h, "follower\naverages", ha="right", va="center", fontsize=11, color=t["muted"])
    ax.text(x0 + g, 0.0, "rent per round = what noise traders pay;  σ ∈ {0.5, 2}",
            ha="left", va="bottom", fontsize=9.5, color=t["muted"])

    # (b) what moves and what does not, relative to the both-track limit K
    ax = fig.add_subplot(gs[1])
    keys = ["A", "K", "B"]; xs = np.arange(3)
    cost = [LIM[k]["PI"] / LIM["K"]["PI"] for k in keys]
    info = [LIM[k]["I"] / LIM["K"]["I"] for k in keys]
    e2 = json.load(open(RES / "e2_summary.json")); P, I = np.array(e2["PI_mean"]), np.array(e2["I_mean"])
    sim_cost = np.array([P[-1, 0], P[0, 0], P[0, -1]]) / LIM["K"]["PI"]
    sim_info = np.array([I[-1, 0], I[0, 0], I[0, -1]]) / LIM["K"]["I"]
    ax.axhline(1.0, color=t["grid"], lw=1, zorder=0)
    ax.plot(xs, info, color=BLUE, marker="s", ms=10, label="price informativeness", zorder=3)
    ax.plot(xs, cost, color=ORANGE, marker="o", ms=10, label="what noise traders pay", zorder=3)
    ax.scatter(xs - 0.14, sim_info, marker="s", s=26, facecolor="none", edgecolor=BLUE, lw=1.4, zorder=4)
    ax.scatter(xs - 0.14, sim_cost, marker="o", s=26, facecolor="none", edgecolor=ORANGE, lw=1.4, zorder=4)
    for x, c in zip(xs, cost):
        if abs(c - 1) > 1e-9:
            ax.annotate(f"{c - 1:+.0%}", (x, c), xytext=(10, 0), textcoords="offset points",
                        va="center", fontsize=12, color=t["ink"], fontweight="bold")
    ax.set_xticks(xs, ["A\nfollower fast,\nleader slow", "K\nboth fast", "B\nfollower slow"])
    ax.set_xlim(-0.45, 2.55); ax.set_ylim(0.72, 1.24)
    ax.set_ylabel("relative to both-fast limit K")
    ax.set_title("Prices learn the same. The bill moves.", x=0.0)
    ax.legend(loc="upper left", handlelength=1.6)
    ax.text(0.99, 0.02, "filled: theorem    open: simulation", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=10, color=t["muted"])
    return fig


# --------------------------------------------------------------------------------------
def timescale_map(t):
    style(t, 12)
    e2 = np.load(RES / "e2.npz"); g = e2["grid"] / float(e2["D"]); PI = e2["PI"].mean(-1)
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    lg = np.log10(g); d = lg[1] - lg[0]
    ext = [lg[0] - d / 2, lg[-1] + d / 2, lg[0] - d / 2, lg[-1] + d / 2]
    lo, hi = LIM["A"]["PI"] - 0.03, LIM["B"]["PI"] + 0.01
    im = ax.imshow(PI, origin="lower", extent=ext, cmap=CMAP, vmin=lo, vmax=hi, aspect="auto")
    for i in range(len(g)):
        for j in range(len(g)):
            c = shade(PI[i, j])
            ax.text(lg[j], lg[i], f"{PI[i, j]:.2f}", ha="center", va="center", fontsize=8.5, color=text_on(c, t))
    for key, (xx, yy) in {"K": (lg[0] - 0.75 * d, lg[0]), "A": (lg[0] - 0.75 * d, lg[-1]),
                          "B": (lg[-1], lg[-1] + 0.78 * d)}.items():
        ax.text(xx, yy, key, ha="center", va="center", fontsize=13, fontweight="bold", color=t["ink"], clip_on=False)
    ticks = [-1, 0, 1]
    ax.set_xticks(ticks, ["0.1", "1", "10"]); ax.set_yticks(ticks, ["0.1", "1", "10"])
    ax.set_xlabel("follower's time constant  /  regime dwell time")
    ax.set_ylabel("leader's time constant  /  regime dwell time")
    ax.set_title("Simulation reproduces all three limits", x=0.0)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.set_ticks([LIM[k]["PI"] for k in "AKB"])
    cb.set_ticklabels([f"$R_{k}$ {LIM[k]['PI']:.3f}" for k in "AKB"])
    cb.outline.set_visible(False); cb.ax.tick_params(colors=t["muted"], labelsize=10)
    cb.set_label("leader's rent per round (4 seeds)", color=t["muted"], fontsize=10)
    ax.tick_params(length=3)
    for s in ax.spines.values():
        s.set_visible(False)
    return fig


# --------------------------------------------------------------------------------------
def robustness(t):
    style(t, 12)
    rows = [  # label, file, (A, K, B) indices into PI_mean or a 2-D picker, marker
        ("gradient leader, LMS follower", "e4_summary.json", "o"),
        ("leader estimates its own impact", "e5_summary.json", "s"),
        ("model-free REINFORCE leader", "e6_summary_fastI0.25.json", "D"),
        ("gradient leader, RLS follower", "e3", "^"),
    ]
    vals = []
    for lab, f, m in rows:
        if f == "e3":
            P = np.array(json.load(open(RES / "e3_summary.json"))["PI_mean"])
            vals.append((lab, [P[1, 0], P[0, 0], P[0, -1]], m))
        else:
            P = json.load(open(RES / f))["PI_mean"]  # FF, SF, FS, SS
            vals.append((lab, [P[1], P[0], P[2]], m))
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    keys = ["A", "K", "B"]
    for x, k in enumerate(keys):
        ax.plot([x - 0.36, x + 0.36], [LIM[k]["PI"]] * 2, color=t["ink"], lw=2.2, zorder=2)
        ax.text(x + 0.40, LIM[k]["PI"], f"$R_{k}$", va="center", fontsize=12, color=t["ink"])
    cols = [BLUE, ORANGE, "#1a9e77", "#9467bd"]
    offs = np.linspace(-0.24, 0.24, len(vals))
    for (lab, v, m), o, c in zip(vals, offs, cols):
        ax.scatter(np.arange(3) + o, v, marker=m, s=70, color=c, edgecolor="white" if t is THEMES["light"] else t["card"],
                   lw=0.8, zorder=3, label=lab)
    ax.set_xticks(range(3), ["A  follower fast, leader slow", "K  both fast", "B  follower slow"])
    ax.set_xlim(-0.55, 2.7); ax.set_ylim(0.47, 0.78)
    ax.set_ylabel("leader's rent per round")
    ax.set_title("Four different learners, the same three answers", x=0.0)
    ax.legend(loc="upper left", ncol=2, fontsize=10, columnspacing=1.2, handletextpad=0.3)
    ax.grid(axis="y", color=t["grid"], lw=0.6); ax.set_axisbelow(True)
    return fig


# --------------------------------------------------------------------------------------
def gap(t):
    style(t, 12)
    r = np.logspace(0, np.log10(20), 300)
    GM, AM, RMS = np.sqrt(r), (1 + r) / 2, np.sqrt((1 + r ** 2) / 2)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(r, 100 * (RMS - GM) / AM, color=BLUE)
    ax.plot(r, 100 * (RMS - AM) / AM, color=ORANGE, ls="--")
    ax.axhline(100 * np.sqrt(2), color=BLUE, lw=0.8, ls=":")
    ax.axhline(100 * (np.sqrt(2) - 1), color=ORANGE, lw=0.8, ls=":")
    ax.text(20, 100 * np.sqrt(2) + 3, "ceiling √2", ha="right", va="bottom", fontsize=10, color=t["muted"])
    ax.text(20, 100 * (np.sqrt(2) - 1) + 3, "ceiling √2 − 1", ha="right", va="bottom", fontsize=10, color=t["muted"])
    ax.text(1.12, 74, "slowest vs fastest follower ($R_B-R_A$)", ha="left", va="bottom", fontsize=11, color=BLUE)
    ax.text(20, 21, "slow follower alone ($R_B-R_K$)", ha="right", va="top", fontsize=11, color=ORANGE)
    ax.axvline(4, color=t["grid"], lw=1); ax.text(4.15, 150, "paper's experiments", fontsize=10, color=t["muted"], va="top")
    ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    ax.set_xlabel("how much noise volume swings,  $\\sigma_{high} / \\sigma_{low}$")
    ax.set_ylabel("extra cost to noise traders (% of $R_K$)")
    ax.set_ylim(0, 160)
    ax.set_title("The bill grows with volatility of volume, up to a hard ceiling", x=0.0)
    return fig


FIGS = {"teaser": teaser, "timescale_map": timescale_map, "robustness": robustness, "gap": gap}


def main():
    OUT.mkdir(exist_ok=True)
    for name, fn in FIGS.items():
        for th, t in THEMES.items():
            fig = fn(t)
            fig.savefig(OUT / f"{name}{'' if th == 'light' else '_dark'}.png", dpi=180, bbox_inches="tight", pad_inches=0.15)
            plt.close(fig)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
