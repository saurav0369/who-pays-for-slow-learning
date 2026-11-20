"""Paper figures from saved results (no simulation here)."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif", "font.size": 8, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6})
R = "../results/"; F = "../paper/figs/"
e2 = np.load(R + "e2.npz"); s2 = json.load(open(R + "e2_summary.json"))
e3 = np.load(R + "e3.npz")
lim = s2["limits_PI"]
g = e2["grid"] / float(e2["D"])

# ---------- Fig 1: heat map of informed rent over (tau_I, tau_M) ----------
PI = e2["PI"].mean(-1)
fig, ax = plt.subplots(figsize=(3.3, 2.6))
lg = np.log10(g); d = lg[1] - lg[0]
ext = [lg[0] - d / 2, lg[-1] + d / 2, lg[0] - d / 2, lg[-1] + d / 2]
im = ax.imshow(PI, origin="lower", extent=ext, cmap=SEQ, vmin=lim["A"], vmax=lim["B"], aspect="auto")
for i in range(len(g)):
    for j in range(len(g)):
        v = PI[i, j]
        ax.text(lg[j], lg[i], f"{v:.2f}", ha="center", va="center", fontsize=5.2,
                color="white" if v > 0.5 * (lim["A"] + lim["B"]) + 0.03 else INK)
ax.set_xlabel(r"LP time constant $\log_{10}(\tau_M/D)$")
ax.set_ylabel(r"informed time constant $\log_{10}(\tau_I/D)$")
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
cb.set_ticks([lim["A"], lim["K"], lim["B"]])
cb.set_ticklabels([f"$R_A$={lim['A']:.3f}", f"$R_K$={lim['K']:.3f}", f"$R_B$={lim['B']:.3f}"])
cb.ax.tick_params(labelsize=6)
ax.set_title("Informed rent per round (LMS LP, SGD informed)", fontsize=8, color=INK)
fig.tight_layout(); fig.savefig(F + "fig_heatmap.pdf"); plt.close(fig)

# ---------- Fig 2: slices + LP regime profits ----------
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3))
ax = axs[0]
for key, c in [("A", INK2), ("K", INK2), ("B", INK2)]:
    ax.axhline(lim[key], color=GRID, lw=1.0, zorder=0)
    ax.text(g[-1] * 2.0, lim[key], f"$R_{key}$", va="center", fontsize=7, color=INK2)
rows = {"fast informed": (0, BLUE), "slow informed": (len(g) - 1, ORANGE)}
for lab, (ri, c) in rows.items():
    m = e2["PI"][ri].mean(-1); sd = e2["PI"][ri].std(-1, ddof=1)
    ax.errorbar(g, m, yerr=sd, color=c, marker="o", ms=3, capsize=1.5, label=f"{lab}, LMS LP")
    m3 = e3["PI"][0 if ri == 0 else 1].mean(-1)
    ax.plot(g, m3, color=c, ls="--", marker="s", ms=3, mfc="white", label=f"{lab}, RLS LP")
ax.set_xscale("log"); ax.set_xlabel(r"LP time constant $\tau_M/D$"); ax.set_ylabel("informed rent per round")
ax.set_xlim(g[0] / 1.3, g[-1] * 3.2)
ax.legend(fontsize=6, frameon=False, loc="lower right", bbox_to_anchor=(0.93, 0.0))
ax.grid(axis="y", color=GRID, lw=0.5)
ax = axs[1]
ML = e2["M_by_regime"][0][0].mean(-1); MH = e2["M_by_regime"][1][0].mean(-1)
Mavg = e2["M"][0].mean(-1)
mb = s2["limit_B_M_by_regime"]
ax.axhline(mb[0], color=GRID, lw=1.0); ax.axhline(mb[1], color=GRID, lw=1.0); ax.axhline(0, color=GRID, lw=1.0)
ax.plot(g, MH, color=BLUE, marker="o", ms=3, label=r"high-noise regime ($\sigma$=2.0)")
ax.plot(g, ML, color=ORANGE, marker="o", ms=3, label=r"low-noise regime ($\sigma$=0.5)")
ax.plot(g, Mavg, color=INK, marker="^", ms=3, label="time average")
ax.text(g[-1], mb[1] + 0.05, "limit B", fontsize=6, color=INK2, ha="right")
ax.text(g[-1], mb[0] + 0.04, "limit B", fontsize=6, color=INK2, ha="right")
ax.set_xscale("log"); ax.set_xlabel(r"LP time constant $\tau_M/D$"); ax.set_ylabel("LP expected profit per round")
ax.legend(fontsize=6, frameon=False, loc="upper left")
ax.grid(axis="y", color=GRID, lw=0.5)
fig.tight_layout(); fig.savefig(F + "fig_slices.pdf"); plt.close(fig)

# ---------- Fig 3: stationary convergence ----------
s1 = json.load(open(R + "e1_summary.json"))
fig, ax = plt.subplots(figsize=(3.3, 2.1))
cols = ["#2a78d6", "#1baf7a", "#0b0b0b", "#eda100", "#eb6834"]
for rho, c in zip([0.01, 0.1, 1.0, 10.0, 100.0], cols):
    t = np.load(R + f"e1_traj_plain_{rho}.npy")
    ax.plot(t[:, 0], t[:, 3] + t[:, 4], color=c, lw=1.2, label=rf"$\tau_I/\tau_M$={rho:g}")
t = np.load(R + "e1_traj_aware_1.0.npy")
ax.plot(t[:, 0], t[:, 3] + t[:, 4], color=INK2, lw=1.2, ls=":", label="learning-aware, ratio 1")
ax.set_yscale("log"); ax.set_xlabel("round (thousands)")
ax.set_xticks([0, 20000, 40000, 60000]); ax.set_xticklabels(["0", "20", "40", "60"]); ax.set_ylabel("total exploitability")
ax.legend(fontsize=5.5, frameon=False, ncol=2)
fig.tight_layout(); fig.savefig(F + "fig_stationary.pdf"); plt.close(fig)
print("figures done")

# ---------- Fig 4: rent gap vs regime dispersion (closed form, Corollary 1) ----------
r = np.logspace(0, np.log10(20), 200)
GM, AM, RMS = np.sqrt(r), (1 + r) / 2, np.sqrt((1 + r ** 2) / 2)
fig, ax = plt.subplots(figsize=(3.3, 1.9))
ax.plot(r, (RMS - GM) / AM, color=BLUE, label=r"$(R_B-R_A)/R_K$")
ax.plot(r, (RMS - AM) / AM, color=ORANGE, label=r"$(R_B-R_K)/R_K$ (slow LP)")
ax.axvline(4, color=GRID, lw=1); ax.text(4.2, 0.02, "E2 ($r$=4)", fontsize=6, color=INK2)
ax.set_xscale("log"); ax.set_xlabel(r"noise-volume ratio $r=\sigma_H/\sigma_L$"); ax.set_ylabel("rent gap / $R_K$")
ax.legend(fontsize=6, frameon=False); ax.grid(axis="y", color=GRID, lw=0.5)
fig.tight_layout(); fig.savefig(F + "fig_gap.pdf"); plt.close(fig)
print("gap fig done")
