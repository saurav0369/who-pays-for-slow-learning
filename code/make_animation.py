"""Animated GIF for the README: one market, two followers.

Same value shocks, same noise orders, same fast leader. The only difference is how fast the
follower (the liquidity provider) learns its price impact. Noise-trading volume switches between
a calm and a busy regime every 2,000 rounds.

    python make_animation.py        # writes assets/regime_switch.gif and assets/regime_switch_dark.gif
"""
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import kyle as K
import sim

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "assets"
BLUE, ORANGE = "#2a78d6", "#eb6834"
THEMES = {
    "light": dict(bg="#ffffff", ink="#1f2328", muted="#59636e", grid="#d1d9e0", band="#eef3f9"),
    "dark": dict(bg="#0d1117", ink="#e6edf3", muted="#9198a1", grid="#30363d", band="#161f2b"),
}
SIGS, SIG, SEG, NSEG = np.array([0.5, 2.0]), 1.0, 2000, 6


def run(seed=11):
    T = SEG * NSEG
    regime = np.repeat(np.arange(NSEG) % 2, SEG)            # calm, busy, calm, ...
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((T, 2))
    eI, _ = sim.etas_from_tau(40.0, 40.0, SIGS, SIG)
    eM = np.array(sim.etas_from_tau(40.0, [40.0, 60000.0], SIGS, SIG)[1])  # fast, slow follower
    b0, l0 = K.kyle(np.sqrt(np.mean(SIGS ** 2)), SIG)
    beta, lam = np.full(2, b0), np.full(2, l0)
    LAM, N = np.zeros((T, 2)), np.zeros((T, 2))
    for t in range(T):
        sg = SIGS[regime[t]]
        LAM[t] = lam
        N[t] = lam * sg ** 2                                   # expected noise-trader loss this round
        s, u = np.sqrt(SIG) * z[t, 0], sg * z[t, 1]
        y = beta * s + u
        g = s * s - lam * y * s - lam * beta * s * s
        lam = np.clip(lam + eM * (s - lam * y) * y, 1e-4, 1e4)
        beta = np.clip(beta + eI * g, 1e-4, 1e4)
    return regime, LAM, N


def frames(theme, regime, LAM, N, nframes=72, hold=28, step=10):
    t = THEMES[theme]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": t["ink"],
                         "axes.labelcolor": t["muted"], "axes.edgecolor": t["grid"], "xtick.color": t["muted"],
                         "ytick.color": t["muted"], "axes.spines.top": False, "axes.spines.right": False})
    T = len(regime); x = np.arange(0, T, step)
    sig = SIGS[regime]
    kyle_lam = np.sqrt(SIG) / (2 * sig)
    lam_s = LAM[::step]
    fig = plt.figure(figsize=(8.4, 5.0), dpi=100, facecolor=t["bg"])
    gs = fig.add_gridspec(3, 1, height_ratios=[0.55, 1.5, 1.25], hspace=0.28, left=0.19, right=0.975, top=0.84, bottom=0.1)
    ax0, ax1, ax2 = (fig.add_subplot(gs[i]) for i in range(3))
    for ax in (ax0, ax1, ax2):
        ax.set_facecolor(t["bg"]); ax.set_xlim(0, T)
        for k in range(NSEG):
            if k % 2:
                ax.axvspan(k * SEG, (k + 1) * SEG, color=t["band"], lw=0, zorder=0)
    fig.text(0.19, 0.945, "A slow liquidity provider makes noise traders pay more", fontsize=14, color=t["ink"])
    fig.text(0.19, 0.895, "Same market, same shocks, same leader. Only the follower's learning speed differs.",
             fontsize=10.5, color=t["muted"])
    # panel 0: noise volume
    ax0.step(np.arange(T), sig, where="post", color=t["muted"], lw=1.6)
    ax0.set_ylim(0, 2.4); ax0.set_yticks([0.5, 2.0], ["calm", "busy"]); ax0.set_xticks([])
    ax0.set_ylabel("noise\nvolume", rotation=0, ha="right", va="center", labelpad=6)
    # panel 1: price impact
    ax1.plot(np.arange(T), kyle_lam, color=t["muted"], lw=1, ls=(0, (3, 3)), label="best response for the regime")
    lf, = ax1.plot([], [], color=BLUE, lw=1.6, label="fast follower")
    ls_, = ax1.plot([], [], color=ORANGE, lw=2.4, label="slow follower")
    ax1.set_xticks([]); ax1.set_yticks([0, 0.5, 1.0])
    ax1.set_ylabel("price\nimpact λ", rotation=0, ha="right", va="center", labelpad=6)
    h, l = ax1.get_legend_handles_labels()
    ax1.legend(h[1:] + h[:1], l[1:] + l[:1], loc="lower left", bbox_to_anchor=(0, -0.04), frameon=False,
               fontsize=9, ncol=3, columnspacing=1.0, handlelength=1.6, handletextpad=0.4)
    ax1.set_ylim(-0.22, 1.25)
    # panel 2: running extra cost to noise traders
    cum = np.cumsum(N, axis=0)
    rel = 100 * (cum[:, 1] / cum[:, 0] - 1)
    ax2.axhline(0, color=t["grid"], lw=1)
    lr, = ax2.plot([], [], color=ORANGE, lw=2.4)
    ax2.set_ylim(-72, 34); ax2.set_yticks([-60, -30, 0, 30], ["−60%", "−30%", "0", "+30%"])
    ax2.set_xticks(np.arange(0, T + 1, 4000), [f"{v // 1000}k" for v in range(0, T + 1, 4000)])
    ax2.set_xlabel("trading round", labelpad=2)
    ax2.set_ylabel("extra cost\nto noise\ntraders", rotation=0, ha="right", va="center", labelpad=6)
    val = ax2.text(0, 0, "", fontsize=12, fontweight="bold", color=t["ink"], va="bottom")
    imgs = []
    ends = np.linspace(step * 3, T, nframes).astype(int)
    for e in list(ends) + [T] * hold:
        k = max(1, e // step)
        lf.set_data(x[:k], lam_s[:k, 0]); ls_.set_data(x[:k], lam_s[:k, 1])
        lr.set_data(np.arange(e), rel[:e])
        v = rel[e - 1]
        val.set_position((min(e, T - 1300), np.clip(v, -66, 22) + 3)); val.set_text("0%" if round(v) == 0 else f"{round(v):+d}%")
        fig.canvas.draw()
        imgs.append(Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB"))
    plt.close(fig)
    return imgs, rel[-1]


def save_gif(imgs, path, ms=70):
    pal = imgs[-1].quantize(colors=96, method=Image.Quantize.MEDIANCUT)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in imgs]
    q[0].save(path, save_all=True, append_images=q[1:], duration=ms, loop=0, disposal=1)


def main():
    OUT.mkdir(exist_ok=True)
    regime, LAM, N = run()
    for th in THEMES:
        imgs, final = frames(th, regime, LAM, N)
        p = OUT / f"regime_switch{'' if th == 'light' else '_dark'}.gif"
        save_gif(imgs, p)
        print(f"wrote {p.name} ({p.stat().st_size / 1e6:.1f} MB), extra paid by noise traders at the end: {final:+.1f}%")


if __name__ == "__main__":
    main()
