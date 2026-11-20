"""E2: regime-switching noise volume; 2-D sweep of the two learners' time constants."""
import json, sys, numpy as np, kyle as K, sim

sigs = [0.5, 2.0]; Sig = 1.0; D = 2000  # mean regime dwell time (rounds)
grid = D * 10 ** np.linspace(-1.7, 1.5, 9)  # tau / D from 0.02 to 31.6
seeds = 4
TI, TM = np.meshgrid(grid, grid, indexing="ij")  # rows: tau_I, cols: tau_M
tauI = np.repeat(TI.ravel(), seeds); tauM = np.repeat(TM.ravel(), seeds)
eI, eM = sim.etas_from_tau(tauI, tauM, sigs, Sig)
T = int(sys.argv[1]) if len(sys.argv) > 1 else 3_000_000
burn = T // 3
r = sim.simulate(eI, eM, sigs, 1 / D, Sig=Sig, T=T, burn=burn, seed=2026)
shape = (grid.size, grid.size, seeds)
out = {k: r[k].reshape(shape) for k in ["PI", "M", "N", "I"]}
out["M_by_regime"] = r["M_by_regime"].reshape((2,) + shape)
np.savez("../results/e2.npz", grid=grid, D=D, sigs=sigs, T=T, burn=burn, **out)
q = np.array([.5, .5])
lim = {n: f(sigs, q, Sig) for n, f in [("A", K.limit_A), ("K", K.limit_K), ("B", K.limit_B)]}
summ = {"nclip_total": int(r["nclip"].sum()), "T": T, "burn": burn, "D": D, "seeds": seeds, "tau_over_D": (grid / D).tolist(),
        "limits_PI": {n: lim[n]["PI"] for n in lim}, "limits_I": {n: lim[n]["I"] for n in lim},
        "limit_B_M_by_regime": lim["B"]["M_by_regime"].tolist(),
        "PI_mean": out["PI"].mean(-1).tolist(), "PI_sd": out["PI"].std(-1, ddof=1).tolist(),
        "I_mean": out["I"].mean(-1).tolist(), "M_mean": out["M"].mean(-1).tolist(),
        "N_mean": out["N"].mean(-1).tolist(),
        "M_low_mean": out["M_by_regime"][0].mean(-1).tolist(),
        "M_high_mean": out["M_by_regime"][1].mean(-1).tolist(),
        "I_min": float(out["I"].mean(-1).min()), "I_max": float(out["I"].mean(-1).max()),
        "M_absmax": float(np.abs(out["M"].mean(-1)).max())}
json.dump(summ, open("../results/e2_summary.json", "w"), indent=1)
print("done E2")
