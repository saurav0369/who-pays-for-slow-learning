"""E3: robustness -- LP uses exponentially weighted least squares (memory tau_M = 1/(1-gamma))
instead of LMS; informed is fast or slow. Same regime process as E2."""
import json, numpy as np, kyle as K, sim

sigs = [0.5, 2.0]; Sig = 1.0; D = 2000
grid = D * 10 ** np.linspace(-1.7, 1.5, 9)
tauI_vals = np.array([grid[0], grid[-1]])
seeds = 4
TI, TM = np.meshgrid(tauI_vals, grid, indexing="ij")
tauI = np.repeat(TI.ravel(), seeds); tauM = np.repeat(TM.ravel(), seeds)
eI, _ = sim.etas_from_tau(tauI, tauM, sigs, Sig)
gamma = 1 - 1 / tauM
T = 3_000_000; burn = T // 3
r = sim.simulate(eI, 0.0, sigs, 1 / D, Sig=Sig, T=T, burn=burn, seed=7,
                 lp_rule="rls", rls_gamma=gamma)
shape = (2, grid.size, seeds)
out = {k: r[k].reshape(shape) for k in ["PI", "M", "N", "I"]}
np.savez("../results/e3.npz", grid=grid, D=D, tauI=tauI_vals, T=T, burn=burn, **out)
q = np.array([.5, .5])
lim = {n: f(sigs, q, Sig)["PI"] for n, f in [("A", K.limit_A), ("K", K.limit_K), ("B", K.limit_B)]}
json.dump({"nclip_total": int(r["nclip"].sum()), "T": T, "burn": burn, "tauI_over_D": (tauI_vals / D).tolist(),
           "tauM_over_D": (grid / D).tolist(), "limits_PI": lim,
           "PI_mean": out["PI"].mean(-1).tolist(), "PI_sd": out["PI"].std(-1, ddof=1).tolist(),
           "I_mean": out["I"].mean(-1).tolist(), "M_mean": out["M"].mean(-1).tolist()},
          open("../results/e3_summary.json", "w"), indent=1)
print("done E3")
