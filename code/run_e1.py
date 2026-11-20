"""E1: stationary market (one regime). Stochastic co-learning from an off-equilibrium start
for several learning-rate ratios, plus a learning-aware ("teaching") informed trader that
adds the term dPI/dlam * dlam_R/dbeta to its gradient. Tracks distance to Kyle and
exploitability (each side's gain from a best response)."""
import json, numpy as np, kyle as K, sim

Sig, sig = 1.0, 1.0
bs, ls = K.kyle(sig, Sig)
ratios = [0.01, 0.1, 1.0, 10.0, 100.0]  # tau_I / tau_M
tau_gm = 300.0
seeds = 20
T = 60_000; every = 100
rows = []
for aware in (False, True):
    for rho in (ratios if not aware else [1.0]):
        tauI = tau_gm * np.sqrt(rho); tauM = tau_gm / np.sqrt(rho)
        eI, eM = sim.etas_from_tau(tauI, tauM, [sig], Sig)
        rng = np.random.default_rng(99)
        beta = np.full(seeds, 3.0 * bs); lam = np.full(seeds, ls / 3.0)
        traj = []
        for t in range(T):
            if t % every == 0:
                gI = Sig / (4 * lam) - K.informed_profit(beta, lam, Sig)
                gM = K.lp_loss(beta, lam, sig, Sig) - K.lp_loss(beta, K.lam_R(beta, sig, Sig), sig, Sig)
                traj.append([t, float(np.mean(np.abs(beta / bs - 1))), float(np.mean(np.abs(lam / ls - 1))),
                             float(np.mean(gI)), float(np.mean(gM))])
            s = np.sqrt(Sig) * rng.standard_normal(seeds)
            u = sig * rng.standard_normal(seeds)
            y = beta * s + u
            g = s * s - lam * y * s - lam * beta * s * s
            if aware:  # + dPI/dlam * dlamR/dbeta  (model-based teaching term)
                dlr = Sig * (sig ** 2 - beta ** 2 * Sig) / (beta ** 2 * Sig + sig ** 2) ** 2
                g = g + (-Sig * beta ** 2) * dlr
            lam_new = lam + eM * (s - lam * y) * y
            beta = np.clip(beta + eI * g, sim.LO, sim.HI)
            lam = np.clip(lam_new, sim.LO, sim.HI)
        traj = np.array(traj)
        last = traj[-50:]  # final 5,000 rounds
        rows.append({"aware": aware, "tauI_over_tauM": rho,
                     "final_beta_relerr": float(last[:, 1].mean()),
                     "final_lam_relerr": float(last[:, 2].mean()),
                     "final_exploit_I": float(last[:, 3].mean()),
                     "final_exploit_M": float(last[:, 4].mean()),
                     "final_beta_mean": float(beta.mean() / bs)})
        np.save(f"../results/e1_traj_{'aware' if aware else 'plain'}_{rho}.npy", traj)
json.dump({"T": T, "seeds": seeds, "tau_geomean": tau_gm, "kyle_PI": float(K.informed_profit(bs, ls, Sig)),
           "rows": rows}, open("../results/e1_summary.json", "w"), indent=1)
print("done E1")
