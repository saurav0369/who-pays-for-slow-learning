"""Vectorised simulation of a repeated single-period Kyle market with two learning agents.

Each round t (independent value surprise s_t, regime k_t from a 2-state Markov chain):
  informed trader: x = beta*s;  LP: p - p0 = lam*y,  y = x + u,  u ~ N(0, sig_{k}^2)
  informed update (stochastic gradient of realised profit (s - lam*y)*beta*s w.r.t. beta,
                   holding the observed price-impact lam fixed):
        beta += eta_I * (s^2 - lam*y*s - lam*beta*s^2)
  LP update, rule 'sgd' (least-mean-squares / delta rule on pricing error):
        lam  += eta_M * (s - lam*y) * y
  LP update, rule 'rls' (exponentially weighted least squares, memory tau_M = 1/(1-gamma)):
        C = g*C + (1-g)*s*y ;  V = g*V + (1-g)*y^2 ;  lam = C/V
Both parameters are projected onto [1e-4, 1e4] after each update (reported in paper).
Metrics are CONDITIONAL EXPECTATIONS given (beta_t, lam_t, sig_{k_t}) at the start of
round t (kyle.py formulas), averaged over the measurement window.
"""
import numpy as np
import kyle as K

LO, HI = 1e-4, 1e4


def simulate(eta_I, eta_M, sigs, h, Sig=1.0, T=2_000_000, burn=500_000, seed=0,
             lp_rule="sgd", rls_gamma=None, informed_rule="sgd", chunk=20_000,
             beta0=None, lam0=None, kappa=None):
    eta_I = np.asarray(eta_I, float)
    P = eta_I.size
    eta_M = np.broadcast_to(np.asarray(eta_M, float), (P,)).copy()
    sigs = np.asarray(sigs, float)
    rng = np.random.default_rng(seed)
    # start at the pooled (RMS) Kyle point unless told otherwise
    s_rms = np.sqrt(np.mean(sigs ** 2))
    b0, l0 = K.kyle(s_rms, Sig)
    beta = np.full(P, b0 if beta0 is None else beta0, float)
    lam = np.full(P, l0 if lam0 is None else lam0, float)
    if lp_rule == "rls":
        g = np.broadcast_to(np.asarray(rls_gamma, float), (P,)).copy()
        V = np.full(P, b0 ** 2 * Sig + s_rms ** 2)
        C = lam * V
    if informed_rule == "est":   # trader estimates the price impact from its own trades
        lh = lam.copy()
        kap = np.broadcast_to(np.asarray(kappa, float), (P,)).copy()
    k = rng.integers(0, 2, P)  # stationary start (symmetric chain)
    acc = {n: np.zeros(P) for n in ["PI", "M", "N", "I", "M0", "M1", "n0", "n1",
                                    "beta0", "beta1", "lam0", "lam1"]}
    nmeas = 0
    sqS = np.sqrt(Sig)
    lam_start = lam.copy()
    realised_M = np.zeros(P)   # sum over ALL rounds of realised LP profit (p - v) * y
    nclip = np.zeros(P, dtype=np.int64)
    for t0 in range(0, T, chunk):
        Z = rng.standard_normal((chunk, 2, P))
        SW = rng.random((chunk, P)) < h
        for i in range(chunk):
            sig = sigs[k]
            if t0 + i >= burn:
                pi = Sig * (beta - lam * beta ** 2)
                nl = lam * sig ** 2
                L = Sig - 2 * lam * beta * Sig + lam ** 2 * (beta ** 2 * Sig + sig ** 2)
                acc["PI"] += pi
                acc["N"] += nl
                acc["M"] += nl - pi
                acc["I"] += 1 - L / Sig
                m0 = k == 0
                acc["M0"] += np.where(m0, nl - pi, 0.0)
                acc["M1"] += np.where(m0, 0.0, nl - pi)
                acc["n0"] += m0
                acc["n1"] += ~m0
                acc["beta0"] += np.where(m0, beta, 0.0)
                acc["beta1"] += np.where(m0, 0.0, beta)
                acc["lam0"] += np.where(m0, lam, 0.0)
                acc["lam1"] += np.where(m0, 0.0, lam)
                nmeas += 1
            s = sqS * Z[i, 0]
            u = sig * Z[i, 1]
            y = beta * s + u
            if informed_rule == "est":
                dp = lam * y                      # observed price move
                xx = beta * s
                gI = s * s - dp * s - lh * beta * s * s
                lh = lh + kap * (dp - lh * xx) * xx   # LMS regression of price move on own order
            else:
                gI = s * s - lam * y * s - lam * beta * s * s
            if lp_rule == "sgd":
                lam_new = lam + eta_M * (s - lam * y) * y
            else:
                C = g * C + (1 - g) * s * y
                V = g * V + (1 - g) * y * y
                lam_new = C / V
            realised_M += (lam * y - s) * y
            b_new = beta + eta_I * gI
            nclip += (b_new < LO) | (b_new > HI) | (lam_new < LO) | (lam_new > HI)
            beta = np.clip(b_new, LO, HI)
            lam = np.clip(lam_new, LO, HI)
            k = np.where(SW[i], 1 - k, k)
    out = {n: acc[n] / nmeas for n in ["PI", "M", "N", "I"]}
    out["M_by_regime"] = np.stack([acc["M0"] / acc["n0"], acc["M1"] / acc["n1"]])
    out["beta_by_regime"] = np.stack([acc["beta0"] / acc["n0"], acc["beta1"] / acc["n1"]])
    out["lam_by_regime"] = np.stack([acc["lam0"] / acc["n0"], acc["lam1"] / acc["n1"]])
    out["nmeas"] = nmeas
    out["nclip"] = nclip
    out["realised_M_sum"] = realised_M
    out["lam_start"] = lam_start
    out["lam_end"] = lam
    out["eta_M"] = eta_M
    return out


def etas_from_tau(tau_I, tau_M, sigs, Sig=1.0):
    """Nominal learning rates whose linearised time constants at the RMS-Kyle point
    equal tau_I (informed) and tau_M (LP): tau_I = sig/(eta_I Sig^1.5), tau_M = 1/(2 eta_M sig^2)."""
    s = np.sqrt(np.mean(np.asarray(sigs) ** 2))
    return s / (np.asarray(tau_I) * Sig ** 1.5), 1.0 / (2 * np.asarray(tau_M) * s ** 2)
