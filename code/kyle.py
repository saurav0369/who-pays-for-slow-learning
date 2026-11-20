"""Single-period Kyle stage game with linear strategies, and closed-form limits.

Notation (all per auction round):
  s = v - p0 ~ N(0, Sig)        informed trader's private signal (= value surprise)
  u ~ N(0, sig^2)               noise-trader order, sig depends on regime k
  x = beta * s                  informed order
  y = x + u                     total order flow
  p - p0 = lam * y              liquidity provider (LP) price impact

Expected quantities conditional on (beta, lam, sig):
  informed profit   PI(beta, lam)       = Sig*(beta - lam*beta^2)
  LP pricing loss   L(beta, lam, sig)   = E[(s - lam*y)^2]
                                        = Sig - 2*lam*beta*Sig + lam^2*(beta^2*Sig + sig^2)
  LP profit         M(beta, lam, sig)   = lam*(beta^2*Sig + sig^2) - beta*Sig
  noise-trader loss N(lam, sig)         = lam*sig^2
  informativeness   I(beta, lam, sig)   = 1 - L/Sig
Rent conservation: PI + M = N.
"""
import numpy as np


def informed_profit(beta, lam, Sig):
    return Sig * (beta - lam * beta ** 2)


def lp_loss(beta, lam, sig, Sig):
    return Sig - 2 * lam * beta * Sig + lam ** 2 * (beta ** 2 * Sig + sig ** 2)


def lp_profit(beta, lam, sig, Sig):
    return lam * (beta ** 2 * Sig + sig ** 2) - beta * Sig


def noise_loss(lam, sig):
    return lam * sig ** 2


def informativeness(beta, lam, sig, Sig):
    return 1.0 - lp_loss(beta, lam, sig, Sig) / Sig


def lam_R(beta, sig, Sig):
    """LP's loss-minimising (regression / zero-profit) response."""
    return beta * Sig / (beta ** 2 * Sig + sig ** 2)


def beta_BR(lam):
    """Informed trader's best response to a fixed price impact."""
    return 1.0 / (2.0 * lam)


def kyle(sig, Sig):
    """Kyle (1985) single-period linear equilibrium."""
    return sig / np.sqrt(Sig), np.sqrt(Sig) / (2 * sig)


# ---------- regime-switching limits (sigs: array of regime noise stds, q: probs) ----------

def limit_K(sigs, q, Sig):
    """Both sides track the regime: regime-wise Kyle."""
    sigs, q = np.asarray(sigs, float), np.asarray(q, float)
    b, l = kyle(sigs, Sig)
    return dict(beta=b, lam=l,
                PI=float(q @ informed_profit(b, l, Sig)),
                M=float(q @ lp_profit(b, l, sigs, Sig)),
                N=float(q @ noise_loss(l, sigs)),
                I=float(q @ informativeness(b, l, sigs, Sig)))


def _bisect(f, lo, hi, it=200):
    flo = f(lo)
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if np.sign(fm) == np.sign(flo):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def limit_A(sigs, q, Sig):
    """LP tracks the regime (lam = lam_R(beta, sig_k)); informed uses one slow beta
    solving the regime-averaged first-order condition E_k[1 - 2 lam_k beta] = 0."""
    sigs, q = np.asarray(sigs, float), np.asarray(q, float)
    g = lambda b: 1.0 - 2.0 * float(q @ (b * lam_R(b, sigs, Sig)))
    b = _bisect(g, 1e-9, 1e9)
    l = lam_R(b, sigs, Sig)
    return dict(beta=np.full_like(sigs, b), lam=l,
                PI=float(q @ informed_profit(b, l, Sig)),
                M=float(q @ lp_profit(b, l, sigs, Sig)),
                N=float(q @ noise_loss(l, sigs)),
                I=float(q @ informativeness(b, l, sigs, Sig)))


def limit_B(sigs, q, Sig):
    """LP uses one slow lam (regime-averaged regression); informed best-responds
    (beta = 1/(2 lam), regime independent). Also the limit when both are slow."""
    sigs, q = np.asarray(sigs, float), np.asarray(q, float)
    l = np.sqrt(Sig) / (2 * np.sqrt(float(q @ sigs ** 2)))
    b = beta_BR(l)
    lv = np.full_like(sigs, l)
    bv = np.full_like(sigs, b)
    return dict(beta=bv, lam=lv,
                PI=float(q @ informed_profit(bv, lv, Sig)),
                M=float(q @ lp_profit(bv, lv, sigs, Sig)),
                M_by_regime=lp_profit(bv, lv, sigs, Sig),
                N=float(q @ noise_loss(lv, sigs)),
                I=float(q @ informativeness(bv, lv, sigs, Sig)))
