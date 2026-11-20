"""Numerical checks of the hand-written propositions, each with a failure control.

These are `numerical` checks (float64, random parameters); the proofs are in the paper.
Each check function takes the objects under test as arguments so that a planted
mutation can be passed through the SAME comparison code. Exit code 1 on any failure.
"""
import sys
import numpy as np
import kyle as K

rng = np.random.default_rng(12345)
FAIL = []


def report(name, ok, control=False):
    if control:
        # a control must FAIL the check
        tag = "CONTROL-REJECTED" if not ok else "CONTROL-NOT-REJECTED"
        print(f"{tag} {name}")
        if ok:
            FAIL.append("control:" + name)
    else:
        print(("PASS " if ok else "FAIL ") + name)
        if not ok:
            FAIL.append(name)


def rand_params(n=200):
    Sig = rng.uniform(0.1, 5.0, n)
    sig = rng.uniform(0.1, 5.0, n)
    return Sig, sig


# ---- C1 envelope identity: d lam_R / d beta = 0 at beta* ----
def check_envelope(lamR):
    Sig, sig = rand_params()
    b = sig / np.sqrt(Sig)
    h = 1e-6 * b
    d = (lamR(b + h, sig, Sig) - lamR(b - h, sig, Sig)) / (2 * h)
    scale = np.sqrt(Sig) / sig / b  # natural scale of the derivative
    return np.max(np.abs(d) / scale) < 1e-6


report("C1 envelope dlamR/dbeta=0 at Kyle beta", check_envelope(K.lam_R))
report("C1 control (sigma^2 -> 2 sigma^2 in lamR)",
       check_envelope(lambda b, s, S: b * S / (b ** 2 * S + 2 * s ** 2)), control=True)


# ---- C2 Stackelberg (informed leads, LP regression follower) argmax = Kyle beta ----
def check_stackelberg(lamR):
    Sig, sig = rand_params(50)
    ok = True
    for S, s in zip(Sig, sig):
        grid = np.exp(np.linspace(np.log(1e-3), np.log(1e3), 400001)) * s / np.sqrt(S)
        val = K.informed_profit(grid, lamR(grid, s, S), S)
        b_star = grid[np.argmax(val)]
        ok &= abs(b_star / (s / np.sqrt(S)) - 1) < 1e-3
    return bool(ok)


report("C2 Stackelberg argmax = Kyle beta", check_stackelberg(K.lam_R))
report("C2 control (mutated lamR)",
       check_stackelberg(lambda b, s, S: b * S / (b ** 2 * S + 2 * s ** 2)), control=True)


# ---- C3 gradient-play Jacobian is upper triangular, eigenvalues closed form ----
def field(beta, lam, sig, Sig, eI, eM, mm_field=None):
    fI = eI * Sig * (1 - 2 * lam * beta)  # = eI * dPI/dbeta
    if mm_field is None:
        fM = eM * (beta * Sig - lam * (beta ** 2 * Sig + sig ** 2))  # = -eM/2 dL/dlam
    else:
        fM = mm_field(beta, lam, sig, Sig, eM)
    return np.array([fI, fM])


def check_jacobian(mm_field=None):
    ok = True
    for _ in range(200):
        Sig, sig = rng.uniform(0.1, 5, 2)
        eI, eM = 10 ** rng.uniform(-3, 3, 2)
        b, l = K.kyle(sig, Sig)
        h = 1e-6
        J = np.zeros((2, 2))
        for j, (db, dl) in enumerate([(h * b, 0), (0, h * l)]):
            fp = field(b + db, l + dl, sig, Sig, eI, eM, mm_field)
            fm = field(b - db, l - dl, sig, Sig, eI, eM, mm_field)
            J[:, j] = (fp - fm) / (2 * (db + dl))
        exp = np.array([[-eI * Sig ** 1.5 / sig, -2 * eI * sig * np.sqrt(Sig)],
                        [0.0, -2 * eM * sig ** 2]])
        sc = np.abs(exp).max()
        ok &= np.max(np.abs(J - exp)) / sc < 1e-5
        ok &= abs(J[1, 0]) / sc < 1e-6
    return bool(ok)


report("C3 Jacobian triangular with closed-form diagonal", check_jacobian())
report("C3 control (LP field with risk-aversion-like extra term)",
       check_jacobian(lambda b, l, s, S, eM: eM * (b * S - l * (b ** 2 * S + s ** 2) - 0.3 * b * l)),
       control=True)


# ---- C4 rent conservation PI + M = N ----
def check_conservation(lp_profit):
    Sig, sig = rand_params()
    b = rng.uniform(0.01, 5, Sig.size)
    l = rng.uniform(0.01, 5, Sig.size)
    lhs = K.informed_profit(b, l, Sig) + lp_profit(b, l, sig, Sig)
    return np.max(np.abs(lhs - K.noise_loss(l, sig)) / (1 + np.abs(lhs))) < 1e-12


report("C4 rent conservation", check_conservation(K.lp_profit))
report("C4 control (LP profit sign flipped)",
       check_conservation(lambda b, l, s, S: -K.lp_profit(b, l, s, S)), control=True)


# ---- C5 theorem: ordering, invariant informativeness, zero average LP profit ----
def check_theorem(lA, lK, lB, nondegenerate=True):
    ok = True
    for _ in range(300):
        nK = rng.integers(2, 6)
        sigs = rng.uniform(0.1, 5, nK)
        if not nondegenerate:
            sigs[:] = sigs[0]
        q = rng.dirichlet(np.ones(nK))
        Sig = rng.uniform(0.1, 5)
        A, Kk, B = lA(sigs, q, Sig), lK(sigs, q, Sig), lB(sigs, q, Sig)
        tol = 1e-9
        for X in (A, Kk, B):
            ok &= abs(X["I"] - 0.5) < tol
            ok &= abs(X["M"]) < tol * (1 + X["N"])
            ok &= abs(X["PI"] + X["M"] - X["N"]) < tol * (1 + X["N"])
        if nondegenerate:
            ok &= A["PI"] < Kk["PI"] - tol and Kk["PI"] < B["PI"] - tol
        else:
            ok &= abs(A["PI"] - Kk["PI"]) < tol and abs(Kk["PI"] - B["PI"]) < tol
    return bool(ok)


report("C5 ordering A<K<B, I=1/2, avg LP profit 0 (nondegenerate)",
       check_theorem(K.limit_A, K.limit_K, K.limit_B))
report("C5 equalities when regimes degenerate",
       check_theorem(K.limit_A, K.limit_K, K.limit_B, nondegenerate=False))


def limit_B_mut(sigs, q, Sig):  # uses E[sig] instead of sqrt(E[sig^2]) for the slow LP
    sigs, q = np.asarray(sigs, float), np.asarray(q, float)
    l = np.full_like(sigs, np.sqrt(Sig) / (2 * float(q @ sigs)))
    b = 1 / (2 * l)
    return dict(PI=float(q @ K.informed_profit(b, l, Sig)), M=float(q @ K.lp_profit(b, l, sigs, Sig)),
                N=float(q @ K.noise_loss(l, sigs)), I=float(q @ K.informativeness(b, l, sigs, Sig)))


report("C5 control (slow LP uses E[sig] not RMS)",
       check_theorem(K.limit_A, K.limit_K, limit_B_mut), control=True)


# ---- C6 for ANY constant beta, regime-tracking LP gives informed rent <= R_K ----
def check_anybeta(lamR):
    ok = True
    for _ in range(200):
        nK = rng.integers(2, 6)
        sigs = rng.uniform(0.1, 5, nK)
        q = rng.dirichlet(np.ones(nK))
        Sig = rng.uniform(0.1, 5)
        RK = K.limit_K(sigs, q, Sig)["PI"]
        for b in np.exp(np.linspace(-6, 6, 200)):
            R = float(q @ K.informed_profit(b, lamR(b, sigs, Sig), Sig))
            ok &= R <= RK + 1e-12
    return bool(ok)


report("C6 any constant beta under tracking LP <= R_K", check_anybeta(K.lam_R))
report("C6 control (LP under-reacts: half regression lambda)",
       check_anybeta(lambda b, s, S: 0.5 * K.lam_R(b, s, S)), control=True)

# ---- C8 two equiprobable regimes: R_A, R_K, R_B = (GM, AM, RMS)(sig_L, sig_H) * sqrt(Sig)/2 ----
def check_means(lA):
    ok = True
    for _ in range(300):
        a, b = rng.uniform(0.05, 5, 2); Sig = rng.uniform(0.1, 5); q = np.array([.5, .5])
        c = np.sqrt(Sig) / 2
        ok &= abs(lA([a, b], q, Sig)["PI"] - c * np.sqrt(a * b)) < 1e-9
        ok &= abs(K.limit_K([a, b], q, Sig)["PI"] - c * (a + b) / 2) < 1e-9
        ok &= abs(K.limit_B([a, b], q, Sig)["PI"] - c * np.sqrt((a * a + b * b) / 2)) < 1e-9
    return bool(ok)


report("C8 GM/AM/RMS closed forms (two equiprobable regimes)", check_means(K.limit_A))
report("C8 control (trader averages with K-limit instead of A)", check_means(K.limit_K), control=True)


# ---- C9 (numerical) global convergence of the 2-D mean gradient dynamics to Kyle ----
def check_global(mm_sign=1.0):
    """Stiff solver (LSODA) in log coordinates. t_end covers the local decay (80/slowest rate) plus the
    linear unwinding phase of an over-aggressive start (beta decreases at rate ~eta_I*Sig while lam*beta ~ 1)."""
    from scipy.integrate import solve_ivp
    ok = True
    for Sig, sig in [(1.0, 1.0), (1.0, 0.5), (1.0, 2.0), (2.0, 0.7)]:
        bs, ls = K.kyle(sig, Sig)
        for ratio in [1e-2, 1e-1, 1.0, 10.0, 100.0]:
            eI, eM = 1.0, ratio
            slow = min(eI * Sig ** 1.5 / sig, 2 * eM * sig ** 2)
            def F(t, z):
                b, l = np.exp(np.clip(z, -30, 30))   # bounded state keeps a diverging control finite
                fb = eI * Sig * (1 - 2 * l * b)
                fl = mm_sign * eM * (b * Sig - l * (b * b * Sig + sig * sig))
                return [fb / b, fl / l]
            for b0 in np.logspace(-2, 2, 9) * bs:
                for l0 in np.logspace(-2, 2, 9) * ls:
                    sol = solve_ivp(F, (0, 80 / slow + 3 * b0 / (eI * Sig)), [np.log(b0), np.log(l0)],
                                    method="LSODA", rtol=1e-9, atol=1e-11)
                    b, l = np.exp(sol.y[:, -1])
                    ok &= bool(sol.success) and abs(b / bs - 1) < 1e-6 and abs(l / ls - 1) < 1e-6
                    if not ok:
                        return False
    return bool(ok)


report("C9 (numerical) mean gradient play reaches Kyle from a 9x9 log grid (LSODA), 5 rate ratios", check_global())
report("C9 control (LP learns with the wrong sign)", check_global(-1.0), control=True)


# ---- C7 pathwise identity for an LMS liquidity provider ----
# sum_t realised LP profit = (lam_0 - lam_T) / eta_M  whenever no clipping occurred.
import sim


def check_lms_identity(lp_rule):
    sigs = [0.5, 2.0]
    eI, eM = sim.etas_from_tau(np.array([40., 4000., 40., 4000.]), np.array([40., 40., 4000., 4000.]), sigs)
    r = sim.simulate(eI, eM, sigs, 1 / 500, T=20_000, burn=0, seed=3, chunk=5_000,
                     lp_rule=lp_rule, rls_gamma=1 - 1 / np.array([40., 40., 4000., 4000.]))
    assert r["nclip"].sum() == 0
    pred = (r["lam_start"] - r["lam_end"]) / r["eta_M"]
    return bool(np.max(np.abs(r["realised_M_sum"] - pred) / (1 + np.abs(pred))) < 1e-8)


report("C7 LMS LP: cumulative realised profit = (lam0 - lamT)/eta_M", check_lms_identity("sgd"))
report("C7 control (RLS LP does not satisfy the LMS identity)", check_lms_identity("rls"), control=True)

print("ALL-CHECKS-OK" if not FAIL else "CHECKS-FAILED: " + ", ".join(FAIL))
sys.exit(0 if not FAIL else 1)
