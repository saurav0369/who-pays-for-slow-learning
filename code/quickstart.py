"""Who pays for slow learning? -- the main result in a few seconds.

Prints, for two equally likely noise regimes, the leader's rent per round
(= the noise traders' cost) in the three timescale limits, and the average
price informativeness in each.

    python quickstart.py                   # sigma_L = 0.5, sigma_H = 2.0 (as in the paper)
    python quickstart.py --low 1 --high 3  # any pair you like
"""
import argparse
import numpy as np
import kyle as K


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--low", type=float, default=0.5, help="noise volume in the calm regime")
    ap.add_argument("--high", type=float, default=2.0, help="noise volume in the busy regime")
    ap.add_argument("--Sigma", type=float, default=1.0, help="variance of the value surprise")
    a = ap.parse_args()
    if not (0 < a.low and 0 < a.high and 0 < a.Sigma):
        ap.error("all parameters must be positive")

    sigs, q = np.array([a.low, a.high]), np.array([0.5, 0.5])
    rows = [("A", "follower tracks, leader averages", K.limit_A, "geometric mean"),
            ("K", "both track the regime", K.limit_K, "arithmetic mean"),
            ("B", "follower averages", K.limit_B, "root-mean-square")]
    res = {key: fn(sigs, q, a.Sigma) for key, _, fn, _ in rows}
    base = res["K"]["PI"]

    print(f"\nnoise volume sigma in {{{a.low:g}, {a.high:g}}}, Sigma = {a.Sigma:g}\n")
    print(f"  {'limit':<6}{'who adapts faster':<34}{'rent / noise cost':>18}{'vs K':>8}{'informativeness':>17}   rent equals")
    for key, desc, _, mean in rows:
        r = res[key]
        print(f"  {key:<6}{desc:<34}{r['PI']:>18.3f}{r['PI'] / base - 1:>+8.1%}{r['I']:>17.3f}   "
              f"sqrt(Sigma)/2 x {mean}")
    m = res["B"]["M_by_regime"]
    print(f"\n  In limit B the follower breaks even on average but earns {m[1]:+.3f} per round in the busy regime"
          f"\n  and {m[0]:+.3f} in the calm one: a cross-subsidy that price informativeness never shows.\n")


if __name__ == "__main__":
    main()
