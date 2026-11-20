"""Write every number quoted in the paper as a LaTeX macro, read from the saved runs.
Rounding: 3 decimals unless noted (round-half-even via Python format)."""
import json, numpy as np

R = "../results/"
s1 = json.load(open(R + "e1_summary.json"))
s2 = json.load(open(R + "e2_summary.json")); e2 = np.load(R + "e2.npz")
s3 = json.load(open(R + "e3_summary.json")); e3 = np.load(R + "e3.npz")
m = {}
f3 = lambda x: f"{x:.3f}"
m["RA"], m["RK"], m["RB"] = (f3(s2["limits_PI"][k]) for k in "AKB")
m["MBlow"], m["MBhigh"] = (f3(v) for v in s2["limit_B_M_by_regime"])
PI = np.array(s2["PI_mean"])
m["PIfastfast"] = f3(PI[0, 0]); m["PIslowIfastM"] = f3(PI[-1, 0])
m["PIslowMmin"] = f3(PI[:, -1].min()); m["PIslowMmax"] = f3(PI[:, -1].max())
m["PIsdmax"] = f3(max(map(max, s2["PI_sd"])))
m["Imin"], m["Imax"] = f3(s2["I_min"]), f3(s2["I_max"])
m["Mabsmax"] = f"{s2['M_absmax']:.4f}"
ML = np.array(s2["M_low_mean"]); MH = np.array(s2["M_high_mean"])
m["MlowslowM"] = f3(ML[0, -1]); m["MhighslowM"] = f3(MH[0, -1])
m["MlowfastM"] = f3(ML[0, 0]); m["MhighfastM"] = f3(MH[0, 0])
m["TwoT"] = f"{s2['T']:,}".replace(",", "{,}"); m["Burn"] = f"{s2['burn']:,}".replace(",", "{,}")
m["Dwell"] = str(s2["D"]); m["Seeds"] = str(s2["seeds"])
m["tauminD"] = f"{s2['tau_over_D'][0]:.2f}"; m["taumaxD"] = f"{s2['tau_over_D'][-1]:.1f}"
nupd2 = e2["PI"].size * s2["T"]; nupd3 = e3["PI"].size * s3["T"]
m["ClipTwo"] = str(s2["nclip_total"]); m["UpdTwo"] = f"{nupd2:.2e}".replace("e+0", r"\times10^{") + "}"
m["ClipThree"] = str(s3["nclip_total"]); m["UpdThree"] = f"{nupd3:.2e}".replace("e+0", r"\times10^{") + "}"
P3 = np.array(s3["PI_mean"]); M3 = np.array(s3["M_mean"]); I3 = np.array(s3["I_mean"])
m["RLSslowIfastM"] = f3(P3[1, 0]); m["RLSfastIfastM"] = f3(P3[0, 0])
m["RLSslowMfastI"] = f3(P3[0, -1]); m["RLSslowMslowI"] = f3(P3[1, -1])
m["RLSMmin"] = f3(M3.min()); m["RLSImax"] = f3(I3.max())
rows = [r for r in s1["rows"] if not r["aware"]]
m["EoneExpMax"] = f3(max(r["final_exploit_I"] + r["final_exploit_M"] for r in rows))
m["EoneExpMin"] = f"{min(r['final_exploit_I'] + r['final_exploit_M'] for r in rows):.4f}"
m["EoneBetaDevMax"] = f3(max(abs(r["final_beta_mean"] - 1) for r in rows))
aw = [r for r in s1["rows"] if r["aware"]][0]
m["EoneAwareBeta"] = f3(aw["final_beta_mean"]); m["EoneAwareExp"] = f"{aw['final_exploit_I'] + aw['final_exploit_M']:.4f}"
m["EoneT"] = f"{s1['T']:,}".replace(",", "{,}"); m["EoneSeeds"] = str(s1["seeds"])
s4 = json.load(open(R + "e4_summary.json"))
for lab, mu, se in zip(["FF", "SF", "FS", "SS"], s4["PI_mean"], s4["PI_se"]):
    m["Efour" + lab] = f3(mu); m["Efour" + lab + "se"] = f3(se)
m["EfourSeeds"] = str(s4["seeds"]); m["EfourT"] = f"{s4['T']:,}".replace(",", "{,}"); m["EfourClip"] = str(s4["nclip"])
s5 = json.load(open(R + "e5_summary.json"))
for lab, mu, se in zip(["FF", "SF", "FS", "SS"], s5["PI_mean"], s5["PI_se"]):
    m["Efive" + lab] = f3(mu); m["Efive" + lab + "se"] = f3(se)
m["EfiveSeeds"] = str(s5["seeds"]); m["EfiveClip"] = str(s5["nclip"])
m["EfiveImin"] = f3(min(s5["I_mean"])); m["EfiveImax"] = f3(max(s5["I_mean"]))
s6 = json.load(open(R + "e6_summary_fastI0.25.json"))
for lab, mu, se in zip(["FF", "SF", "FS", "SS"], s6["PI_mean"], s6["PI_se"]):
    m["Esix" + lab] = f3(mu); m["Esix" + lab + "se"] = f3(se)
m["EsixImin"] = f3(min(s6["I_mean"])); m["EsixImax"] = f3(max(s6["I_mean"])); m["EsixClip"] = str(s6["nclip"])
s6d = json.load(open(R + "e6_summary.json")); m["EsixDivClip"] = f"{s6d['nclip']:,}".replace(",", "{,}")
s7 = json.load(open(R + "e7_summary.json"))["relerr_mean_max"]
for lim in ["A", "B"]:
    for cp, nm in [("10000", "a"), ("4000000", "d")]:
        m["Eseven" + lim + nm] = f3(s7[lim][cp][0])
r = 4.0; GM, AM, RMS = np.sqrt(r), (1 + r) / 2, np.sqrt((1 + r * r) / 2)
m["GapFour"] = f"{100 * (RMS - GM) / AM:.0f}"; m["GapSlowFour"] = f"{100 * (RMS - AM) / AM:.0f}"
r = 2.0; GM, AM, RMS = np.sqrt(r), (1 + r) / 2, np.sqrt((1 + r * r) / 2)
m["GapTwo"] = f"{100 * (RMS - GM) / AM:.0f}"
with open("../paper/numbers.tex", "w") as fh:
    for k, v in m.items():
        fh.write(f"\\newcommand{{\\n{k}}}{{{v}}}\n")
for k, v in m.items():
    print(k, v)
