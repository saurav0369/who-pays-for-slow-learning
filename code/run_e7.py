"""E7: decreasing (Robbins-Monro) step sizes, one learner idealised, the other stochastic.
(B) leader plays beta = 1/(2 lam) exactly; LP runs projected LMS.  (A) LP plays lam_R(beta; sig_k)
exactly; leader runs projected SGD. Step a_t = c/(t+t0)^0.7. Reports |iterate - limit| at checkpoints."""
import json, numpy as np, kyle as K
sigs=np.array([0.5,2.0]); D=2000; Sig=1.0; q=np.array([.5,.5])
lamB=K.limit_B(sigs,q,Sig)["lam"][0]; betaA=K.limit_A(sigs,q,Sig)["beta"][0]
seeds=16; T=4_000_000; cps=[10**4,10**5,10**6,4*10**6]
rng=np.random.default_rng(707)
lam=np.full(seeds,3*lamB); beta=np.full(seeds,3*betaA); k=rng.integers(0,2,seeds)
lo,hi=0.01,100.0; out={"B":{},"A":{}}
t=0
for t0 in range(0,T,20000):
    Z=rng.standard_normal((20000,2,seeds)); SW=rng.random((20000,seeds))<1/D
    for i in range(20000):
        t+=1; a=0.5/(t+1000)**0.7; sg=sigs[k]; s=Z[i,0]; u=sg*Z[i,1]
        # (B)
        bB=1/(2*lam); y=bB*s+u; lam=np.clip(lam+a*(s-lam*y)*y,lo,hi)
        # (A)
        lA=beta*Sig/(beta**2*Sig+sg**2); y=beta*s+u
        beta=np.clip(beta+a*(s*s-lA*y*s-lA*beta*s*s),lo,hi)
        k=np.where(SW[i],1-k,k)
        if t in cps:
            out["B"][t]=[float(np.mean(np.abs(lam/lamB-1))),float(np.max(np.abs(lam/lamB-1)))]
            out["A"][t]=[float(np.mean(np.abs(beta/betaA-1))),float(np.max(np.abs(beta/betaA-1)))]
json.dump({"seeds":seeds,"start":"3x limit","step":"0.5/(t+1000)^0.7","lamB":lamB,"betaA":betaA,"relerr_mean_max":out},
          open("../results/e7_summary.json","w"),indent=1)
print("done E7")
