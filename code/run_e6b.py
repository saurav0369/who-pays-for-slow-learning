"""E6: model-free policy-gradient (REINFORCE) leader. Policy x = (beta + omega*xi) s, xi ~ N(0,1).
Score-function estimate (r - b s^2) xi / omega with r = realised profit, b a running mean of r/s^2
(baseline independent of xi). E over xi of profit is Sig(beta - lam beta^2 - lam omega^2), so the
beta-gradient is unbiased for dPI/dbeta. The leader never sees lam. LP: LMS as in E2.
Metrics: conditional expected quantities at the policy MEAN beta (exploration excluded)."""
import json, numpy as np, kyle as K, sim
sigs=np.array([0.5,2.0]); D=2000; Sig=1.0
fast, slow = 0.05*D, 31.6*D
import sys; fastI = float(sys.argv[1])*D
corners=[(fastI,fast),(slow,fast),(fastI,slow),(slow,slow)]   # (tau_I, tau_M)
seeds=8; P=4*seeds
tI=np.repeat([c[0] for c in corners],seeds); tM=np.repeat([c[1] for c in corners],seeds)
eI,eM=sim.etas_from_tau(tI,tM,sigs)
srms=np.sqrt(np.mean(sigs**2)); b0,l0=K.kyle(srms,Sig); omega=0.1*b0
rng=np.random.default_rng(606)
beta=np.full(P,b0); lam=np.full(P,l0); base=np.zeros(P); k=rng.integers(0,2,P)
T=3_000_000; burn=T//3; acc={n:np.zeros(P) for n in ["PI","I","M"]}; nm=0; nclip=0
for t0 in range(0,T,20000):
    Z=rng.standard_normal((20000,3,P)); SW=rng.random((20000,P))<1/D
    for i in range(20000):
        sg=sigs[k]
        if t0+i>=burn:
            pi=Sig*(beta-lam*beta**2); L=Sig-2*lam*beta*Sig+lam**2*(beta**2*Sig+sg**2)
            acc["PI"]+=pi; acc["I"]+=1-L/Sig; acc["M"]+=lam*sg**2-pi; nm+=1
        s=Z[i,0]; u=sg*Z[i,1]; xi=Z[i,2]
        x=(beta+omega*xi)*s; y=x+u; r=(s-lam*y)*x
        s2=s*s; g=(r-base*s2)*xi/omega
        base+=0.01*(r/np.maximum(s2,1e-12)-base)*(s2>1e-3)
        lam_new=lam+eM*(s-lam*y)*y; b_new=beta+eI*g
        nclip+=int(((b_new<sim.LO)|(b_new>sim.HI)|(lam_new<sim.LO)|(lam_new>sim.HI)).sum())
        beta=np.clip(b_new,sim.LO,sim.HI); lam=np.clip(lam_new,sim.LO,sim.HI)
        k=np.where(SW[i],1-k,k)
PI=(acc["PI"]/nm).reshape(4,seeds); I=(acc["I"]/nm).reshape(4,seeds); M=(acc["M"]/nm).reshape(4,seeds)
json.dump({"T":T,"seeds":seeds,"omega_over_beta":0.1,"tau_fast_over_D":0.05,"tauI_fast_over_D":float(sys.argv[1]),"tau_slow_over_D":31.6,
 "labels":["fastI_fastM","slowI_fastM","fastI_slowM","slowI_slowM"],
 "PI_mean":PI.mean(1).tolist(),"PI_se":(PI.std(1,ddof=1)/np.sqrt(seeds)).tolist(),
 "I_mean":I.mean(1).tolist(),"M_mean":M.mean(1).tolist(),"nclip":nclip},open(f"../results/e6_summary_fastI{sys.argv[1]}.json","w"),indent=1)
print("done E6")
