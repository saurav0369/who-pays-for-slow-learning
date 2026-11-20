"""E5: impact-estimating informed trader. The trader does not observe lambda; it regresses the
observed price move on its own order (LMS, time constant tau_I) and uses the estimate in the only
term of its realised-profit gradient that needs lambda. Four corners of the timescale map."""
import json, numpy as np, kyle as K, sim
sigs=[0.5,2.0]; D=2000; f=D*10**np.array([-1.7,1.5]); seeds=8
corners=[(f[0],f[0]),(f[1],f[0]),(f[0],f[1]),(f[1],f[1])]
tI=np.repeat([c[0] for c in corners],seeds); tM=np.repeat([c[1] for c in corners],seeds)
eI,eM=sim.etas_from_tau(tI,tM,sigs)
srms=np.sqrt(np.mean(np.square(sigs))); b0,_=K.kyle(srms,1.0)
kappa=1.0/(tI*b0**2)          # estimator time constant = tau_I at the pooled Kyle point
T=3_000_000; r=sim.simulate(eI,eM,sigs,1/D,T=T,burn=T//3,seed=555,informed_rule="est",kappa=kappa)
PI=r["PI"].reshape(4,seeds); I=r["I"].reshape(4,seeds); M=r["M"].reshape(4,seeds)
json.dump({"T":T,"seeds":seeds,"labels":["fastI_fastM","slowI_fastM","fastI_slowM","slowI_slowM"],
 "PI_mean":PI.mean(1).tolist(),"PI_se":(PI.std(1,ddof=1)/np.sqrt(seeds)).tolist(),
 "I_mean":I.mean(1).tolist(),"M_mean":M.mean(1).tolist(),"nclip":int(r["nclip"].sum())},
 open("../results/e5_summary.json","w"),indent=1)
print("done E5")
