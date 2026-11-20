"""E4: four corners of the timescale map, 12 seeds, longer runs (6e6 rounds)."""
import json, numpy as np, kyle as K, sim
sigs=[0.5,2.0]; D=2000; f=D*10**np.array([-1.7,1.5]); seeds=12
corners=[(f[0],f[0]),(f[1],f[0]),(f[0],f[1]),(f[1],f[1])]  # (tau_I, tau_M)
tI=np.repeat([c[0] for c in corners],seeds); tM=np.repeat([c[1] for c in corners],seeds)
eI,eM=sim.etas_from_tau(tI,tM,sigs)
T=6_000_000; r=sim.simulate(eI,eM,sigs,1/D,T=T,burn=T//3,seed=4242)
PI=r["PI"].reshape(4,seeds)
json.dump({"T":T,"seeds":seeds,"labels":["fastI_fastM","slowI_fastM","fastI_slowM","slowI_slowM"],
 "PI_mean":PI.mean(1).tolist(),"PI_se":(PI.std(1,ddof=1)/np.sqrt(seeds)).tolist(),
 "nclip":int(r["nclip"].sum())},open("../results/e4_summary.json","w"),indent=1)
print("done E4")
