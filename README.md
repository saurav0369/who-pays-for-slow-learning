# Who Pays for Slow Learning?
### Relative Adaptation Speed in a Solvable Leader–Follower Market

**Saurav Sharma** · Submitted to the AAAI-27 Workshop *MATH4AI: Foretelling the Future of AI through Mathematical Foundations*

[Paper (PDF)](paper/who_pays_for_slow_learning.pdf)

<p align="center"><img src="paper/figs/fig_heatmap.png" width="430" alt="Informed rent across learner time constants"></p>

---

## TL;DR
In a solvable leader–follower learning game, **relative adaptation speed decides who pays** — the leader's rent equals the geometric, arithmetic or root-mean-square mean of the noise levels depending on which agent adapts faster than the regime clock — while **average price informativeness stays exactly 1/2**.

## Main results
| | leader tracks the regime | leader averages over regimes |
|---|---|---|
| **follower tracks** | $R_K=\sqrt\Sigma\,\bar\sigma/2$ (arithmetic mean) | $R_A<R_K$ (geometric mean) |
| **follower averages** | $R_B=\sqrt\Sigma\,\sigma_{\rm rms}/2$ (RMS) | $R_B$ |

- **Stationary environment:** one envelope identity (the follower's learned response is stationary in the leader's action at equilibrium) makes learning speed irrelevant — no gain from learning-awareness, stability for every learning-rate ratio.
- **Switching environment:** rents are strictly ordered $R_A<R_K<R_B$, noise traders pay all of it, and informativeness is exactly $1/2$ in every limit.
- **Robustness:** reproduced with LMS and RLS followers, an impact-estimating leader, and a model-free REINFORCE leader.

## Repository layout
```
code/
  kyle.py          stage game, closed forms, timescale limits (A, K, B)
  sim.py           vectorised simulator of the repeated market with learning agents
  checks.py        numerical checks of every proposition, each paired with a fault it must reject
  run_e1.py … run_e7.py   experiments E1–E7 (see table below)
  figures.py       all paper figures from saved results
  make_numbers.py  writes paper/numbers.tex — every number quoted in the paper
results/           saved outputs of every run (JSON / NPZ)
paper/             LaTeX source (AAAI-27 style), figures, compiled PDF
```

## Reproduce
```bash
pip install -r requirements.txt
cd code
python checks.py            # prints ALL-CHECKS-OK
```
| Experiment | Script | What it shows | Runtime |
|---|---|---|---|
| E1 | `run_e1.py` | Stationary co-learning converges to Kyle for all rate ratios | ~1 min |
| E2 | `run_e2.py` | 9×9 timescale map (Fig. heatmap) | ~6 min |
| E3 | `run_e3.py` | RLS follower | ~3 min |
| E4 | `run_e4.py` | 12-seed corner runs | ~7 min |
| E5 | `run_e5.py` | Leader that estimates its own price impact | ~4 min |
| E6 | `run_e6b.py 0.25` | Model-free REINFORCE leader (`run_e6.py`: the diverging fast setting) | ~5 min |
| E7 | `run_e7.py` | Decreasing-step convergence (Proposition 3) | ~5 min |

Then `python figures.py && python make_numbers.py`, and compile `paper/main.tex` with pdfLaTeX.

## Citation
```bibtex
@inproceedings{sharma2027whopays,
  title     = {Who Pays for Slow Learning? Relative Adaptation Speed in a Solvable Leader--Follower Market},
  author    = {Sharma, Saurav},
  booktitle = {AAAI-27 Workshop on Mathematical Foundations of AI (MATH4AI)},
  year      = {2027},
  note      = {Under review}
}
```

## License
Code: MIT. AI-assisted tools were used during the research and writing; the author verified all results.
