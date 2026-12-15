<div align="center">

# Who Pays for Slow Learning?

**Relative adaptation speed in a solvable leader–follower market**

[Saurav Sharma](https://github.com/saurav0369)

**Accepted at the MATH4AI Workshop, AAAI 2027** &nbsp;·&nbsp; Montréal, February 2027

[![MATH4AI @ AAAI-27](https://img.shields.io/badge/MATH4AI%20%40%20AAAI--27-accepted-2a78d6?style=flat-square)](https://sites.google.com/view/math4aiworkshop2027)
[![Paper](https://img.shields.io/badge/paper-PDF-eb6834?style=flat-square)](paper/who_pays_for_slow_learning.pdf)
[![checks](https://github.com/saurav0369/who-pays-for-slow-learning/actions/workflows/checks.yml/badge.svg)](https://github.com/saurav0369/who-pays-for-slow-learning/actions/workflows/checks.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab?style=flat-square)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-59636e?style=flat-square)](LICENSE)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/teaser_dark.png">
  <img src="assets/teaser.png" width="100%" alt="Left: a 2x2 table of the leader's rent by which agent adapts faster (0.625, 0.500, 0.729). Right: relative to the both-fast case, noise traders pay 20% less or 17% more while price informativeness stays flat.">
</picture>

When two learning agents share a market, the speed at which each one adapts can decide **who pays the bill**, while price informativeness, the number most evaluations look at, **does not move at all**.

This repository holds the paper, the proofs' numerical checks, every experiment and every figure. Everything runs on a laptop CPU.

---

## The idea in one animation

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/regime_switch_dark.gif">
  <img src="assets/regime_switch.gif" width="760" alt="Animation: noise volume switches between calm and busy. A fast liquidity provider re-learns its price impact in each regime; a slow one keeps a single compromise value. The running extra cost to noise traders under the slow provider ends at +15%.">
</picture>
</p>

An informed trader (the **leader**) trades against a liquidity provider (the **follower**) who learns how far to move the price per unit of order flow. Noise traders give the informed trader cover, and their volume switches between a calm and a busy regime.

A follower that re-learns quickly charges the right price in each regime. A slow one settles on a single compromise: too cheap when the market is calm, too expensive when it is busy. The follower still breaks even on average, so nobody looks broken. But the busy periods carry more volume, and the noise traders end up paying more. In this run the gap reaches **+15%** after 12,000 rounds; the theorem says **+16.6%** in the limit.

## Main result

For two equally likely noise levels $\sigma_L$ and $\sigma_H$, the leader's rent per round, which is exactly what noise traders pay, takes one of three values depending on who adapts faster than the regime changes:

| | **leader tracks the regime** | **leader averages over regimes** |
|---|:---:|:---:|
| **follower tracks** | $R_K=\tfrac{\sqrt{\Sigma}}{2}\cdot\text{arithmetic mean}$ | $R_A=\tfrac{\sqrt{\Sigma}}{2}\cdot\text{geometric mean}$ |
| **follower averages** | $R_B=\tfrac{\sqrt{\Sigma}}{2}\cdot\text{root-mean-square}$ | $R_B$ |

Because geometric ≤ arithmetic ≤ root-mean-square, $R_A \le R_K \le R_B$, strictly whenever $\sigma_L \neq \sigma_H$. In every cell, average price informativeness is exactly $1/2$ and the follower's average profit is exactly $0$.

Three things follow:

- **In a stationary market, speed does not matter.** One envelope identity (the follower's learned price impact is stationary in the leader's aggressiveness at equilibrium) means a learning-aware leader gains nothing, and simultaneous gradient learning is locally stable for every ratio of learning rates.
- **The follower's speed decides.** A follower slower than the regime clock hands the leader the maximum rent $R_B$ whatever the leader does. The leader's own speed matters only when the follower keeps up.
- **The bill grows with volume swings, up to a hard ceiling.** The slow-follower premium $(R_B-R_K)/R_K$ never exceeds $\sqrt{2}-1\approx 41\%$.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/gap_dark.png">
  <img src="assets/gap.png" width="620" alt="Extra cost to noise traders as a share of R_K against the ratio of high to low noise volume, with ceilings at sqrt 2 and sqrt 2 minus 1.">
</picture>
</p>

## Evidence

A 9×9 sweep of the two learners' time constants (4 seeds each, 3 million rounds per run) lands on all three limits at the corners, and moves smoothly between them:

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/timescale_map_dark.png">
  <img src="assets/timescale_map.png" width="600" alt="Heat map of the leader's rent over leader and follower time constants; corners match R_A, R_K and R_B.">
</picture>
</p>

The ordering does not depend on the learning rule. Four quite different learners give the same three answers:

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/robustness_dark.png">
  <img src="assets/robustness.png" width="760" alt="Rent at the three corners for four learner pairs, each close to the theoretical value.">
</picture>
</p>

| corner | theory | gradient leader | leader estimates its own impact | model-free REINFORCE leader | RLS follower |
|---|:---:|:---:|:---:|:---:|:---:|
| **A** follower fast, leader slow | 0.500 | 0.524 | 0.525 | 0.567 | 0.506 |
| **K** both fast | 0.625 | 0.634 | 0.631 | 0.623 | 0.635 |
| **B** follower slow | 0.729 | 0.724 | 0.725 | 0.713 | 0.727 |

The A corner sits a little above theory because a finite simulation never fully separates the two timescales; the REINFORCE leader adds exploration noise on top. Price informativeness stays between 0.492 and 0.501 across the whole sweep.

## Quickstart

```bash
git clone https://github.com/saurav0369/who-pays-for-slow-learning
cd who-pays-for-slow-learning
pip install -r requirements.txt
make quickstart              # or: cd code && python quickstart.py --low 1 --high 3
```

```text
noise volume sigma in {0.5, 2}, Sigma = 1

  limit who adapts faster                  rent / noise cost    vs K  informativeness   rent equals
  A     follower tracks, leader averages               0.500  -20.0%            0.500   sqrt(Sigma)/2 x geometric mean
  K     both track the regime                          0.625   +0.0%            0.500   sqrt(Sigma)/2 x arithmetic mean
  B     follower averages                              0.729  +16.6%            0.500   sqrt(Sigma)/2 x root-mean-square
```

## Reproduce the paper

```bash
make check          # numerical checks of every proposition, about 30 s
make experiments    # re-run E1 to E7, about 30 min
make figures        # paper figures, README figures and the number macros, from saved results
make paper          # compile paper/main.tex (needs pdflatex)
```

| | script | what it shows | time |
|---|---|---|---|
| E1 | `run_e1.py` | stationary market: co-learning converges to Kyle for learning-rate ratios from 0.01 to 100 | 1 min |
| E2 | `run_e2.py` | the 9×9 timescale map above | 6 min |
| E3 | `run_e3.py` | recursive-least-squares follower | 3 min |
| E4 | `run_e4.py` | 12-seed corner runs at double length | 7 min |
| E5 | `run_e5.py` | leader that estimates its own price impact | 4 min |
| E6 | `run_e6b.py 0.25` | model-free REINFORCE leader (`run_e6.py` keeps the faster setting, which diverges) | 5 min |
| E7 | `run_e7.py` | decreasing step sizes: the slow learner converges (Proposition 3) | 5 min |

Every saved output is in `results/`, and every number quoted in the paper is regenerated from those files by `make_numbers.py`. Each check in `checks.py` is paired with a deliberately broken variant that it must reject, so a check that cannot fail does not count as a pass.

## What is proved, what is measured, what is open

- **Proved:** the envelope identity and its three stationary consequences (Proposition 1); the ordering, informativeness and zero-profit results in the three limits (Theorem 1); the geometric/arithmetic/RMS closed forms and the √2 ceilings (Corollary 1); global stability of the averaged slow dynamics (Proposition 2); the pathwise zero-profit identity of an LMS follower (Proposition 4).
- **Proof sketch built on standard stochastic-approximation results:** the slow stochastic learner converges almost surely when the fast one is idealised (Proposition 3).
- **Measured, not proved:** convergence when both learners are stochastic with constant steps; informativeness staying at 1/2 between the limits.
- **Out of scope:** multi-period Kyle markets, competing liquidity providers, nonlinear strategies, calibration to real data.

## Repository layout

```text
code/
  kyle.py                 the stage game, closed forms and the three timescale limits
  sim.py                  vectorised simulator of the repeated market with learning agents
  checks.py               numerical checks of every proposition, each with a fault it must reject
  quickstart.py           the main result for any pair of noise levels
  run_e1.py … run_e7.py   experiments E1 to E7
  figures.py              paper figures from saved results
  make_numbers.py         paper/numbers.tex: every number quoted in the paper
  make_readme_assets.py   README figures (light and dark)
  make_animation.py       the animation above
results/                  saved output of every run
paper/                    LaTeX source (AAAI-27 style), figures and the PDF
assets/                   README figures
```

## Citation

```bibtex
@inproceedings{sharma2027whopays,
  title     = {Who Pays for Slow Learning? Relative Adaptation Speed in a Solvable Leader--Follower Market},
  author    = {Sharma, Saurav},
  booktitle = {MATH4AI Workshop at the AAAI Conference on Artificial Intelligence (AAAI-27)},
  address   = {Montr{\'e}al, Canada},
  year      = {2027}
}
```

GitHub's **Cite this repository** button gives the same entry from [`CITATION.cff`](CITATION.cff).

## License and contact

Code is released under the [MIT License](LICENSE). Questions, ideas or extensions (competing liquidity providers and multi-period markets are the obvious next steps): open an issue or write to sauravsharma0369@gmail.com.
