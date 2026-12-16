# WG-RL-09 Offline_RL

> Reinforcement-learning working group (Statera-Workshop) · Book:  · Environments: FrozenLake, HalfCheetah, InvertedPendulum, MountainCar, MountainCarContinuous

Model-free and model-based offline RL.

Model information in this README is generated from the working-group model list (Excel); each pseudocode block is copied from the header of its code file.

## Models

| ID | Algorithm | Parent → change | Code (one file per environment) | Status | WikiDocs | Book |
|---|---|---|---|---|---|---|
| J01 | BCQ | F10 → generative model keeps actions near the data | [HalfCheetah](HalfCheetah/J01_BCQ.py)<br>[MountainCarContinuous](MountainCarContinuous/J01_BCQ.py) | Planned | J-01 | V30 06_08 |
| J02 | Discrete BCQ | J01 → action-probability threshold | [FrozenLake](FrozenLake/J02_Discrete_BCQ.py)<br>[MountainCar](MountainCar/J02_Discrete_BCQ.py) | Planned | J-02 | V30 06_08 |
| J03 | CQL | F12 → conservative penalty on out-of-data actions | [HalfCheetah](HalfCheetah/J03_CQL.py)<br>[MountainCarContinuous](MountainCarContinuous/J03_CQL.py) | Planned | J-03 | V30 06_08 |
| J04 | CRR | F09 → advantage-weighted policy regression | [HalfCheetah](HalfCheetah/J04_CRR.py)<br>[MountainCarContinuous](MountainCarContinuous/J04_CRR.py) | Planned | J-04 | V30 06_08 |
| J05 | EDAC | F12 → Q ensemble with diversification | [HalfCheetah](HalfCheetah/J05_EDAC.py)<br>[MountainCarContinuous](MountainCarContinuous/J05_EDAC.py) | Planned | J-05 | V30 06_08 |
| J06 | MCQ | F12 → pseudo targets for out-of-distribution actions | [HalfCheetah](HalfCheetah/J06_MCQ.py)<br>[MountainCarContinuous](MountainCarContinuous/J06_MCQ.py) | Planned | J-06 | V30 06_08 |
| J07 | PLAS | J01 → policy in a VAE latent action space | [HalfCheetah](HalfCheetah/J07_PLAS.py)<br>[MountainCarContinuous](MountainCarContinuous/J07_PLAS.py) | Planned | J-07 | V30 06_08 |
| J08 | PRDC | F10 → distance-to-dataset regularization | [HalfCheetah](HalfCheetah/J08_PRDC.py)<br>[MountainCarContinuous](MountainCarContinuous/J08_PRDC.py) | Planned | J-08 | V30 06_08 |
| J09 | IQL (Implicit Q-Learning) | F12 → expectile regression inside the data | [HalfCheetah](HalfCheetah/J09_IQL.py)<br>[MountainCarContinuous](MountainCarContinuous/J09_IQL.py) | Planned | N-09 | V30 06_08 |
| K01 | BREMEN | W01 → model ensemble + behavior-regularized TRPO | [HalfCheetah](HalfCheetah/K01_BREMEN.py)<br>[MountainCarContinuous](MountainCarContinuous/K01_BREMEN.py) | Planned | K-09 | V30 06_09 |
| K02 | COMBO | J03 → model rollouts + conservative regularization | [HalfCheetah](HalfCheetah/K02_COMBO.py)<br>[MountainCarContinuous](MountainCarContinuous/K02_COMBO.py) | Planned | K-10 | V30 06_09 |
| K03 | MAPLE | K06 → adaptive policy with a context encoder | [HalfCheetah](HalfCheetah/K03_MAPLE.py)<br>[MountainCarContinuous](MountainCarContinuous/K03_MAPLE.py) | Planned | K-11 | V30 06_09 |
| K04 | MOBILE | K06 → penalize model-Bellman inconsistency | [HalfCheetah](HalfCheetah/K04_MOBILE.py)<br>[MountainCarContinuous](MountainCarContinuous/K04_MOBILE.py) | Planned | K-12 | V30 06_09 |
| K05 | MOOSE | J01 → VAE reconstruction error for OOD detection | [HalfCheetah](HalfCheetah/K05_MOOSE.py)<br>[MountainCarContinuous](MountainCarContinuous/K05_MOOSE.py) | Planned | K-13 | V30 06_09 |
| K06 | MOPO | W01 + F12 → uncertainty-penalized reward + SAC | [HalfCheetah](HalfCheetah/K06_MOPO.py)<br>[MountainCarContinuous](MountainCarContinuous/K06_MOPO.py) | Planned | K-14 | V30 06_09 |
| K07 | RAMBO | K06 → adversarially trained model | [HalfCheetah](HalfCheetah/K07_RAMBO.py)<br>[MountainCarContinuous](MountainCarContinuous/K07_RAMBO.py) | Planned | K-15 | V30 06_09 |
| K08 | LQR-FLM | - → local linear models + LQR | [InvertedPendulum](InvertedPendulum/K08_LQR_FLM.py)<br>[MountainCarContinuous](MountainCarContinuous/K08_LQR_FLM.py) | Planned | K-F_3 | V30 06_09 |

17 of 17 models have code.

## Results (report seeds 10-14)

| Run | Seeds | Solved | Mean solved episode | Final 100-episode mean | Other metrics (mean) |
|---|---|---|---|---|---|
| BCQ_HalfCheetah | 5 | 0/5 | - | 1440.036 | normalized 98.68, bc_normalized 88.37, bc_return 1265, rule_return 1468 |
| BCQ_MountainCarContinuous | 5 | 5/5 | 99 | 95.500 | normalized 102.8, bc_normalized 102.3, bc_return 94.99, rule_return 92.05 |
| BREMEN_HalfCheetah | 5 | 0/5 | - | 879.262 | normalized 66.28, bc_normalized 79.26, bc_return 1101, rule_return 1468 |
| BREMEN_MountainCarContinuous | 5 | 5/5 | 99 | 93.727 | normalized 101.3, bc_normalized 99.11, bc_return 90.93, rule_return 92.05 |
| COMBO_HalfCheetah | 5 | 0/5 | - | 1019.135 | normalized 74.43, bc_normalized 87.88, bc_return 1254, rule_return 1468 |
| COMBO_MountainCarContinuous | 5 | 5/5 | 99 | 93.741 | normalized 101.3, bc_normalized 102.3, bc_return 94.9, rule_return 92.05 |
| CQL_HalfCheetah | 5 | 0/5 | - | 1110.162 | normalized 79.94, bc_normalized 83.21, bc_return 1164, rule_return 1468 |
| CQL_MountainCarContinuous | 5 | 5/5 | 99 | 92.796 | normalized 100.6, bc_normalized 101.6, bc_return 94.05, rule_return 92.05 |
| CRR_HalfCheetah | 5 | 0/5 | - | 1609.683 | normalized 108.2, bc_normalized 99.3, bc_return 1452, rule_return 1468 |
| CRR_MountainCarContinuous | 5 | 5/5 | 99 | 93.460 | normalized 101.1, bc_normalized 102.9, bc_return 95.68, rule_return 92.05 |
| Discrete_BCQ_FrozenLake | 5 | 5/5 | 99 | 1.000 | normalized 100, bc_normalized 100, bc_return 1, rule_return 1 |
| Discrete_BCQ_MountainCar | 5 | 0/5 | - | -177.092 | normalized 29.51, bc_normalized 90.01, bc_return -125.3, rule_return -117 |
| EDAC_HalfCheetah | 5 | 0/5 | - | 1690.512 | normalized 112.9, bc_normalized 97.88, bc_return 1428, rule_return 1468 |
| EDAC_MountainCarContinuous | 5 | 5/5 | 99 | 94.565 | normalized 102, bc_normalized 102.8, bc_return 95.59, rule_return 92.05 |
| IQL_HalfCheetah | 5 | 0/5 | - | 1520.534 | normalized 103.1, bc_normalized 91.59, bc_return 1319, rule_return 1468 |
| IQL_MountainCarContinuous | 5 | 5/5 | 99 | 93.060 | normalized 100.8, bc_normalized 102.5, bc_return 95.19, rule_return 92.05 |
| LQR_FLM_InvertedPendulum | 5 | 0/5 | - | 1000.000 | normalized 100, bc_normalized 100, bc_return 1000, rule_return 1000 |
| LQR_FLM_MountainCarContinuous | 5 | 5/5 | 99 | 95.160 | normalized 102.5, bc_normalized 101.9, bc_return 94.39, rule_return 92.05 |
| MAPLE_HalfCheetah | 5 | 0/5 | - | 3553.803 | normalized 219.8, bc_normalized 89.64, bc_return 1286, rule_return 1468 |
| MAPLE_MountainCarContinuous | 5 | 5/5 | 99 | 94.288 | normalized 101.8, bc_normalized 97.98, bc_return 89.52, rule_return 92.05 |
| MCQ_HalfCheetah | 5 | 0/5 | - | 1817.647 | normalized 120.1, bc_normalized 98.58, bc_return 1442, rule_return 1468 |
| MCQ_MountainCarContinuous | 5 | 5/5 | 99 | 94.459 | normalized 101.9, bc_normalized 102.1, bc_return 94.63, rule_return 92.05 |
| MOBILE_HalfCheetah | 5 | 0/5 | - | 3509.760 | normalized 217.3, bc_normalized 87.88, bc_return 1254, rule_return 1468 |
| MOBILE_MountainCarContinuous | 5 | 5/5 | 99 | 94.538 | normalized 102, bc_normalized 102.3, bc_return 94.9, rule_return 92.05 |
| MOOSE_HalfCheetah | 5 | 0/5 | - | 2423.021 | normalized 155, bc_normalized 79.96, bc_return 1123, rule_return 1468 |
| MOOSE_MountainCarContinuous | 5 | 5/5 | 99 | 94.458 | normalized 101.9, bc_normalized 102.1, bc_return 94.7, rule_return 92.05 |
| MOPO_HalfCheetah | 5 | 0/5 | - | 1901.487 | normalized 125, bc_normalized 87.88, bc_return 1254, rule_return 1468 |
| MOPO_MountainCarContinuous | 5 | 5/5 | 99 | 94.214 | normalized 101.7, bc_normalized 102.3, bc_return 94.9, rule_return 92.05 |
| PLAS_HalfCheetah | 5 | 0/5 | - | 1494.232 | normalized 101.4, bc_normalized 91.65, bc_return 1317, rule_return 1468 |
| PLAS_MountainCarContinuous | 5 | 5/5 | 99 | 94.769 | normalized 102.2, bc_normalized 101.7, bc_return 94.17, rule_return 92.05 |
| PRDC_HalfCheetah | 5 | 0/5 | - | 1488.449 | normalized 101.2, bc_normalized 89, bc_return 1274, rule_return 1468 |
| PRDC_MountainCarContinuous | 5 | 5/5 | 99 | 93.368 | normalized 101, bc_normalized 102.2, bc_return 94.77, rule_return 92.05 |
| RAMBO_HalfCheetah | 5 | 0/5 | - | 3726.180 | normalized 229.6, bc_normalized 84.31, bc_return 1185, rule_return 1468 |
| RAMBO_MountainCarContinuous | 5 | 5/5 | 99 | 94.515 | normalized 102, bc_normalized 99.08, bc_return 90.9, rule_return 92.05 |

Offline runs: `normalized` = 100 (return − random policy) / (rule policy − random policy) on the same dataset; `bc_normalized` is the behavior-cloning baseline trained on the same dataset and evaluated with the same seeds.

Source: results/summary.csv; curves: results/curves/

## Learning check (1 seed, about 25% of the full budget)

A quick check that each model learns at all; not a benchmark result. Full tuning (seeds 0-2) and report runs (seeds 10-14) are planned for 2027.

| Run | Seed | First 10% mean | Final mean | Verdict | Basis |
|---|---|---|---|---|---|
| BREMEN_HalfCheetah | 1 | 591.988 | 928.89 | learns | normalized 71.14 |
| BREMEN_MountainCarContinuous | 1 | 93.431 | 93.656 | learns | normalized 101.28 |
| COMBO_HalfCheetah | 1 | 1593.721 | 1590.243 | learns | normalized 110.52 |
| COMBO_MountainCarContinuous | 1 | 93.373 | 93.342 | learns | normalized 101.03 |
| LQR_FLM_InvertedPendulum | 1 | 1000.0 | 1000.0 | learns | normalized 100.0 |
| LQR_FLM_MountainCarContinuous | 1 | 95.002 | 95.029 | learns | normalized 102.38 |
| MAPLE_HalfCheetah | 1 | 3619.896 | 3627.573 | learns | normalized 231.86 |
| MAPLE_MountainCarContinuous | 1 | 94.328 | 94.279 | learns | normalized 101.78 |
| MOBILE_HalfCheetah | 1 | 3000.927 | 3007.934 | learns | normalized 194.96 |
| MOBILE_MountainCarContinuous | 1 | 93.945 | 93.912 | learns | normalized 101.49 |
| MOOSE_HalfCheetah | 1 | 2171.693 | 2181.94 | learns | normalized 145.76 |
| MOOSE_MountainCarContinuous | 1 | 94.011 | 93.925 | learns | normalized 101.5 |
| MOPO_HalfCheetah | 1 | 1713.946 | 1714.617 | learns | normalized 117.93 |
| MOPO_MountainCarContinuous | 1 | 94.156 | 94.067 | learns | normalized 101.61 |
| RAMBO_HalfCheetah | 1 | 3588.2 | 3580.568 | learns | normalized 229.06 |
| RAMBO_MountainCarContinuous | 1 | 93.872 | 93.847 | learns | normalized 101.44 |

16 of 16 runs learn. Source: results/learning_check.csv

## How to run (Windows 10, Anaconda Prompt)

```
conda activate rl
cd WG-RL-09_Offline_RL
python <Environment>\<ID>_<Algorithm>.py --seed 10
```

Each run writes `runs/<Algorithm>_<Environment>/seed<k>/` (`summary.json`, a CSV log, `curve.png`). A finished run is skipped when started again.

## Code conventions

- One file per algorithm and environment; no imports from other project modules.
- `# [PC] ...` comments inside `train()` are the matching pseudocode lines, in pseudocode order.
- Only `terminated` ends the bootstrap target; time-limit truncation (`truncated`) bootstraps. The seed is given at the first reset only.
- Judgment: 100-episode moving average of training returns >= the Gymnasium `reward_threshold` (FrozenLake uses `is_slippery=False`).
- The files are generated from shared blocks by `tools/build_single.py` in WG-RL-13; edit the generator, not the files.
- Offline RL files: each run first collects a fixed dataset (random, rule and noisy-rule episodes, one third each) and then learns from it only; the environment is used for evaluation only, `--steps` counts gradient steps, and the judgment uses the final evaluation episodes. A behavior-cloning baseline on the same dataset is stored with every run.

## Pseudocode

One indentation level = 4 spaces; ◀ marks a line changed relative to the parent algorithm.

### J01 BCQ

Parent: F10 · Change: generative model keeps actions near the data

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : conditional VAE G_ω(a | s), perturbation ξ_θ(s, a, Φ) ∈ [−Φ, Φ], critics Q_1, Q_2   ◀
Target : ξ(s, a; θ_targ), Q_i(s, a; φ_targ,i),  θ_targ ← θ,  φ_targ,i ← φ_i
Parameters : α, τ, γ, |B|, perturbation limit Φ, sampled actions n, soft clipped double-Q weight λ   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D   ◀
    Update the VAE on ‖G_ω(s, a) − a‖² + ½ KL(N(μ, σ) ‖ N(0, I))   ◀
    Decode n actions a'_k ~ G_ω(s'),  ã_k ← a'_k + ξ(s', a'_k; θ_targ)   ◀
        y ← r + γ (1 − d) max_k [λ min_i Q_i(s', ã_k; φ_targ,i) + (1 − λ) max_i Q_i(s', ã_k; φ_targ,i)]
    Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2
    Update ξ by gradient ascent on (1/|B|) Σ Q_1(s, a_G + ξ(s, a_G; θ)),  a_G ~ G_ω(s)   ◀
    φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i,   θ_targ ← τ θ + (1 − τ) θ_targ
    Policy: decode n actions from G_ω(s), perturb them, take argmax_k Q_1(s, ã_k)   ◀
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### J02 Discrete BCQ

Parent: J01 · Change: action-probability threshold

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : Q-network Q(s, a; θ), behavior classifier G_ω(a | s)   ◀
Target : Q(s, a; θ_targ),  θ_targ ← θ   (hard update every C steps)   ◀
Parameters : α, γ, |B|, threshold τ, target period C   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D   ◀
    Update G_ω on the cross-entropy − log G_ω(a | s)   (behavior cloning of the dataset actions)   ◀
    Allowed actions A(s') = {a' : G_ω(a' | s') / max_â G_ω(â | s') > τ}   ◀
    y ← r + γ (1 − d) Q(s', argmax_{a' ∈ A(s')} Q(s', a'; θ); θ_targ)   ◀
    Update Q on the Huber loss of Q(s, a; θ) − y   ◀
    every C steps: θ_targ ← θ   ◀
    Policy: a = argmax_{a ∈ A(s)} Q(s, a; θ)   ◀
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### J03 CQL

Parent: F12 · Change: conservative penalty on out-of-data actions

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : stochastic policy π(a | s; θ),  a = tanh(u),  u ~ N(μ_θ(s), σ_θ(s));  critics Q_1, Q_2
Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)
Parameters : SAC parameters (α_θ, α_φ, τ, γ, |B|, learned α) + conservative weight α_CQL, sampled actions n   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D   ◀
    ã' ~ π(· | s'; θ),   y ← r + γ (1 − d) [min_i Q_i(s', ã'; φ_targ,i) − α log π(ã' | s'; θ)]
    R_i ← log Σ_{a ∈ {uniform, π(s), π(s')}} exp(Q_i(s, a; φ_i) − log q(a)) − Q_i(s, a_D; φ_i)   ◀
        (n actions from each proposal q, importance-corrected; a_D = dataset action)
    Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)² + α_CQL R_i,  i = 1, 2   ◀
    Update the actor on (1/|B|) Σ [α log π(ã | s; θ) − min_i Q_i(s, ã; φ_i)],  ã ~ π(· | s; θ)
    Update the temperature on − log α · (log π(ã | s) + H_target)
    φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i   (critics only)
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### J04 CRR

Parent: F09 · Change: advantage-weighted policy regression

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : stochastic policy π(a | s; θ) (tanh-Gaussian), critic Q(s, a; φ)   ◀
Target : Q(s, a; φ_targ),  φ_targ ← φ   ◀
Parameters : α_θ, α_φ, τ, γ, |B|, sampled actions m, temperature β, weight clip w_max   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D   ◀
    y ← r + γ (1 − d) (1/m) Σ_k Q(s', a'_k; φ_targ),  a'_k ~ π(· | s')   ◀
    Update the critic by one gradient descent step on (1/|B|) Σ (Q(s, a; φ) − y)²
    A(s, a) ← Q(s, a; φ) − (1/m) Σ_k Q(s, a_k; φ),  a_k ~ π(· | s)   ◀
    Update the actor on − (1/|B|) Σ min(exp(A(s, a) / β), w_max) log π(a | s; θ)   (a = dataset action)   ◀
    φ_targ ← τ φ + (1 − τ) φ_targ   ◀
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### J05 EDAC

Parent: F12 · Change: Q ensemble with diversification

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : stochastic policy π(a | s; θ),  a = tanh(u),  u ~ N(μ_θ(s), σ_θ(s));  critics Q_1 … Q_N   ◀
Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)
Parameters : SAC parameters + ensemble size N, diversity weight η   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D   ◀
    ã' ~ π(· | s'; θ),   y ← r + γ (1 − d) [min_{i ≤ N} Q_i(s', ã'; φ_targ,i) − α log π(ã' | s'; θ)]   ◀
    g_i ← ∇_a Q_i(s, a; φ_i) at the dataset action;  ES ← (1/(N − 1)) Σ_{i ≠ j} cos(g_i, g_j)   ◀
    Update all critics on (1/|B|) Σ_i (Q_i(s, a; φ_i) − y)² + η ES   ◀
    Update the actor on (1/|B|) Σ [α log π(ã | s; θ) − min_{i ≤ N} Q_i(s, ã; φ_i)],  ã ~ π(· | s; θ)   ◀
    Update the temperature on − log α · (log π(ã | s) + H_target)
    φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i   (critics only)
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### J06 MCQ

Parent: F12 · Change: pseudo targets for out-of-distribution actions

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : stochastic policy π(a | s; θ),  a = tanh(u),  u ~ N(μ_θ(s), σ_θ(s));  critics Q_1, Q_2
Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)
Parameters : SAC parameters + behavior CVAE μ_ω, in-distribution weight λ, sampled actions n   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D   ◀
    Update the CVAE μ_ω on ‖μ_ω(s, a) − a‖² + ½ KL   (behavior model of D)   ◀
    ã' ~ π(· | s'; θ),   y ← r + γ (1 − d) [min_i Q_i(s', ã'; φ_targ,i) − α log π(ã' | s'; θ)]
    OOD actions a_o ~ π(· | x) for x ∈ {s, s'};  pseudo target q_o ← max_{k ≤ n} min_i Q_i(x, â_k; φ_i),  â_k ~ μ_ω(x)   ◀
    Update both critics on λ (Q_i(s, a; φ_i) − y)² + (1 − λ) (Q_i(x, a_o; φ_i) − q_o)²,  i = 1, 2   ◀
    Update the actor on (1/|B|) Σ [α log π(ã | s; θ) − min_i Q_i(s, ã; φ_i)],  ã ~ π(· | s; θ)
    Update the temperature on − log α · (log π(ã | s) + H_target)
    φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i   (critics only)
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### J07 PLAS

Parent: J01 · Change: policy in a VAE latent action space

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : conditional VAE (encoder E_ω, decoder D_ω), latent policy z = z_max tanh(π_θ(s)), critics Q_1, Q_2   ◀
Target : π(s; θ_targ), Q_i(s, a; φ_targ,i),  θ_targ ← θ,  φ_targ,i ← φ_i
Parameters : α, τ, γ, |B|, latent limit z_max, VAE pre-training steps V, double-Q weight λ, policy_update_freq d   ◀
Train the VAE on D for V steps, then keep it fixed   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D   ◀
    a' ← D_ω(s', π(s'; θ_targ)),   y ← r + γ (1 − d) [λ min_i Q_i(s', a'; φ_targ,i) + (1 − λ) max_i Q_i(s', a'; φ_targ,i)]   ◀
    Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2
    if g mod d = 0 then   ◀
        Update the latent policy by gradient ascent on (1/|B|) Σ Q_1(s, D_ω(s, π(s; θ)))   ◀
        φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i,   θ_targ ← τ θ + (1 − τ) θ_targ   ◀
    end if   ◀
    Policy: a = D_ω(s, π(s; θ))   (actions stay on the support of the VAE decoder)   ◀
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### J08 PRDC

Parent: F10 · Change: distance-to-dataset regularization

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : actor μ(s; θ), critics Q_1(s, a; φ_1), Q_2(s, a; φ_2)
Target : μ(s; θ_targ), Q_i(s, a; φ_targ,i),  θ_targ ← θ,  φ_targ,i ← φ_i
Parameters : TD3 parameters (α_θ, α_φ, τ, γ, |B|, σ, c, d) + state weight β, actor weight α_Q   ◀
K ← {(β s_D, a_D)} for every dataset pair   (nearest-neighbour index)   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D   ◀
    ã ← clip(μ(s'; θ_targ) + clip(ε, −c, c), a_low, a_high),   y ← r + γ (1 − d) min_i Q_i(s', ã; φ_targ,i)
    Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2
    if g mod d = 0 then   ◀
        â ← action part of argmin_{(βs_D, a_D) ∈ K} ‖(β s, μ(s; θ)) − (β s_D, a_D)‖   (nearest dataset point)   ◀
        Update the actor on − λ (1/|B|) Σ Q_1(s, μ(s; θ)) + (1/|B|) Σ ‖μ(s; θ) − â‖²,   λ = α_Q / mean |Q_1|   ◀
        φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i,   θ_targ ← τ θ + (1 − τ) θ_targ   ◀
    end if   ◀
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### J09 IQL (Implicit Q-Learning)

Parent: F12 · Change: expectile regression inside the data

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : value network V(s; ψ), critics Q_1, Q_2, policy π(a | s; θ) (tanh-Gaussian)   ◀
Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)
Parameters : α, τ, γ, |B|, expectile κ, inverse temperature β, weight clip w_max   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D   ◀
    Update V on (1/|B|) Σ |κ − 1(u < 0)| u²,   u = min_i Q_i(s, a; φ_targ,i) − V(s; ψ)   (expectile regression)   ◀
    y ← r + γ (1 − d) V(s'; ψ)   (no action is sampled outside the dataset)   ◀
    Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2
    Update the policy on − (1/|B|) Σ min(exp(β (min_i Q_i(s, a; φ_targ,i) − V(s))), w_max) log π(a | s; θ)   ◀
    φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i   (critics only)
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### K01 BREMEN

Parent: W01 · Change: model ensemble + behavior-regularized TRPO

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : Gaussian policy π(a | s; θ), value network V(s; ψ), probabilistic dynamics ensemble {p_k}_{k ≤ N}   ◀
Parameters : N, rollouts per iteration M, horizon h, trust region δ, GAE λ, value epochs   ◀
Train every ensemble member on D by Gaussian maximum likelihood of (s' − s, r)   ◀
Initialize π by behavior cloning on D (maximize log π(a | s))   (the trust region keeps π near this start)   ◀
for i = 1, I do   (TRPO iterations on imagined rollouts;  I = budget / (M h))   ◀
    From M states of D roll π for h steps, one ensemble member p_k per rollout (no real environment interaction)   ◀
    Compute advantages Â_t by GAE(γ, λ) with V(s; ψ)
    θ ← argmax_θ E[π_θ(a | s) / π_old(a | s) Â]  s.t.  KL(π_old ‖ π_θ) ≤ δ   (conjugate gradient + line search)
    Update V on (V(s_t; ψ) − R̂_t)² for a few epochs
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### K02 COMBO

Parent: J03 · Change: model rollouts + conservative regularization

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : stochastic policy π(a | s; θ), critics Q_1, Q_2, probabilistic dynamics ensemble {p_k(s', r | s, a)}_{k ≤ N}   ◀
Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)
Parameters : SAC parameters + N, h, R, f + conservative weight β, sampled actions n   (no reward penalty: r̃ = r)   ◀
Train every ensemble member on D by Gaussian maximum likelihood of (s' − s, r)   ◀
D_model ← ∅   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    every R steps: from states of D roll π for h steps, each step in a random member p_k; add (s, a, r̃, s', d) to D_model   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D
    B ← fraction f of B from D and 1 − f from D_model   ◀
    ã' ~ π(· | s'; θ),   y ← r + γ (1 − d) [min_i Q_i(s', ã'; φ_targ,i) − α log π(ã' | s'; θ)]
    R_i ← log Σ_a exp(Q_i(s_m, a) − log q(a)) over model states s_m − mean Q_i(s_D, a_D) over dataset pairs   ◀
    Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)² + β R_i,  i = 1, 2   ◀
    Update the actor on (1/|B|) Σ [α log π(ã | s; θ) − min_i Q_i(s, ã; φ_i)],  ã ~ π(· | s; θ)
    Update the temperature on − log α · (log π(ã | s) + H_target)
    φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i   (critics only)
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### K03 MAPLE

Parent: K06 · Change: adaptive policy with a context encoder

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : context policy π(a | s, z; θ), critics Q_i(s, z, a), z = f_ψ(last k transitions), dynamics ensemble {p_k}_{k ≤ N}   ◀
Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)
Parameters : MOPO parameters (N, h, R, f, λ) + context length k, context size   ◀
Train every ensemble member on D by Gaussian maximum likelihood of (s' − s, r)   ◀
D_model ← ∅   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    every R steps: from states of D roll π for h steps in ONE member p_k per rollout (k drawn once), z updated from the model transitions   ◀
        r̃ ← r − λ max_k ‖σ_k(s, a)‖   (as MOPO; the policy must infer the member from z)   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D
    B ← fraction f of B from D and 1 − f from D_model   ◀
    ã' ~ π(· | s'; θ),   y ← r + γ (1 − d) [min_i Q_i(s', ã'; φ_targ,i) − α log π(ã' | s'; θ)]
    Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2
    Update the actor on (1/|B|) Σ [α log π(ã | s; θ) − min_i Q_i(s, ã; φ_i)],  ã ~ π(· | s; θ)
    Update the temperature on − log α · (log π(ã | s) + H_target)
    φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i   (critics only)
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### K04 MOBILE

Parent: K06 · Change: penalize model-Bellman inconsistency

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : stochastic policy π(a | s; θ), critics Q_1, Q_2, probabilistic dynamics ensemble {p_k(s', r | s, a)}_{k ≤ N}   ◀
Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)
Parameters : SAC parameters + N, h, R, f + penalty β   (no reward penalty in the rollouts: r̃ = r)   ◀
Train every ensemble member on D by Gaussian maximum likelihood of (s' − s, r)   ◀
D_model ← ∅   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    every R steps: from states of D roll π for h steps, each step in a random member p_k; add (s, a, r̃, s', d) to D_model   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D
    B ← fraction f of B from D and 1 − f from D_model   ◀
    ã' ~ π(· | s'; θ),   y ← r + γ (1 − d) [min_i Q_i(s', ã'; φ_targ,i) − α log π(ã' | s'; θ)]
    for model samples: y ← y − β Std_k[r_k + γ (min_i Q_i(s'_k, a'_k; φ_targ,i) − α log π(a'_k | s'_k))]   ◀
        (s'_k, r_k = mean prediction of member k, a'_k ~ π(· | s'_k): model-Bellman inconsistency)
    Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2
    Update the actor on (1/|B|) Σ [α log π(ã | s; θ) − min_i Q_i(s, ã; φ_i)],  ã ~ π(· | s; θ)
    Update the temperature on − log α · (log π(ã | s) + H_target)
    φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i   (critics only)
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### K05 MOOSE

Parent: J01 · Change: VAE reconstruction error for OOD detection

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : stochastic policy π(a | s; θ), critics Q_1, Q_2, probabilistic dynamics ensemble {p_k(s', r | s, a)}_{k ≤ N}   ◀
Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)
Parameters : SAC parameters + N, h, R, f + penalty λ, VAE steps V   ◀
Train every ensemble member on D by Gaussian maximum likelihood of (s' − s, r)   ◀
Train a VAE G_ω(a | s) on D for V steps;  e(s, a) = ‖G_ω(s, a) − a‖² measures how far (s, a) is from the data   ◀
D_model ← ∅   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    every R steps: from states of D roll π for h steps, each step in a random member p_k; add (s, a, r̃, s', d) to D_model   ◀
        r̃ ← r − λ e(s, a) / mean_D e   (reconstruction error as the out-of-distribution penalty)   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D
    B ← fraction f of B from D and 1 − f from D_model   ◀
    ã' ~ π(· | s'; θ),   y ← r + γ (1 − d) [min_i Q_i(s', ã'; φ_targ,i) − α log π(ã' | s'; θ)]
    Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2
    Update the actor on (1/|B|) Σ [α log π(ã | s; θ) − min_i Q_i(s, ã; φ_i)],  ã ~ π(· | s; θ)
    Update the temperature on − log α · (log π(ã | s) + H_target)
    φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i   (critics only)
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### K06 MOPO

Parent: W01 + F12 · Change: uncertainty-penalized reward + SAC

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : stochastic policy π(a | s; θ), critics Q_1, Q_2, probabilistic dynamics ensemble {p_k(s', r | s, a)}_{k ≤ N}   ◀
Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)
Parameters : SAC parameters + ensemble size N, rollout length h, period R, real fraction f, penalty λ   ◀
Train every ensemble member on D by Gaussian maximum likelihood of (s' − s, r)   ◀
D_model ← ∅   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    every R steps: from states of D roll π for h steps, each step in a random member p_k; add (s, a, r̃, s', d) to D_model   ◀
        r̃ ← r − λ max_k ‖σ_k(s, a)‖   (ensemble uncertainty penalty)   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D
    B ← fraction f of B from D and 1 − f from D_model   ◀
    ã' ~ π(· | s'; θ),   y ← r + γ (1 − d) [min_i Q_i(s', ã'; φ_targ,i) − α log π(ã' | s'; θ)]
    Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2
    Update the actor on (1/|B|) Σ [α log π(ã | s; θ) − min_i Q_i(s, ã; φ_i)],  ã ~ π(· | s; θ)
    Update the temperature on − log α · (log π(ã | s) + H_target)
    φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i   (critics only)
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### K07 RAMBO

Parent: K06 · Change: adversarially trained model

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : stochastic policy π(a | s; θ), critics Q_1, Q_2, probabilistic dynamics ensemble {p_k(s', r | s, a)}_{k ≤ N}   ◀
Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)
Parameters : SAC parameters + N, h, R, f + adversarial weight λ_adv, period K_adv   (r̃ = r)   ◀
Train every ensemble member on D by Gaussian maximum likelihood of (s' − s, r)   ◀
D_model ← ∅   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    every R steps: from states of D roll π for h steps, each step in a random member p_k; add (s, a, r̃, s', d) to D_model   ◀
    every K_adv steps: update the ensemble on NLL(D) + λ_adv E[A(s, a, ŝ') log p_k(ŝ' | s, a)],   ◀
        A = r̂ + γ V(ŝ') − Q(s, a),  ŝ' ~ p_k(· | s, π(s))   (the model learns to lower the value of the policy)
    Sample a random minibatch B = {(s, a, r, s', d)} from D
    B ← fraction f of B from D and 1 − f from D_model   ◀
    ã' ~ π(· | s'; θ),   y ← r + γ (1 − d) [min_i Q_i(s', ã'; φ_targ,i) − α log π(ã' | s'; θ)]
    Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2
    Update the actor on (1/|B|) Σ [α log π(ã | s; θ) − min_i Q_i(s, ã; φ_i)],  ã ~ π(· | s; θ)
    Update the temperature on − log α · (log π(ã | s) + H_target)
    φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i   (critics only)
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### K08 LQR-FLM

Parent: - · Change: local linear models + LQR

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : time-varying linear-Gaussian controller p(u_t | x_t) = N(K_t x_t + k_t, Σ_t), t < T;
    local linear dynamics p(x_{t+1} | x_t, u_t) = N(F_t [x_t; u_t] + f_t, Σ^d_t)
Parameters : horizon T, KL bound ε per step, prior strength n_0, locality width w, known quadratic cost l(x, u)   (I = budget / T)
Fit a global Gaussian over (x, u, x') on all of D (the prior of every local model)   ◀
Fit the behavior controller p_β(u | x) by linear-Gaussian regression of a on s over D;  p ← p_β   ◀
for i = 1, I do
    Propagate the trajectory distribution p(x_t, u_t) of the controller through the local models (Gaussian forward pass)
    Refit F_t, f_t, Σ^d_t: weight each (s, a, s') of D by its density under p(x_t, u_t) (covariance widened by w),   ◀
        blend the weighted Gaussian with the prior (n_0 pseudo-counts) and condition x' on (x, u)
    Find η by bisection on log η so that Σ_t E_x[KL(p(u_t | x_t) ‖ p_β(u_t | x_t))] ≈ ε T   (anchored to the data's controller)   ◀
        LQR backward pass on l(x, u) / η − log p_β(u | x):  K_t = −Q_uu⁻¹ Q_ux,  k_t = −Q_uu⁻¹ q_u,  Σ_t = Q_uu⁻¹
    every K iterations: run the mean controller u_t = K_t x_t + k_t in the environment (evaluation only, not stored)
end for
Run the final mean controller for the evaluation episodes (step t ≥ T uses the gains of step T − 1); the judgment uses their mean return
```

## Sources

- Table of contents: WikiDocs 7888 (Deep Learning Bible, reinforcement learning)
- Model list: RL_Model_List.xlsx

## License

MIT (see LICENSE).
