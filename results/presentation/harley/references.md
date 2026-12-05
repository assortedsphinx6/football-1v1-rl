# References and attribution

Status key:
- **Verified (web, Dec 5)**: metadata checked against the publisher or arXiv page on December 5, 2026.
- **Verified (repo)**: taken from a pinned repository or a committed project document.
- **Standard, unchecked**: well-known metadata written from memory. Recheck it before the slides are submitted.

| # | Source | Authors / organization | Year | Link / ID | Our use | Status |
|---|---|---|---|---|---|---|
| 1 | CS698R Project: Penalty Shot Keeper (source code) | Akshat Sharma, Devanshu Singla, Naman Gupta, Sarthak Rout; supervised by Prof. Ashutosh Modi, IIT Kanpur (Exploration-Lab) | 2021 | https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6/tree/c70199b72f7ac15f4c0ec2b45b736d41036eb08e | Reference dynamics, independently reimplemented (`reference.py`); comparison table; slide 1 | Verified (repo; audit pinned commit c70199b, Nov 29, 2021). **No license file**: cite and redraw only, copy no code or figures |
| 2 | Penalty Shot Keeper report (9 pp.) and presentation (25 slides) | Same team | 2021 | Report: https://drive.google.com/file/d/1_xkMm-6JUh_VIgNew1a4vPjCpU2wdI5D/view · Slides: https://docs.google.com/presentation/d/1IQWI3DyXmwVcbSVk2TW5AGpj2htmcwmImcwmi7AX3QY/edit | Authors' claims (reported PPO/DDPG/TD3 results, exponential reward); labeled [authors] in `reference_comparison.md` | Links from `docs/REPLICATION_AUDIT.md`; not reopened Dec 5. Public availability of these links is unverified |
| 3 | Phase A1 reference implementation audit | Project team (`docs/REPLICATION_AUDIT.md`) | 2026 | repository | Exact reference rules and the step-88/90 probes | Verified (repo) |
| 4 | Proximal Policy Optimization Algorithms | J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov | 2017 | arXiv:1707.06347 | Online learner (PPO, B3 recipe) | Standard, unchecked |
| 5 | High-Dimensional Continuous Control Using Generalized Advantage Estimation | J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel | 2016 (ICLR) | arXiv:1506.02438 | GAE λ = 0.95 in PPO | Standard, unchecked |
| 6 | Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL with a Stochastic Actor | T. Haarnoja, A. Zhou, P. Abbeel, S. Levine | 2018 (ICML, PMLR 80) | arXiv:1801.01290 | Online learner (SAC) | Standard, unchecked |
| 7 | Soft Actor-Critic Algorithms and Applications | T. Haarnoja et al. | 2018 | arXiv:1812.05905 | Automatic entropy tuning used by SB3 SAC | Standard, unchecked |
| 8 | Offline Reinforcement Learning with Implicit Q-Learning | I. Kostrikov, A. Nair, S. Levine | 2021 preprint; ICLR 2022 | arXiv:2110.06169; https://iclr.cc/virtual/2022/poster/5941 | IQL equations (expectile V, twin-Q targets, AWR-style actor) | Verified (web, Dec 5) |
| 9 | Advantage-Weighted Regression | X. B. Peng, A. Kumar, G. Zhang, S. Levine | 2019 | arXiv:1910.00177 | Background for IQL's advantage-weighted actor | Standard, unchecked |
| 10 | Behavioral cloning (method) | Primary: D. A. Pomerleau, "ALVINN: An Autonomous Land Vehicle in a Neural Network," NeurIPS (NIPS) 1, 1989; M. Bain & C. Sammut, "A Framework for Behavioural Cloning," *Machine Intelligence 15*, 1995 | 1989 / 1995 | — | BC is a method, not a single paper; these are its standard primary references. Our objective is a censored-Gaussian maximum likelihood (`offline_learning.py`). The course BC material, if used, stays private and is cited as "FINM 33165 course notes" without reproduction | Standard, unchecked. Course material not supplied to me |
| 11 | D4RL: Datasets for Deep Data-Driven Reinforcement Learning | J. Fu, A. Kumar, O. Nachum, G. Tucker, S. Levine | 2020 | arXiv:2004.07219 | Scale comparison for offline datasets (`offline_readiness.md` §8) | Standard, unchecked |
| 12 | Policy Invariance Under Reward Transformations | A. Y. Ng, D. Harada, S. Russell | 1999 (ICML) | https://wordpress.andrewng.org/index.php/publication/policy-invariance-under-reward-transformations-theory-and-application-to-reward-shaping/ | Development-only potential-shaping sandbox (not adopted) | Link from TODO.md; unchecked |
| 13 | Gymnasium: A Standard Interface for Reinforcement Learning Environments | M. Towers, A. Kwiatkowski, J. Terry, et al. (16 authors) | 2024 preprint; NeurIPS 2025 Datasets & Benchmarks | arXiv:2407.17032 | Environment API (`gymnasium==1.2.2`) | Verified (web, Dec 5) |
| 14 | Stable-Baselines3: Reliable Reinforcement Learning Implementations | A. Raffin, A. Hill, A. Gleave, A. Kanervisto, M. Ernestus, N. Dormann | 2021 | JMLR 22(268):1–8, https://jmlr.org/papers/v22/20-1364.html | PPO/SAC implementations (`stable-baselines3==2.7.1`) | Verified (web, Dec 5) |
| 15 | PyTorch: An Imperative Style, High-Performance Deep Learning Library | A. Paszke et al. | 2019 (NeurIPS) | arXiv:1912.01703 | Networks and optimizers (`torch==2.9.1`) | Standard, unchecked |
| 16 | StatsBomb Open Data | StatsBomb (Hudl) | snapshot `4b73468f` | https://github.com/hudl/open-data | Calibration (Mohzak) | **Mohzak owns.** Logo and attribution terms outstanding per TODO; do not add a logo here |
| 17 | Metrica Sports sample tracking data | Metrica Sports | snapshot `e706dd50` | https://github.com/metrica-sports/sample-data | Calibration (Mohzak) | **Mohzak owns** |

**Unresolved checks:**
- Recheck every "Standard, unchecked" row.
- Confirm that the report and slide links in rows 1–2 are publicly viewable, or cite them as "supplied privately".
- Confirm with Mohzak the StatsBomb attribution wording and whether the logo appears.

**Attribution rules followed:**
- All diagrams in this directory are drawn independently from the project's own scope and source code.
- No reference-project code, figures or private course material is copied.
