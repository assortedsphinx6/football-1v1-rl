# The Art of the Finish

**Online and offline deep reinforcement learning in stylized 1v1 football finishing.**

A research project examining sample efficiency, opponent generalization and learning from fixed demonstrations in a controlled continuous-action environment. Developed as a graduate group project at the University of Chicago (FINM 33165, Autumn 2026).

## Research questions

| Experiment | Question | Methods |
| --- | --- | --- |
| E1 | How efficiently do goalkeepers learn to intercept an attacker? | Heuristic baselines, PPO, SAC |
| E2 | Do learned policies generalize to unfamiliar attacking strategies? | Frozen-policy cross-opponent evaluation |
| E3 (planned) | Can reward-aware offline learning improve on imitation from imperfect demonstrations? | Behavioral cloning, implicit Q-learning |

## Environment

The attacker carries the ball forward at a constant speed and steers laterally. The goalkeeper moves laterally with an acceleration constraint and attempts to intercept the attacker before the goal line. A save yields +1 to the goalkeeper and a goal yields -1 under the base reward. This is a stylized mathematical abstraction, not a realistic football simulator or a penalty shootout. No external dataset is required.

## Project status

**Initialization only.** Simulator implementation, experiment settings, training runs and results have not yet been validated. E1 and E2 are the core deliverables; E3 remains planned and may be removed if feasibility requires it.

- [Project scope and shared technical specification](PROJECT_SCOPE.md) — authoritative research plan.
- [Development instructions](AGENTS.md) — read before making any changes.

The first implementation milestone is the reference audit and validation of the shared simulator and heuristic policies. Installation commands and experiment entry points will be documented once they have actually been tested. No results are reported until independently reproduced and verified.

## Reproducibility

Comparisons will use the same environment dynamics, reward configuration, evaluation protocol and matched online interaction budgets. Training seeds, configs, actual step counts and evaluation outcomes will be logged. Offline learners will use the same frozen dataset without new training interactions. Held-out opponents will not be used to tune models or select checkpoints.

## Attribution

This project replicates and extends the [CS698R Penalty Shot Keeper project](https://github.com/Exploration-Lab/CS698R-Project-Penalty-Shot-Keeper-6) by Akshat Sharma, Devanshu Singla, Naman Gupta and Sarthak Rout (IIT Kanpur, supervised by Prof. Ashutosh Modi). The original [report](https://drive.google.com/file/d/1_xkMm-6JUh_VIgNew1a4vPjCpU2wdI5D/view?usp=sharing) and [presentation](https://docs.google.com/presentation/d/1IQWI3DyXmwVcbSVk2TW5AGpj2htmcwmImcwmi7AX3QY/edit?usp=sharing) are reference materials. Our own implementation and results will be distinguished from the original work. Reuse permissions must be established before redistributing reference code.

This is collaborative research; contributor credits will be finalized with the group. Private course materials, credentials, and large local artifacts must not be committed.
