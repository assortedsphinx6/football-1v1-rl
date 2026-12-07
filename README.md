# The Art of the Finish

Can a learned goalkeeper defend a one-on-one ground shot, and which skills transfer when the attacker changes? This FINM 33165 project at the University of Chicago compares PPO, SAC, behavioral cloning and IQL against fixed goalkeeping heuristics in a top-down simulator.

<a id="scientific-baseline--december-4"></a>

| Start here | What it answers |
|---|---|
| [Current results](docs/CURRENT_RESULTS.md) | Which numbers can I report? Frozen V1 outcomes, matched intervention effects, physical and strategic findings, and limits on interpretation. |
| [Evidence and reproduction](docs/EVIDENCE.md) | Which checkout, ledger or saved-data verifier supports a claim? Includes historical notebooks, unsuccessful interventions and private artifact dependencies. |
| [Project scope](PROJECT_SCOPE.md) | What did the owner freeze for the original study? |
| [Master TODO](TODO.md) | What has the owner recorded or released? Dated research dashboards remain historical. Proposed final-phase amendments await owner review. |

**Current boundary.** The original benchmark, follow-up investigations and protected SAC study have finished. The final V2 environment and learning recipes are proposals. Fresh cross-version training and assessment are pending. [Proposed benchmark and remaining decisions](docs/CURRENT_RESULTS.md#6-pending-final-integrated-benchmark)

## Reproduction environment

Use a project-local Python 3.11 environment. Install the pinned package with `python -m pip install setuptools==80.9.0 -e '.[demo]'`, then run `python -m pip check`. For notebook review use `python -m ipykernel install --sys-prefix --name football-m1 --display-name "Football M1 (Python 3.11)"`. Saved-data checks and Windows setup are documented separately. [Saved-evidence verification](docs/EVIDENCE.md#reproduce-a-saved-result) · [Platform-specific setup](https://github.com/assortedsphinx6/football-1v1-rl/blob/4ea963b13942749f78dc908df3f5b606eb0ddc66/README.md#reproduction-environment)

The reference module independently reproduces mathematical fixtures from the IIT Kanpur CS698R Penalty Shot Keeper project by Akshat Sharma, Devanshu Singla, Naman Gupta and Sarthak Rout, supervised by Ashutosh Modi. The enhanced football environment and its experiments are separate work. [Reference audit](docs/REPLICATION_AUDIT.md) · [Team contributions, algorithms and data attribution](docs/EVIDENCE.md#sources-and-attribution)
