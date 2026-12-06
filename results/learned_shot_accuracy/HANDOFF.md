# Execution request for learned goalkeeper shot robustness

**Requested decision.** Authorize one execution of seal `db37b3b5d7e6ea00f49e1114c6d1f97e71fc04a8d75267d144a20cbcf9be74f6`. The primary result will be the change at 4° versus 0° in the equal-pair demonstration-minus-control prevention advantage on 128 new adaptive starts. The 64 direct and 64 dribbling starts, Rush, Angle and stationary contact-disabled reference provide secondary comparisons. All six final learned actors are registered. The driver reports both constituent gains, each seed pair, physical-start-paired conditional intervals, and the full separation of active defense from misses and off-target contacts. [Protocol](PROTOCOL.md) · [Fixed population and hashes](../../configs/learned_shot_accuracy_v1.json)

**Preparation passed.** All six checkpoint files authenticated, and their submitted and projected actions matched native SAC exactly in 210 synthetic comparisons. Eight tests passed, including pre-release path comparison, a known-answer interaction and partial-run handling. Preparation consumed zero scientific encounters and zero updates. The local scan detected a competing reactive-release reservation before assignment. The registered 1931-series banks were disjoint from the known intervals. Unreported private reservations remain unobservable. [Validation receipt](validation.json) · [Allocation check](allocations.json) · [Source and runtime identities](seal.json)

**Ceiling.** Exactly 4,608 encounters, at most 737,280 simulator transitions, zero learning updates, one serial CPU worker/thread, 1,800 seconds, 32 MiB of raw trace and at least 1 GiB free at entry. At release, verify the published source and seal, current namespace reservations, available resources, idle empirical worker slot and unused output directory. The exclusive directory is `artifacts/learned-shot-accuracy-v1`. Preserve any partial evidence and stop after this single invocation.

From the dedicated research worktree, the proposed command following explicit release is

```sh
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 \
    MPLCONFIGDIR=/tmp/learned-accuracy-mpl \
    ../football-1v1-rl/.venv/bin/python -IB results/learned_shot_accuracy/run.py \
    --execute-approved db37b3b5d7e6ea00f49e1114c6d1f97e71fc04a8d75267d144a20cbcf9be74f6
```

The default invocation without the execution argument only authenticates the seal, runtime and actors. A completed scientific run must reconcile 2,304 matched possession histories, every assigned terminal record, unchanged weights and exact resource consumption. The owner checklist can record registered, synthetically validated and awaiting release.
