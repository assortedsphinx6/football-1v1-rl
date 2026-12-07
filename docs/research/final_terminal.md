# F2 terminal handoff

Run from the pinned R7 checkout on the designated coordinator/worker. The commands below use the retained Host A CPU interpreter and a local POSIX process-group watchdog. Keep one central SQLite registry on the coordinator's local disk. Host B placement still requires independent hardware, runtime, capacity and custody confirmation. This bridge dispatches on the coordinator machine. It does not dispatch to a remote host.

## Pilot

Set up the shell. The help command is safe to run before a release.

```sh
cd "$HOME/Desktop/1V1 Football/football-1v1-rl-r7"
PY="$PWD/../football-1v1-rl/.venv/bin/python"
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
F2_HOME="$HOME/Desktop/1V1 Football/coordination/final-execution"
F2_ROOT="$F2_HOME/pilot-a"
f2() { "$PY" -B -m football_rl.research.final_terminal --control "$F2_HOME/control" --root "$F2_ROOT" "$@"; }
f2 --help
```

Once the coordinator authorizes preparation, provision the control store once and prepare the candidate. Keep the same control directory for subsequent stages. Each successful command prints its artifact path and raw SHA-256.

```sh
JOB=pilot-a
f2 init
f2 prepare "$JOB" --host A
```

Each job uses the following sequence. Supply the reviewed candidate SHA, issuer's registration SHA and owner's release SHA from the preceding checkpoints. Set the authorization references to the corresponding owner decisions. Set `UNTIL` to the confirmed end time with a UTC offset. The CLI verifies each supplied digest. An R6 resource refusal leaves the job unstarted. Issuance consumes the namespace and launch spends the single claim.

```sh
f2 issue "$JOB" --plan-sha "${CANDIDATE_SHA:?reviewed candidate SHA required}" --owner-reference "${ISSUE_REF:?issuance authority required}"
f2 release "$JOB" --registration-sha "${REG_SHA:?issued SHA required}" --until "${UNTIL:?confirmed window required}" --owner-reference "${RELEASE_REF:?execution release required}"
f2 launch "$JOB" --registration-sha "$REG_SHA" --release-sha "${RELEASE_SHA:?owner release SHA required}"
f2 readback "$JOB"
```

For monitoring in a second terminal with the same shell setup and job name, run `f2 status "$JOB"` or `tail -F "$F2_ROOT/work/$JOB/worker.log"`. The closure records the watchdog clock, exit, retained files, begun and completed operations, any open debit and independent R6 checks. Readback verifies the closure against the registry and writes `work/$JOB/readback.json`. A failed worker remains spent. An uncertain process or lock after host loss requires coordinator reconciliation.

The pilot uses 316 authenticated historical V1 training rows from eight Greedy/Rush episodes for timing on both deployments. Per host it runs four PPO/SAC cells at 2,048 transitions and eight 128-row prefit batches each, four BC/IQL cells at eight 128-row batches each, and six Greedy timing cells of 16 starts. V1 uses direct, dribbling and adaptive opponents. V2 uses fixed actual-keeper aim, pressure-reactive actual-keeper aim and fixed risk-aware aim. The host ceiling is 900 seconds and 1 GiB, with one numerical thread. Elapsed worker time and native per-cell times are separately recorded.

## Production

Use a separate custody root and the same control store. For each job, use the issue, release, launch and readback commands above with that job's own pins. Supply the R7-cleared even namespace base for collection and explicitly released time and storage ceilings for **each** stage. Keep the same checkout for all stages.

```sh
F2_ROOT="$F2_HOME/production"
JOB=collect
f2 prepare "$JOB" --host A --base "${PRODUCTION_BASE:?R7 clearance required}" --seconds "${WORKER_SECONDS:?}" --output-mib "${OUTPUT_MIB:?}"
# Issue, release, launch and read back collect. Then verify both unions and coverage.
f2 freeze

# Prepare one complete matched block at a time on its approved host.
JOB=fit-ppo-0
f2 prepare "$JOB" --host "${PLACED_HOST:?}" --seconds "${WORKER_SECONDS:?}" --output-mib "${OUTPUT_MIB:?}"

# After all required fits have verified receipts, prepare the primary endpoint stage.
JOB=endpoint
f2 prepare "$JOB" --host A --m3-root "$PWD/../football-1v1-rl" --seconds "${WORKER_SECONDS:?}" --output-mib "${OUTPUT_MIB:?}"
```

The fit job names are `fit-ppo-{0,1,2,3}`, `fit-sac-{0,1,2,3}`, `fit-bc-{0,1,2}` and `fit-iql-{0,1,2}`. Each job runs its four matched A–D conditions. Collection requires 2,100 union episodes per version. Freeze checks both versions, both recipes, split isolation and the registered coverage floors. Online fits use 102,400 interactions per cell, with 2,000 supervised batches for improved starts. Offline fits use 5,000 batches per cell.

Endpoint readback requires all 74,752 registered rows, their native terminal evidence, 56 fresh endpoints, 12 historical actors and five heuristics. It reports D−C on V2 IID active defense alongside the registered secondary contrasts, including D−A. Effects are fractions. Between-block variation and conditional, paired physical-start bootstrap intervals are separate fields. The `diagnostic` and `hybrid` job names use the same stage commands and separate grants. Hybrid readback verifies the retained LL and LA possession prefixes before using the paired endpoint rows.

The owner still determines placement, production namespace, per-stage budgets, release windows and the evidence cutoff. Use the pilot's measured exposure for that decision. F2 fixtures provide no physical throughput estimate.
