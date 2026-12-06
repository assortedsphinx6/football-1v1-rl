# R6 local hardware registration v2

One Apple M1 laptop supplies two sequential compute backends. The operator has verified native CPU and Metal/MPS model construction, forward/backward and checkpoint round trips. Hosted workers and other machines have no allocation. The clean integrated science tree is d52115ef8ea5f57d29f14c58648bddca849f5d88. The machine-readable registration pins every imported project source, configuration, dependency specification, namespace audit and runner. The branch registration must be published and clean at launch. Run exactly once in this worktree.

The owner separately authorized this single replacement after reviewing the consumed v1 failure. The original elapsed time was 35.329854708 seconds, with zero resets, steps, updates or encounters. V2 keeps all learner, evaluation and resource settings, uses fresh disjoint IDs and RNGs, and claims a separate `artifacts/r6-v2` directory. The v2 watchdog is 1,764 seconds including startup and readback. Both launches together have a ceiling below 1,800 seconds. Any failure consumes v2. There is no further automatic retry. [Original registration](launch_v1/registration.json) · [Failed launch readback](launch_v1/readback.json)

## Allocation

| Slot | Arm order | Train per arm | Evaluation per arm (half-open IDs) |
|---|---|---:|---|
| M1 CPU | PPO, SAC | 4,096 | [2000200064, 2000200096) |
| Same M1, native MPS | SAC, PPO | 4,096 | [2000200096, 2000200128) |

All four fresh learners use policy seed 2000306111. A separate NumPy PCG64 reset stream seeded 2000306112 samples uniformly with replacement from [2000025000, 2000050000). All arms deliberately share the same sequence by episode index. Training episode counts and trajectories may differ. Every reset assigns direct to even IDs and dribbling to odd IDs. Evaluation starts are paired across algorithms within a backend and disjoint across backends, 16 per opponent in each panel. SB3 supplies its native policy/minibatch randomness. One paired seed measures reproducibility only at this smoke scale.

The replacement passed five synthetic directory/receipt regressions (9.41 s). Two manufactured runs exercised checkpoint saving, native reloading and ledger serialization with learning and simulator calls mocked. Both native backends separately passed zero-interaction construction, forward/backward and save/reload. The independent archive reader runs under the external watchdog.

The allocation is 16,384 actual training steps, 128 fresh encounters and at most 20,480 evaluation steps across the host. Frozen M3 B3 transformed PPO and native SAC retain the original hyperparameters, actor sizes, dynamics, reward, and warm-up. PPO permits up to 160 joint Adam updates per smoke cell at batch 256 with native KL early stopping. SAC consumes 3,584 shared replay batches of 64, each feeding actor, twin-critic and temperature optimizers. Count actual Adam steps from optimizer state. Save, load and verify the final weights and optimizer counters on their native device. Check probe actions before and after load. Evaluate only the reloaded endpoint.

## Resource gate and clocks

Use one worker at a time and one numerical CPU thread. Disable MPS fallback. Require AC, at least 2 GiB free space and 2 GiB available RAM at entry and before each cell. Monitor free space, available RAM (1 GiB running floor), child RSS, host CPU and competing project workers. The output claim is exclusive. Wait while a competing experiment is active. Abort if a competing worker starts, the resource floor fails, or the external watchdog fires. One 1,764-second replacement envelope across both slots includes process start, model initialization, learning, checkpoint and ledger readback. Launch leaves a durable entry, preserves stdout/stderr and journals attempted starts. A failed or interrupted launch consumes this one-shot allocation. Preserve partial evidence and do not retry. A capacity check makes no claim and constructs no scenario.

Report training steps/s, evaluation steps/s and encounters/s, setup, learning, evaluation and cell wall seconds, actual row uses and external time. GPU synchronization brackets timing. Cold device setup and serialization overhead remain visible in wider clocks. CPU/MPS share memory and power, the reverse arm order cannot separate every order effect. One simultaneous host slot is available at most.

## Comparison and provenance

For six frozen M4 actors use the existing strict CPU verifier and the existing pinned float32 tolerances on native MPS inference (atol 1e-5, rtol 1.3e-6). Keep archive digests, restored tensor bytes and computed action bytes distinct. For fresh PPO/SAC record hashes of initialized and trained tensors and action differences on 64 fixed float32 observations spanning the observation Box from low to high. Report descriptive maximum and RMS errors. No acceptance tolerance or performance selection applies to independent stochastic trajectories. Compare shared reset prefixes and actual optimizer work separately. Different evaluation panels across devices preclude a paired score comparison.

The namespace scan covers project worktrees, Git refs and reflogs, known backup ZIP members, snapshots, package sources and notebook source cells. Matches outside R6 are copies of the owner plan, R3's blocked list and R7's reservation list. V1 audited a 96-ID evaluation superset but registered only the first 64 IDs. V2 assigns the remaining 64 IDs in the owner envelope. All four v2 candidate intervals (training, two evaluation panels and RNGs) are disjoint from every v1 assignment. Unreported private allocations, unavailable devices and opaque binary payloads remain unknown. Recheck visible reservations and process occupancy before the one-shot launch. The sealed execution has no R7 runtime dependency.
