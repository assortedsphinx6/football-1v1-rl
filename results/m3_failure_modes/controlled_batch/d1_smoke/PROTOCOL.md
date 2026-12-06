# D1 mechanical smoke registration for independent review

This single mechanical pair tests the native update observer, paired warm-up barriers, immutable snapshot and isolated reload. It supplies no temperature-treatment performance estimate. Source compilation and manifest checks are the only validation performed on the smoke driver. Its empirical execution requires a new owner release.

| Bound | Registered value |
|---|---|
| Arms and initialization | Native pinned SAC, policy seed 141, reset-stream seed 39441. Control auto and intervention auto_0.01. Identical native target entropy −2, policy components, training RNG and empty Adam states. |
| Unique training namespace | [950040000,950041024). Sample with replacement using the paired reset streams and direct/dribbling parity. These mechanical-only IDs are outside all registered scientific populations. |
| Training | Exactly 512 ordered identical warm-up insertions per arm with zero updates, verified by digest before either first update. Then one transition and one native update per arm. Overall 1,026 transitions, two 64-row minibatches, one step per arm for each Adam optimizer. |
| Evaluation | One snapshot reload and one deterministic direct encounter per arm, both on ID 950041024. Two encounters, at most 320 evaluation transitions. Check identical initial observation bytes, snapshot digest, probe action and pre/post learning-state digest. |
| Runtime and storage | One active CPU worker at a time, one Torch intra/inter-op thread, 300 seconds combined. Exclusive artifact root artifacts/d1-mechanical-v1. At most 64 MiB of evidence, 2 MiB per file enforced on the parent and descendants. Two resident workers synchronize before either update. |
| Failure and evidence | Preserve partial directories and stopped receipt. No reuse of IDs for scientific inference, retries, added steps or substitute arms. Retain both insertion logs, actual sample slot/environment witnesses and joined objective rows, Adam counters, snapshots, evaluation receipts and source/output digests. |

The historical saved-record scan and published intervals, including Mohzak's current branch at 08e4280, showed zero known collisions. Unpublished reservations are outside the scan. Recheck the published heads before any future release. The authorized full experiment's seeds, banks, output tree and 40,960-step driver are separate. [Allocation receipt](allocations.json)

Only after independent review and a separate owner release, the pinned interpreter entry point would be `python -IB smoke.py --released-mechanical-only`. Internal worker/evaluation modes are children of that invocation. Reviewers should verify registration.json against the published commit before launch.
