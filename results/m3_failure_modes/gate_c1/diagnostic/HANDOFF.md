# C1 diagnostic · complete ledger, failed final integrity check

**Disposition: stopped.** The unmodified sealed runner completed 512 direct/adaptive pairs on 64 diagnostic physical starts, then failed the final in-memory learner-state check. The raw ledger supports the arithmetic below. The accepted protocol requires a passing diagnostic; this receipt cannot release the fresh assessment. The intended primary estimate on 128 fresh starts remains unmeasured. [Stopped receipt](checks.json) · [Protocol](../PROTOCOL.md)

## Execution and failure

- Remote research and main heads matched the accepted preparation and integrated main. Mohzak's published branch still pointed to design commit `17306369d0039df66e982dbf9d2bd30f32ba7c8f`. The published interval/source scan reproduced the sealed range receipt byte-for-byte (SHA-256 `7a7086b01368d76fcae226a08f962a12cb6d022429c4339bd4512526c5347f3e`). Private allocations remain outside this coverage.
- Five sealed hashes and 105 scientific/dependency/metadata/ZIP identities matched. The pinned interpreter ran isolated (`-IB`), with source-origin checks in the executing process for all 63 imported project/SB3 modules. Torch reported one intra-op and one inter-op thread. The launch record documents the external origin guard. [Runtime provenance](runtime.json) · [Invocation source as text](launch_record.txt)
- 1,024 resets, 1,024 completions, 42,495 transitions, 49.059696 seconds (1,800-second combined ceiling). Direct and adaptive used 64 IDs × eight keepers each. Native-mode parity, initial learner hashes and the runner's incoming-state, action, latent, release and interception checks all preceded completion of the ledger. Divergence was permitted in the **outgoing release transition**, including its terminal event. Fresh encounters, updates and training were zero.
- The traceback ends at `main → {name: check()} → state_hash → torch.isfinite(x)`, after leaving `torch.inference_mode()`. Torch raised `RuntimeError: abs(): functions with out=... arguments don't support automatic differentiation, but one of the arguments requires grad.` The registered hash function iterates policy state plus SAC's separate `log_ent_coef`. The policy freeze excludes that separate tensor. Static inspection of all three authenticated SAC variable members found `log_ent_coef` serialized by `_rebuild_tensor_v2` with the gradient flag true. This explains how the initial hash can succeed inside inference mode and the final check fail outside it. The failed dictionary assignment preserved no per-endpoint final in-memory hashes. No evidence of actual parameter mutation was found; final in-memory equality remains **unverified**. Re-reading all 105 on-disk hashes, including six ZIPs, succeeded. A disk read cannot recover lost live state. [Sealed verifier](../run.py) · [Independent readback](reconciliation.json)

## Diagnostic ledger readback only

Each keeper had 64 paired starts. All encounters resolved. No misses or truncations occurred. The CI is the registered conditional paired percentile bootstrap, 20,000 resamples of the 64 IDs with PCG64 seed 3316508. It describes sampling variation in this ledger; it cannot correct the failed integrity check.

| Keeper | Intercepted in each arm | Shared shots | Direct / adaptive saves | Direct / adaptive preventions | Adaptive gains / losses | Difference pp [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Greedy | 21 | 43 | 32 / 5 | 53 / 26 | 0 / 27 | −42.19 [−54.69, −29.69] |
| Rush | 23 | 41 | 33 / 10 | 56 / 33 | 0 / 23 | −35.94 [−48.44, −25.00] |
| PPO 0 | 0 | 64 | 32 / 0 | 32 / 0 | 0 / 32 | −50.00 [−62.50, −37.50] |
| PPO 1 | 0 | 64 | 24 / 0 | 24 / 0 | 0 / 24 | −37.50 [−50.00, −25.00] |
| PPO 2 | 0 | 64 | 30 / 0 | 30 / 0 | 0 / 30 | −46.88 [−59.38, −34.38] |
| SAC 0 | 0 | 64 | 24 / 0 | 24 / 0 | 0 / 24 | −37.50 [−50.00, −26.56] |
| SAC 1 | 15 | 49 | 38 / 6 | 53 / 21 | 0 / 32 | −50.00 [−62.50, −37.50] |
| SAC 2 | 1 | 63 | 32 / 0 | 33 / 1 | 0 / 32 | −50.00 [−62.50, −37.50] |

For rush, interception contributed 23/64 under both rules. Among the **same 41 released shots**, direct save/prevention was 33/41 (80.49%) and adaptive was 10/41 (24.39%). The conditional difference was −23/41; multiplying by 41/64 gives exactly −23/64, the observed unconditional difference. The complete rule changes both keeper dependence and continuous versus five-candidate aim support. The descriptive comparison cannot isolate adaptivity alone.

Independent analysis verified ordered keys for all 512 pairs, one recorded physical-latent digest per ID across its eight keepers, 64 distinct digests, matched interception and release membership, arm-level steps and goal/save/interception/miss/truncation denominators. Exact rational arithmetic reconciled both prevention identities for every keeper. Save-given-release and prevention-given-release are reported separately, with undefined values specified for zero released shots. Intervals were reconstructed from gain/loss resampling and checked against resampling signed paired differences. The independent checks use ledger witnesses; per-transition state/action equality and arm-latent comparisons were executed by the sealed runner. [Paired outcomes and steps](paired_outcomes.csv) · [Physical-start digests](physical_starts.csv) · [All arm rates](outcomes.csv) · [Discordances and intervals](contrasts.csv) · [Independent analysis](reconcile.py)

**Evidence custody.** Raw ledger `artifacts/c1-aim-rules-v1/diagnostic/pairs.jsonl` retained locally, SHA-256 `85af5a4b02d31f9794352be5e8d5ab29fd5bdcb44014718d59f6db8636b1ec83`. Exact diagnostic `checks.json` SHA-256 **`ce2942e87f8b937555c09b85e6d7ae66569dd9ab5ad6badfb47ff72077dca6f8`**. It identifies a stopped receipt. The assessment runner requires both the correct hash and `status=passed`. No passing digest exists and no runner-produced summary was written. No repair, substitution or rerun was made.
