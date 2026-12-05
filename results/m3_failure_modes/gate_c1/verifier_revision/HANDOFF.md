# C1 live checkpoint verifier · proposal for Coordinator 03

## Recovered work

The interrupted reassessment reached source inspection of the frozen environment, opponents, actuator, geometry and evaluation code. It located the FINM 33165 caption materials and the prior course notes, and identified primary-paper leads by Raffin, Matheron, Engstrom and Haarnoja. No new scientific conclusion, completed paper synthesis, experiment ranking or separate reassessment draft was recovered from the research worktree at `5fcd241b0b3129c506acc8f7733bfd6edf9f629b`. The newer owner TODO at `5128ab1` had not been verified in that checkout. Coordinator 03 owns the wider reassessment, shot-accuracy research, exploration design and distributed-training planning. The existing register retains the full hypothesis and action history. [Research register](../../../../docs/handoffs/m3_failure_mode_investigation.md) · [Previously completed literature and course notes](../../HANDOFF.md#f-what-comparable-research-establishes)

## What failed

The stopped receipt records 1,024 completed encounters, 42,495 transitions and 49.05969587498112 seconds for 64 physical starts. The final verifier ran after the rollout's inference-mode block. It called `torch.isfinite(x)` before detaching `x`. All three historical SAC archives had a separately stored `log_ent_coef` with its gradient flag set. Freezing the policy leaves that standalone tensor outside the freeze. This explains the reported autograd error. Initial checks ran inside inference mode. The final dictionary comprehension discarded its partial results when an exception interrupted it. The recorded last pair identifies the last encounter. The failing learner’s identity was never persisted. No final live digest is recoverable from this receipt. [Stopped receipt](../diagnostic/checks.json) · [Original failure analysis](../diagnostic/HANDOFF.md) · [Revision request](../diagnostic/REVISION_REQUEST.md)

The original acceptance review parsed the runner and checked its seal, input identities and schedule. It did not exercise a gradient-enabled standalone tensor across the change of Torch context. Policy freezing and a successful initial check therefore left the exit path untested. [Static review](../STATIC_REVIEW.md) · [Sealed source](../run.py)

## Proposed source change

The [exact unified diff](proposed.patch) targets the sealed runner and adds one synthetic test beside the candidate. The repair is local to the research runner. `verified_state_hash` detaches each live tensor before testing finiteness, inside an explicit `torch.inference_mode()` on every call. It feeds SHA-256 the original CPU NumPy bytes in `policy.state_dict()` iteration order, followed by the historical SAC `log_ent_coef` when present. It compares directly with that endpoint’s official `reloaded_parameters_sha256`. Strict CPU loading, policy dtype/shape checks and the live objects captured by each closure remain as registered.

At entry and exit, `record_state_check` records the phase and endpoint, calls its verifier, and atomically replaces `checks.json` after each successful comparison. A failing comparison adds no digest. On an ordinary exception, the runner’s existing handler marks the receipt stopped and its final save preserves the failed endpoint and earlier successes. An abrupt process kill can leave only the last completed write. The two added helpers allow the fixture to exercise the actual verifier and receipt writer without invoking the runner’s CLI.

| SHA-256 identity | Digest |
|---|---|
| Sealed v1 runner used as patch base | `5d8317635dcd3382f74e5fbcf502a62f9a261d4c881bfa7986dcebaf725b6f9c` |
| Proposed patch | `8f3ac4d59834112b2b2a2d5d97107c30100886a8162f40d7978d4783d7954dd1` |
| Candidate runner after applying the patch to a copy | `fc4f78669468b70e8672ce630fae02d90f908896be7ee7cb40bd65b863460df8` |
| Candidate synthetic fixture | `f2447b70294751ad6238c5770467807f74f97842862442f3780a0e1c2e4eac00` |

## Synthetic acceptance contract

One CPU fixture uses a frozen parameter, a buffer, a grad-enabled rank-zero scalar, and a one-element grad-enabled tensor saved to memory and reloaded under inference mode using `weights_only=True`. The parameter and buffer names deliberately sort in reverse of their official iteration order. The only file output is a temporary synthetic receipt. After separate fixture approval, the proposed command from the candidate directory is `<pinned-python> -IB verifier_fixture.py` using Python 3.11.4, Torch 2.9.1, NumPy 2.2.6 and one Torch intra-op and inter-op thread. Preserve the fixture source hash, runtime, command, exit status and full test output for review.

| Check | Required observation |
|---|---|
| Historical failure witness | On the same reloaded gradient-enabled inference tensor, the original finite check succeeds inside inference mode and raises the recorded autograd error class with “requires grad” outside it. If the witness differs, report that discrepancy and keep the reproduction open. |
| Entry and exit | With and without an enclosing inference context, policy-only bytes `[3.0, -0.0, -2.0]` and policy-plus-temperature bytes (append `1.0`) match an independent native float32 `struct.pack` oracle. Test both standalone shapes. On the recorded little-endian host the two expected digests are `c66b8bb12687c667eb7d819c3424421035bad79bcc139a16a9089ab212299647` and `be6e7734b2124e5844479d2fa6d0e91632c6f62ada6cefff52d13757ba905f92`. The reloaded tensor retains its gradient flag and has no accumulated gradient. |
| Finite byte mutation | Change the same live temperature from 1.0 to the next float32 above it. Confirm exactly one byte changed. A check against the original digest must raise `ValueError("frozen learner identity")`. |
| Nonfinite input | Set the synthetic temperature to positive infinity and provide the digest of those exact bytes. The check must still raise `ValueError("nonfinite model")`. |
| Partial receipt | Read from disk after entry and after the first successful exit. The verified endpoint must already be present. When the next endpoint fails, the prior digest must survive, the failed endpoint must have no digest, and its identity and phase must be available to the runner’s stop handler. |

## Revised registration requirements

1. Publish a separately versioned registration before any empirical decision. Bind its runner, fixture, protocol, range inventory, static review and accepted synthetic result by hash. Record the v1 parent seal and stopped receipt. Specify an exclusive new artifact directory and version-specific predecessor validation. The diff above covers the verifier only. Its existing v1 seal and output path make it unsuitable for launching a revised stage as supplied.
2. Keep the original eight keepers, endpoint ordering and hashes, both arms, paired starts and denominators, scientific settings, bootstrap and stopping criteria. The primary remains the fresh rush adaptive-minus-direct prevention difference in percentage points over 128 assigned starts. Direct aim has continuous support and adaptive selection has five candidate targets. The estimand combines target support and keeper dependence. [Original protocol](../PROTOCOL.md)
3. Carry forward the exhausted 64-start diagnostic allocation, 1,024 encounters, 42,495 transitions and 49.05969587498112 seconds against the original 1,800-second combined cap. Preserve the original ranges, per-encounter bound of 160 transitions and 2,048-encounter fresh cap. This proposal allocates zero starts, resets, predictions, transitions and updates. A future disposition must explicitly resolve the exhausted predecessor budget and stage authorization. The 128-start assessment remains unopened.
4. Acceptance of any future empirical receipt requires all six official initial and final live digests, the matching revision seal, passing status, complete registered counts and verified output hashes. Diagnostic and assessment releases remain independent. Neither a synthetic pass, a disk reconstruction, nor the v1 stopped receipt can establish the missing final v1 live state. H7/H10 and A20 therefore retain their recorded disposition. Coordinator 03’s immediate review decision concerns only the proposed verifier and its synthetic test.

## Checks completed for this handoff

`git apply --check --whitespace=error` accepted the patch against the sealed runner. Applying it in a temporary source-only tree reproduced both candidate hashes above. Isolated Python 3.11.4 parsed and compiled both files without executing their code. An AST comparison found changes to existing functions only in `model` and `main`, plus the two verifier helpers. The synthetic oracle digests above were calculated with standard-library byte packing. The Torch fixture has **not been run**. No live endpoint, scenario or training workload was accessed.

The five original sealed files verified against registration SHA-256 `1bb9206ad91e2608cd56734dcb49315b216bcd537bbf9cef8306826b01e017b0`. The tracked and retained stopped receipts both hash to `ce2942e87f8b937555c09b85e6d7ae66569dd9ab5ad6badfb47ff72077dca6f8`. The retained raw ledger hashes to `85af5a4b02d31f9794352be5e8d5ab29fd5bdcb44014718d59f6db8636b1ec83`. Only bytes were hashed for these custody checks. The original diagnostic remains stopped. [Registration](../registration.json) · [Diagnostic handoff and retained artifact paths](../diagnostic/HANDOFF.md)
