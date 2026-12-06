# First-wave local consolidation · December 6

The primary checkout fast-forwarded from `f099d344f60c155840bc65393da0add8af360031` to the requested merge `941b3c0f5ef0e857f09116161ead518314b613b5`. During closure it received the owner’s subsequent TODO-only commit `73c4455399a949ce6bada0c50b1c430b59c55baa`, which matched `origin/main` at verification. R6 `5ab07ed7010577276c51a5401fb209e67b022bfc` and R7 `39f762654a785669a1d0065afc13ddebe93f3b69` are ancestors, and both source branches resolve at those commits.

## Actual directory inventory

The workspace root retains the primary `football-1v1-rl/`, the six `football-1v1-rl-r2/` through `football-1v1-rl-r7/` paths, `backups/`, the owner’s three reference/archive files, five historical checkout paths listed below, and `retired-checkouts/`. All six workstream chats reported the same workspace-root working directory. The local machine inventory is `retired-checkouts/inventory.json`.

| Previous workspace-relative path | Current path under `retired-checkouts/` | Operation |
|---|---|---|
| `football-1v1-rl-integration/` | `football-1v1-rl-integration/` | `git worktree move` |
| `football-1v1-rl-learned-accuracy/` | `football-1v1-rl-learned-accuracy/` | `git worktree move` |
| `football-1v1-rl-owner-reactive-feint-v1/` | `football-1v1-rl-owner-reactive-feint-v1/` | `git worktree move` |
| `football-1v1-rl-r4-r1b/` | `football-1v1-rl-r4-r1b/` | `git worktree move` |
| `football-1v1-rl-reactive-release-v1/` | `football-1v1-rl-reactive-release-v1/` | `git worktree move` |
| `football-1v1-rl-shot-accuracy-v1/` | `football-1v1-rl-shot-accuracy-v1/` | `git worktree move` |
| `football-1v1-rl-r5/artifacts/r5prep/clean/` | `r5-preparation-clean/` | Same-volume independent-clone rename |
| `football-1v1-rl-r6/artifacts/r6-preflight/clean-published-r6/` | `r6-preflight-clean-published-r6/` | Same-volume independent-clone rename |
| `football-1v1-rl-r6/artifacts/r6-preflight/clean-r5/` | `r6-preflight-clean-r5/` | Same-volume independent-clone rename |
| `football-1v1-rl-r6/artifacts/r6-preflight/clean-r5-published/` | `r6-preflight-clean-r5-published/` | Same-volume independent-clone rename |

| Historical path retained | Verified dependency |
|---|---|
| `football-1v1-rl-failure-modes/` | Loaded, idle launchd job `org.footballrl.d1-seed103-recovery-v1` points to the original supervisor, working directory and logs. D1 interruptions, recovery checkpoints and minibatches remain there. |
| `football-1v1-rl-c3/` | Loaded, idle `org.footballrl.c3-scientific-v1` binds this working directory, runner and raw ledger paths. |
| `football-1v1-rl-demo-init/` | Loaded, idle `org.footballrl.demo-init-sac-v1` binds the native SAC runner and its output paths. |
| `football-1v1-rl-m3/` | The editable venv imports this checkout’s source. The historical inventory path in `offline_collect.py` resolves the sibling M3 checkout containing the preflight models. |
| `football-1v1-rl-qa-portability/` | The pinned QA venv is editable against this checkout and was used for integrated-main verification. Local tracking/event calibration inputs remain in its data tree. |
| `football-1v1-rl-r6/artifacts/r6-preflight/clean-main/` | Nested historical clone retained inside active R6. Its editable venv imports its own clean-main source and supplies the R6 runtime. |

The three loaded historical jobs were idle at inspection. Their registrations and paths were preserved. The two moved clones with local R5 origins still resolve those origins. The moved R1-B checkout retains its oracle and saved witnesses at its new relative path. The original missing D1 seed-102 intervention fresh ledger remains missing.

## Closure checks

- Before each relocation, the candidate was clean, its branch/HEAD and scientific bytes matched the sealed inventory, and process, open-file, loaded-job, local-origin and venv dependency checks permitted the move. All relocation destinations were on the same volume. The post-move check matched archived member contents and modes and revalidated Git identity.
- All 23 surveyed checkout HEADs, branch assignments and origins were verified. The primary registered all 17 worktrees at their actual paths. Backlinks matched for every linked worktree. The six R2–R7 source imports and four editable interpreter bindings resolved at the intended paths. These checks imported packages without constructing an environment or a learner.
- On integrated main, `PYTHONPATH=src python -B docs/qa/verify_evidence.py` resolved 12 historical commits and 38 paths, matched 209 baseline files, four publication hash sets, 137 hybrid archive members and the feint seals. `PYTHONPATH=src python -B -m football_rl.research evidence docs/research/continuation.json` verified 365 hash references across ten records. Both passed at the owner’s newer main head. The evidence index remains valid.
- All 16 entries in the original local custody manifest passed SHA-256 verification after relocation. The six M3 and six M4 checkpoints, historical action-sandbox ZIP and 1,704 retained D1/C3/demo/M3/QA dependency files matched their recorded hashes. Both locally held Git commits remain resolvable. The local backup and its verified scratch restore share the same physical disk. A disk failure could lose both copies.
- No checkout or branch was removed, no Git data was pruned, and no scientific run or presentation work was performed. The closure receipt is separate from the scientific evidence and owner-controlled documents.
