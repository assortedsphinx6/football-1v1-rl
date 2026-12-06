# Protected SAC auxiliary-imitation slot

**Prepared and mechanically validated; scientific execution remains held.** The recipe adds 0.10 times a fresh 128-row demonstration MSE to each native SAC actor step in three treatment cells and keeps the other three actors on ordinary SAC. All six receive matched supervised initialization. The treatment adds 39,124,992 demonstration draws across three actors. The 614,400 online interactions and 611,328 native steps of each optimizer are matched. [Hypothesis, screen and accounting](PROTOCOL.md) · [Exact banks, seeds and source digests](registration.json) · [Synthetic receipt](mechanical.json)

The executable registration SHA-256 is `16e87e03db5c3d819a83f275432ee41cf9a1948bc70310084361de918ff83128`. The runner authenticated the 5,194 eligible demonstration rows and the pinned R2a dependency checkout. Five bounded synthetic checks passed. These included native control parity, a direct comparison with a single summed-loss backward pass, independent sampling, the endpoint checkpoint round trip and JSON readback of all six synthetic cells. Preparation consumed zero scientific simulator transitions. [Native gradient hook](loss.py) · [Driver and closed-ledger readback](runner.py) · [Tests](test_auxiliary.py)

After separate owner release in a protected window, the R6 dispatch from the R6 QA worktree is

```sh
artifacts/r6-preflight/clean-main/.venv/bin/python results/wave2_qa/schedule.py run r2-sac-long
```

The R6 grant must bind the published `football-1v1-rl-r2-wave2` checkout, the R7 registered reservation for `r2-sac-long`, directory `artifacts/wave2-r2-auxiliary`, runner `results/r2_wave2/auxiliary/runner.py` and arguments

```json
["--mode", "execute", "--seal", "16e87e03db5c3d819a83f275432ee41cf9a1948bc70310084361de918ff83128"]
```

This requires the R6 protected-lane job mapping to this wave-two checkout. The published first scheduler version (c2eef9b) predates that mapping. The local R7 hold is a namespace reservation for planning. Both the protected grant and a separate owner release are outstanding. Reserve up to 10,800 s and run the serial foreground worker once. The future readback command from this worktree is

```sh
../football-1v1-rl/.venv/bin/python -IB results/r2_wave2/auxiliary/runner.py \
  --mode readback --seal 16e87e03db5c3d819a83f275432ee41cf9a1948bc70310084361de918ff83128
```
