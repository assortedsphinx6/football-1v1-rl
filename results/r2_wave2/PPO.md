# Demonstration-initialized transformed B3 PPO

Three prospective paired B3 initializations compare ordinary transformed PPO to fitting its deterministic actor mean on the frozen 5,194 eligible M4 training rows (3,483 greedy and 1,711 Rush). Each treatment actor receives 2,000 separate Adam minibatches of 128 draws, uniformly with replacement at learning rate .0003. Minimize two-component MSE between tanh of the Gaussian mean and the submitted Box demonstration action. Log standard deviation, value MLP, value head, native Adam and online RNG remain isolated during prefit. Pair initialization and postfit online seeds are distinct. Each pair uses the same native-policy sampling and minibatch permutation seeds, and a shared physical-reset ID sequence. Trajectories can diverge because the actors differ. [Fixed inputs, stream assignments and limits](ppo_plan.json)

The frozen M3 recipe uses transformed trajectory preimages, 2,048 steps per rollout, 10 native PPO epochs, 256 rows per minibatch, .05 surrogate clip, target KL .03, GAE .95, and γ .99. Native early KL stopping remains active. Each arm of each pair receives 40,960 transitions, 20 rollouts, nominally 1,600 native Adam steps and 409,600 native row uses. The runner reads actual Adam counters and SB3 epoch counters. The physical train interval is sampled with replacement, with parity determining the direct/dribbling opponent. The 64-start common deterministic diagnostic bank is measured after 0, 2,048, 10,240, 20,480 and 40,960 online transitions. Endpoint assessment comprises 200 fresh mixed and 100 adaptive starts per cell. All 30 checkpoint archives include policy and native optimizer state. The proposed screen uses the equal-pair fresh IID interception gain of ≥5 pp, positive effects in ≥2 pairs, and mean prevention difference ≥0 pp. Fresh IID bootstrap resamples whole starts within parity; adaptive resamples whole starts. The same physical bootstrap sample spans all arms and seeds. Report all three seed effects and 20,000-draw percentile intervals conditional on this panel. The experiment compares a hybrid with additional supervision to a purely online control.

Use the registered outer supervisor for execution. The PPO module has no executable empirical default. It creates its exclusive output directory, emits per-cell raw training and assessment ledgers and verifies counters, bank membership, paired initials and checkpoint digests before writing `complete.json`. File and outcome integrity can also be checked offline from the archived scientific directory. From the research root, using a path to the unpacked evidence:

```sh
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    ../football-1v1-rl/.venv/bin/python -IB - /path/to/ppo-outputs <<'PY'
import json, pathlib, sys
p = pathlib.Path('results/r2_wave2').resolve()
sys.path.insert(0, str(p))
import ppo
d = pathlib.Path(sys.argv[1])
computed = ppo.reconcile(d, ppo.read(p/'ppo_plan.json'))
assert computed == ppo.read(d/'complete.json')
print(json.dumps({'totals': computed['totals'], 'effects': computed['effects']}, indent=2))
PY
```

Four mechanical tests passed. They used synthetic tensors, nominal SB3 model initialization, frozen dataset identity checks and fabricated outcome ledgers. The mathematical density fixture evaluated saved preimages including near-saturation, and the readback fixture rejected a changed checkpoint. [Mechanical receipt](ppo_mechanical.json)
