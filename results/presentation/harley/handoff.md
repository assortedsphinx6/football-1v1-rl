# Harley handoff: introductory assets and offline readiness

**Branch (intended):** `presentation-harley-assets` · **Directory:** `results/presentation/harley/` · **Prepared:** December 5, 2026
**Status:** delivered for Coordinator 02 review. **Not pushed**; see "Blockers". Not the final presentation: Coordinator 02 assembles results and narrative.

## Asset index

| File | What it is | Editable? |
|---|---|---|
| `intro_slides.pptx` | 4 slides, 16:9, about 2.5 min with speaker notes: (1) motivation and reference, (2) environment, (3) observation/action/reward, (4) experimental design and opponent split | Yes. Native PowerPoint shapes, text and table; no images |
| `pitch.svg` | Encounter geometry with every modeling setting, legend and caveat | Yes (plain SVG; Inkscape, Illustrator or PowerPoint "Convert to shape") |
| `policy_interface.svg` | Observation → policy → bounded actuator → environment loop; reward and partial observability | Yes |
| `opponents.svg` | Direct, dribbling and held-out adaptive attackers, with exact formulas and illustrative paths | Yes |
| `*_preview.png` | PNG renders of the three SVGs | Previews only |
| `reference_comparison.md` | Reference / ours / why it matters table, with [authors] vs [reproduced] labels | Markdown |
| `replay_inventory.md` | Existing recorded trajectory evidence (goal, save, interception), with recorded vs illustrative distinction | Markdown |
| `references.md` | 17 sources, with use and verification status | Markdown |
| `offline_readiness.md` | M4 package: interface map, action semantics, dataset schema and allocation, BC/IQL equations and pseudocode, fixtures, acceptance and go/no-go checklist, interpretation | Markdown |
| `offline_fixtures.json` | 14 hand-computable fixtures with expected values | JSON |

## Sources used

Everything was read from text you pasted from `main`; I had no direct GitHub access. This covers:
- `PROJECT_SCOPE.md` v3.1, `AGENTS.md`, `TODO.md` (Dec 4), `README.md`, `docs/REPLICATION_AUDIT.md`;
- `src/football_rl/config.py`, `env.py`, `evaluation.py`, `opponents.py`, `reference.py`, `offline_data.py`, `offline_collect.py`, `offline_learning.py`;
- `configs/m4_offline.json`;
- `results/m4_dataset/verification.md` and `coverage.csv`;
- 10 test modules.

**Not read:**
- `docs/RESEARCH_NOTES.md`, `training.py`, `ppo_actions.py`, `geometry.py`, `render.py`;
- the notebooks;
- `results/m3_*`, `m4_final` and the `m4_preflight` receipts (I read `verify.py` only).
- `m4_fits`, except the BC seed 0 `run.json`.

**Base deviation.** The handoff pins assets to `a9b3bf9`. The offline package necessarily describes the later accepted M4 code (frozen checkpoint `2752761`). The environment and attacker content is unchanged between them: the pitch matches `config.py` and the opponent formulas match `opponents.py`.

## Checks completed

- **Rendered and inspected.** All 4 slides were converted to PDF and viewed; overlaps and clipping were fixed. All 3 SVGs were parsed as XML, rasterized and inspected. `validate.py` passes the PPTX.
- **Numbers in the slides and SVGs** were cross-checked against `config.py` (PitchConfig defaults) and `opponents.py`:
  - steering ranges A ∈ [0.35, 0.75] rad, f ∈ [0.45, 0.85] Hz;
  - five adaptive aims, linspace(−3.4, 3.4, 5);
  - bank ranges and parity.
- **Adaptive illustration.** Uses the clearance rule copied from `adaptive_target`: ball (15.1, 1.0), keeper (22.0, 1.4) → aim −3.4 m (clearances 3.17, 2.20, 1.09, 0.09 and 1.24 m).
- **Dribbling path.** Evaluates `Steering.velocity` with illustrative A = 0.6 rad, f = 0.65 Hz, φ = 0.8 rad at 4.5 m/s, attacker kinematics only. It is labeled as an illustration, not a recorded encounter.
- **Offline fixtures F1–F12 and F14** were reproduced by running the pure functions copied verbatim from `offline_learning.py` (PyTorch 2.15, not the pinned 2.9.1).
- **Allocation, outcome counts and the 60,000 Adam step total** were reconciled against `configs/m4_offline.json`, `coverage.csv` and README.
- **No simulator, training, dataset generation or reserved-bank access** in this task.

## Assumptions and limitations

- Slides contain **no results**, by design. Development and official numbers belong to Coordinator 02's results section. The only performance figures quoted anywhere are in `offline_readiness.md` §3.3 and §8: dataset behavior rates (development data) and README's accepted M4 means, each labeled.
- Illustrative paths are not recorded trajectories (see `replay_inventory.md` for recorded options).
- Physical values are owner-approved modeling settings; only the 7.32 m goal width is official. Mohzak owns calibration visuals and the StatsBomb/Metrica attribution.
- `references.md` marks 11 entries "Standard, unchecked". Verify them before submission.
- Reference report and slide links come from the audit; their public visibility is unverified.

## Suggested slide notes

The notes are in the PPTX and total about 2 min 40 s. Slide 4 ends with "[next speaker]"; insert the name.

## Blockers

- **No GitHub access from this session:** the clone failed and `add_repo` requires a linked GitHub account. Files were not committed or pushed. To publish:

```sh
git switch presentation-harley-assets   # or create from a9b3bf9 per the handoff, then rebase onto current main if Coordinator 02 prefers
mkdir -p results/presentation/harley
# copy the files from this package into that directory
git add results/presentation/harley/
git diff --cached --stat
git commit -m 'Prepare editable reference and environment presentation assets'
git push -u origin presentation-harley-assets
git ls-remote origin refs/heads/presentation-harley-assets
```

## Proposed TODO updates (for the owner; TODO.md was not edited)

- Team, presentation and final delivery: "Harley introductory presentation assets delivered (branch SHA …) — pending Coordinator 02 review."
- M4 checklist (TODO still shows unchecked boxes despite acceptance): "Verify zero environment interaction during offline optimization" can cite `results/m4_preflight/verify.py synthetic` and its `synthetic.json` receipt (env/gym traps, zero calls), plus the unchanged dataset hashes in each official `run.json`.
- Calibration/attribution: references.md lists open citation checks; coordinate the logo and terms with Mohzak.

## Next gate

Coordinator 02 review of the slides, SVGs and offline package, then integration into the final deck.
