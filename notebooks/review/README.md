# M3 notebook review

The official chapters reproduce the development experiment and independent evaluation from committed evidence. The archived M2 walkthrough retains its original cells and saved outputs. Its historical execution cells are outside the official notebook workflow.

| Notebook | Markdown / code cells | Fresh-kernel execution time |
|---|---:|---:|
| [02 · Online learning](../02_online_learning.ipynb) | 8 / 6 | 2.286 s |
| [03 · Independent evaluation](../03_evaluation.ipynb) | 9 / 7 | 2.047 s |

## Reproduction and checks

Use the repository Python 3.11 environment. Run these commands from the repository root to create independent executed copies under a fresh temporary directory.

```sh
review_dir=$(mktemp -d)
mkdir -p "$review_dir/notebooks" "$review_dir/results"
cp notebooks/02_online_learning.ipynb notebooks/03_evaluation.ipynb "$review_dir/notebooks/"
cp -R results/m3_official results/m3_final "$review_dir/results/"
export MPLCONFIGDIR="$review_dir/mpl"
export PATH="$PWD/.venv/bin:$PATH"
for name in 02_online_learning 03_evaluation; do
  .venv/bin/python -m nbconvert --execute --to notebook --inplace "$review_dir/notebooks/$name.ipynb"
  .venv/bin/python -m nbconvert --to html --no-input "$review_dir/notebooks/$name.ipynb"
done
```

For the published execution, the local command was `.venv/bin/python artifacts/notebook-review-m3/execute.py` with the project venv first in PATH and the local Matplotlib cache set. The driver ran nbclient with a fresh python3 kernel per chapter, the temporary notebooks directory as kernel cwd, and only the two results directories beside it. It exported the resulting notebooks through nbconvert, extracted their displayed PNG bytes and recorded the times above. Initial kernel startup needed local loopback permission. No checkpoint binaries, simulator imports, training, development evaluation or reserved evaluation were used. The timings include kernel startup and exclude rendering.

The code authenticates configuration and set digests, all six run manifests, their decompressed ledgers and the decompressed final ledger. Development curves reproduce all 66 overall summaries for the displayed metrics. Six integrated AUCs agree with the archived endpoint table. Recorded optimizer counters, clocks and throughput are reported separately. All 44 final summaries and all 132 paired-scenario contrasts reconcile to the reviewed evidence. Supplementary differences subtract percentages across separate banks; across-seed dispersion uses sample SD.

Both executed HTML documents were rendered with headless Chrome. All six online-learning pages, eight evaluation pages and five figure images were visually inspected. Settings were reformatted into narrow tables, and long final-outcome headers were shortened. The figures use a common percentage scale; repeated-policy comparisons retain the same ordering. PDF pagination occasionally separates a heading from a table. HTML and the standalone PNGs provide continuous views.

## Figures

**Development across the full interaction budget.** Line styles distinguish the three seeds; the thick line is their mean.

![Development learning curves](02-figure-1.png)

**Fixed endpoint.** All six seed values are shown at 204,800 transitions.

![Development endpoints](02-figure-2.png)

**Primary generalization comparison.** Each line joins the aggregate IID and held-out prevention rates of one frozen policy.

![IID and adaptive prevention](03-figure-1.png)

**How encounters ended.** Each bar covers all encounters in its bank. The independent ledger contains zero misses and zero technical truncations.

![Final outcome decomposition](03-figure-2.png)

**Supplementary comparison.** The straight-approach banks have different IDs. The lines connect policy-level prevention percentages.

![Direct and adaptive prevention](03-figure-3.png)
