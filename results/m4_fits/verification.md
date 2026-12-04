# Six fixed-endpoint offline fits

All six runs used the accepted C1 dataset at commit `5d0e5f786612f6cb0415519f08b353c343c64400` and configuration m4-mixed-paired-v1. The existing dataset verifier reproduced the accepted coverage CSV before fitting. All original payloads matched the published copies, all 11 dependency pins matched, and pip check passed. See [C1 verification](../m4_dataset/verification.md) and [config](../../configs/m4_offline.json).

The harness ran the accepted authorized CLI serially with one CPU Torch thread, in BC/IQL pairs for seeds 0, 1 and 2. Interaction traps covered environment construction, reset, step, scenarios, Gym factories, collection, rollout, evaluation and online training. The six receipts record zero attempted calls. The accepted update function checked every optimization loss, gradient and updated parameter for finiteness. Per-update gradients were ephemeral. The verifier independently checks finite saved states and diagnostic records, init tensors, expected training-only streams, Adam counters and predictions over every stored observation.

Each run consumed 5,000 minibatches and 640,000 row uses. Total Adam steps were 15,000 BC actor and 15,000 each IQL actor, value and joint critics. The checkpoint bytes below are included unchanged. Original run directories are under `artifacts/m4-mixed-paired-v1/official-fits-01/`. Read-only verification command: `.venv/bin/python results/m4_fits/verify.py`.

| Run | Optimization s | Whole fit s | Bytes | Checkpoint SHA-256 |
|---|---:|---:|---:|---|
| [bc-s0](bc-s0/checkpoint.pt) | 7.618 | 10.353 | 28047 | `4d74d85b15f886f6e480cda068697109adf0a47e32753be16b57a7c3a0fa9fd5` |
| [iql-s0](iql-s0/checkpoint.pt) | 18.548 | 19.833 | 284639 | `0a87ce62d523b7c83599e2a8958d793ea8d19f9371aaa36a8048a097f5b0603c` |
| [bc-s1](bc-s1/checkpoint.pt) | 8.102 | 9.115 | 28047 | `c1d492c6ad6d9512c9eb3fc2922d909fd2d8107e977ce8f3ac48fe3e0f061e4e` |
| [iql-s1](iql-s1/checkpoint.pt) | 18.222 | 19.400 | 284639 | `6f562ff5668feeb57f44d9091307e623fdad44cb3441182cda6693dce1d975aa` |
| [bc-s2](bc-s2/checkpoint.pt) | 7.425 | 8.285 | 28047 | `464050303a9789231554492e1e25506fd199bbe049f3d5d69b65956816903882` |
| [iql-s2](iql-s2/checkpoint.pt) | 18.545 | 19.720 | 284639 | `c80f6e68cdc6e61fb21d2114ff77aa2067bff5e2d518e172c71ae2ff1a01c01a` |

## Offline diagnostics

Three-seed arithmetic means below. SD is the sample standard deviation across initializations on this one dataset. The full CSV includes every scheduled update, partition and nonempty behavior/phase cell. Quantile columns indexed 0–4 denote minimum, quartiles and maximum. Scale columns 0/1 denote x/y.

| Method | Update | Split | NLL ± SD | RMSE ± SD | Scale x/y | Saturation | Value / critic loss | Weight median / Q75 / max | Cap fraction | ESS / fraction |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bc | 0 | train | 3.949 ± 0.170 | 0.638 ± 0.012 | 0.300/0.300 | 0.0000 | — | — | — | — |
| bc | 0 | validation | 3.997 ± 0.112 | 0.641 ± 0.008 | 0.300/0.300 | 0.0000 | — | — | — | — |
| bc | 5000 | train | 0.640 ± 0.029 | 0.336 ± 0.006 | 0.370/0.305 | 0.0304 | — | — | — | — |
| bc | 5000 | validation | 0.680 ± 0.028 | 0.342 ± 0.006 | 0.370/0.305 | 0.0286 | — | — | — | — |
| iql | 0 | train | 3.949 ± 0.170 | 0.638 ± 0.012 | 0.300/0.300 | 0.0000 | 0.01624 / 0.1045 | 1.356 / 1.427 / 1.63 | 0.00000 | 9180.6 / 0.993 |
| iql | 0 | validation | 3.997 ± 0.112 | 0.641 ± 0.008 | 0.300/0.300 | 0.0000 | 0.01688 / 0.1086 | 1.373 / 1.448 / 1.66 | 0.00000 | 2171.7 / 0.993 |
| iql | 5000 | train | 0.655 ± 0.038 | 0.339 ± 0.008 | 0.369/0.302 | 0.0316 | 0.0005044 / 0.02166 | 0.981 / 1.009 / 2.40 | 0.00000 | 9138.1 / 0.988 |
| iql | 5000 | validation | 0.703 ± 0.044 | 0.346 ± 0.009 | 0.369/0.302 | 0.0325 | 0.0008848 / 0.02235 | 0.979 / 1.018 / 2.77 | 0.00000 | 2143.2 / 0.980 |

Endpoint validation action RMSE by behavior and observed phase, averaged over seeds:

| Behavior/phase | BC | IQL |
|---|---:|---:|
| angle/phase0 | 0.244 | 0.251 |
| angle/phase1 | 0.518 | 0.513 |
| greedy/phase0 | 0.116 | 0.109 |
| greedy/phase1 | 0.276 | 0.346 |
| random/phase0 | 0.609 | 0.606 |
| random/phase1 | 0.609 | 0.614 |
| rush/phase0 | 0.141 | 0.136 |
| rush/phase1 | 0.448 | 0.510 |

NLL measures fit to the recorded action distribution. RMSE measures error of the clipped deterministic location. ESS describes concentration of IQL actor weights within each diagnostic group. These measurements do not establish goal prevention or policy ranking. GO for separately authorized fixed-set evaluation following review. No simulator interaction or checkpoint selection occurred.

IQL endpoint validation diagnostics by seed. Ranges span rows within the fixed validation partition.

| Seed | Target Q min/max | V min/max | Advantage min / median / max | Actor loss |
|---|---:|---:|---:|---:|
| 0 | -1.243/0.951 | -1.245/0.927 | -0.529/-0.001/0.307 | 0.604 |
| 1 | -1.230/0.959 | -1.149/0.983 | -0.638/-0.017/0.316 | 0.678 |
| 2 | -1.387/0.995 | -1.321/0.965 | -0.487/-0.003/0.390 | 0.668 |
