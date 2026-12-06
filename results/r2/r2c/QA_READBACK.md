# R2c hardware disposition after the R6 pilot

**R2c remains design-only.** One AC-powered Apple M1 was confirmed available after R2a exited. R6 recorded eight CPU cores, 16 GiB unified RAM, Torch 2.9.1, NumPy 2.2.6/Accelerate, one numerical thread, native MPS available and CUDA unavailable. At entry the host reported 3,891,970,048 bytes of available RAM, 44,243,841,024 bytes of free disk and zero competing workers. The CPU and integrated GPU share one physical slot. [QA inventory and device allocation](https://github.com/assortedsphinx6/football-1v1-rl/blob/2832fedd0d463de0966d6128214d4d3b21806593/results/r6_compute/HANDOFF.md)

The native R6 invocation at source `2832fedd0d463de0966d6128214d4d3b21806593` stopped after 35.330 seconds. Its CPU worker queried disk usage at the future PPO cell directory before that directory existed. The failure preceded the cell's first learner construction, environment reset or training transition. The sequential MPS slot never started. Fresh R6 training and evaluation throughput are therefore unavailable for both backends. The source and R6 stop and worker-log hashes identify this failure. [Sealed worker](https://github.com/assortedsphinx6/football-1v1-rl/blob/2832fedd0d463de0966d6128214d4d3b21806593/results/r6_compute/pilot.py)

| R6 artifact | SHA-256 |
|---|---|
| Entry | `ea06a09aac5977b043363b4a54ae14901564080e2d8dd6db3ed9d76f814346e2` |
| CPU hardware | `1c958d7fa8bf221f452b03e7920a87cd011241851afbd69e3d25019c9855c11f` |
| CPU worker log | `80aa330dbe8c5e136343a6db594cf9127792c68ee8b8754b7377dd1b99ba6962` |
| Stopped receipt | `79d359d2ed00d8060bc1f97e9abc5e88006a382af8783ff9557425d0b44ebbd4` |

R2a supplies an additional **measured instrumented SAC CPU rate**. Its three ordinary arms used 307,200 online transitions in 1,658.390 s of recorded online work, or **185.240 transitions/s**. They used demonstration initialization and the R2a monitoring hooks. Extrapolating this rate to four 409,600-step SAC cells and using the historical M3 PPO rate gives 9,557.88 seconds of serial training, plus evaluation, readback, startup and queue time. The M3-trained rates and alternative planning projections remain in the original design. The comparison does not establish R2c end-to-end throughput or a second device slot. At 15:45 CST on December 6 roughly 23 h 15 min remained before the course deadline. Availability, resource rechecks and a separate owner decision still govern any R2c execution. [R2a cell clocks](../empirical/training.csv) · [R2c design](DESIGN.md)
