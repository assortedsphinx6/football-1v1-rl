# Auxiliary SAC numerical results

All six policies used identical prefit doses. Rates use the assigned starts as denominator. The five diagnostic snapshots use 64 common starts. The terminal fresh IID and adaptive banks contain 200 and 100 starts per cell.

## Deterministic terminal outcomes

| Seed | Arm | Bank | Assigned | Intercepted | Saved | Missed | Goals | Intercept % | Prevent % | Active defense % | Closing m/s | Wall fraction |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2102540001 | ordinary | fresh | 200 | 45 | 103 | 0 | 52 | 22.50 | 74.00 | 74.00 | 3.47 | 0.002 |
| 2102540001 | ordinary | adaptive | 100 | 16 | 8 | 0 | 76 | 16.00 | 24.00 | 24.00 | 3.50 | 0.000 |
| 2102540001 | auxiliary | fresh | 200 | 50 | 91 | 0 | 59 | 25.00 | 70.50 | 70.50 | 3.55 | 0.000 |
| 2102540001 | auxiliary | adaptive | 100 | 14 | 11 | 0 | 75 | 14.00 | 25.00 | 25.00 | 3.58 | 0.000 |
| 2102540002 | ordinary | fresh | 200 | 19 | 71 | 0 | 110 | 9.50 | 45.00 | 45.00 | 2.70 | 0.000 |
| 2102540002 | ordinary | adaptive | 100 | 4 | 4 | 0 | 92 | 4.00 | 8.00 | 8.00 | 2.66 | 0.000 |
| 2102540002 | auxiliary | fresh | 200 | 33 | 97 | 0 | 70 | 16.50 | 65.00 | 65.00 | 3.02 | 0.000 |
| 2102540002 | auxiliary | adaptive | 100 | 12 | 9 | 0 | 79 | 12.00 | 21.00 | 21.00 | 2.98 | 0.000 |
| 2102540003 | ordinary | fresh | 200 | 47 | 100 | 0 | 53 | 23.50 | 73.50 | 73.50 | 3.35 | 0.000 |
| 2102540003 | ordinary | adaptive | 100 | 16 | 10 | 0 | 74 | 16.00 | 26.00 | 26.00 | 3.51 | 0.000 |
| 2102540003 | auxiliary | fresh | 200 | 36 | 107 | 0 | 57 | 18.00 | 71.50 | 71.50 | 3.30 | 0.002 |
| 2102540003 | auxiliary | adaptive | 100 | 14 | 8 | 0 | 78 | 14.00 | 22.00 | 22.00 | 3.28 | 0.000 |

## Auxiliary minus ordinary, percentage points with conditional 95% intervals

| Bank | Seed | Interception | Prevention | Active defense |
|---|---|---|---|---|
| fresh | 2102540001 | +2.50 [0.00, 5.00] | -3.50 [-10.00, 3.00] | -3.50 [-10.00, 3.00] |
| fresh | 2102540002 | +7.00 [3.50, 10.50] | +20.00 [11.50, 28.50] | +20.00 [11.50, 28.50] |
| fresh | 2102540003 | -5.50 [-9.50, -1.50] | -2.00 [-9.50, 5.00] | -2.00 [-9.50, 5.00] |
| fresh | Equal pair | +1.33 [-0.67, 3.33] | +4.83 [-0.17, 9.83] | +4.83 [-0.17, 9.83] |
| adaptive | 2102540001 | -2.00 [-5.00, 0.00] | +1.00 [-5.00, 7.00] | +1.00 [-5.00, 7.00] |
| adaptive | 2102540002 | +8.00 [3.00, 14.00] | +13.00 [7.00, 20.00] | +13.00 [7.00, 20.00] |
| adaptive | 2102540003 | -2.00 [-7.00, 3.00] | -4.00 [-11.00, 3.00] | -4.00 [-11.00, 3.00] |
| adaptive | Equal pair | +1.33 [-1.00, 3.67] | +3.33 [-0.67, 7.33] | +3.33 [-0.67, 7.33] |

Twenty thousand bootstrap draws keep the six policies together for each physical start. Fresh IID resampling preserves opponent strata. Adaptive resampling uses the common adaptive IDs. The three pairs are fixed.

## Deterministic diagnostics and retention

| Seed | Arm | Online step | Intercepted | Saved | Missed | Goals | Retained from zero | Lost from zero | Outside initial | Retained after an observed loss | Closing m/s | Wall fraction |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2102540001 | ordinary | 0 | 20 | 28 | 0 | 16 | 20 | 0 | 0 | 0 | 3.75 | 0.000 |
| 2102540001 | ordinary | 10240 | 0 | 15 | 0 | 49 | 0 | 20 | 0 | 0 | 0.03 | 0.006 |
| 2102540001 | ordinary | 25600 | 0 | 0 | 0 | 64 | 0 | 20 | 0 | 0 | -0.50 | 0.024 |
| 2102540001 | ordinary | 51200 | 2 | 24 | 0 | 38 | 2 | 18 | 0 | 2 | 1.87 | 0.004 |
| 2102540001 | ordinary | 102400 | 18 | 26 | 0 | 20 | 16 | 4 | 2 | 16 | 3.50 | 0.000 |
| 2102540001 | auxiliary | 0 | 20 | 28 | 0 | 16 | 20 | 0 | 0 | 0 | 3.75 | 0.000 |
| 2102540001 | auxiliary | 10240 | 1 | 11 | 0 | 52 | 1 | 19 | 0 | 0 | -0.23 | 0.295 |
| 2102540001 | auxiliary | 25600 | 19 | 26 | 0 | 19 | 17 | 3 | 2 | 16 | 3.60 | 0.008 |
| 2102540001 | auxiliary | 51200 | 23 | 27 | 0 | 14 | 20 | 0 | 3 | 19 | 3.74 | 0.000 |
| 2102540001 | auxiliary | 102400 | 23 | 24 | 0 | 17 | 20 | 0 | 3 | 19 | 3.63 | 0.000 |
| 2102540002 | ordinary | 0 | 20 | 26 | 0 | 18 | 20 | 0 | 0 | 0 | 3.66 | 0.005 |
| 2102540002 | ordinary | 10240 | 0 | 12 | 0 | 52 | 0 | 20 | 0 | 0 | -0.83 | 0.340 |
| 2102540002 | ordinary | 25600 | 4 | 21 | 0 | 39 | 4 | 16 | 0 | 4 | 2.73 | 0.000 |
| 2102540002 | ordinary | 51200 | 0 | 25 | 0 | 39 | 0 | 20 | 0 | 0 | 0.24 | 0.217 |
| 2102540002 | ordinary | 102400 | 6 | 14 | 0 | 44 | 4 | 16 | 2 | 4 | 2.58 | 0.000 |
| 2102540002 | auxiliary | 0 | 20 | 26 | 0 | 18 | 20 | 0 | 0 | 0 | 3.66 | 0.005 |
| 2102540002 | auxiliary | 10240 | 1 | 10 | 0 | 53 | 0 | 20 | 1 | 0 | 1.01 | 0.254 |
| 2102540002 | auxiliary | 25600 | 5 | 19 | 0 | 40 | 4 | 16 | 1 | 4 | 3.11 | 0.000 |
| 2102540002 | auxiliary | 51200 | 5 | 19 | 0 | 40 | 4 | 16 | 1 | 4 | 2.22 | 0.064 |
| 2102540002 | auxiliary | 102400 | 8 | 27 | 0 | 29 | 6 | 14 | 2 | 6 | 2.71 | 0.000 |
| 2102540003 | ordinary | 0 | 19 | 24 | 0 | 21 | 19 | 0 | 0 | 0 | 3.72 | 0.002 |
| 2102540003 | ordinary | 10240 | 0 | 4 | 0 | 60 | 0 | 19 | 0 | 0 | -0.79 | 0.487 |
| 2102540003 | ordinary | 25600 | 0 | 18 | 0 | 46 | 0 | 19 | 0 | 0 | 0.84 | 0.010 |
| 2102540003 | ordinary | 51200 | 13 | 25 | 0 | 26 | 13 | 6 | 0 | 13 | 3.26 | 0.003 |
| 2102540003 | ordinary | 102400 | 20 | 27 | 0 | 17 | 16 | 3 | 4 | 16 | 3.33 | 0.005 |
| 2102540003 | auxiliary | 0 | 19 | 24 | 0 | 21 | 19 | 0 | 0 | 0 | 3.72 | 0.002 |
| 2102540003 | auxiliary | 10240 | 0 | 4 | 0 | 60 | 0 | 19 | 0 | 0 | -0.81 | 0.254 |
| 2102540003 | auxiliary | 25600 | 15 | 32 | 0 | 17 | 12 | 7 | 3 | 12 | 3.34 | 0.011 |
| 2102540003 | auxiliary | 51200 | 23 | 28 | 0 | 13 | 19 | 0 | 4 | 19 | 3.76 | 0.000 |
| 2102540003 | auxiliary | 102400 | 15 | 29 | 0 | 20 | 13 | 6 | 2 | 13 | 3.36 | 0.002 |

## Stochastic online training outcomes and timing

| Seed | Arm | Completed episodes incl. warm-up | Unfinished steps | First training interception step | Entirely post-warmup episodes | Intercepted | Saved | Missed | Goals | Intercept % | Prevent % | Prefit s | Online s | Eval and snapshot s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2102540001 | ordinary | 2397 | 1 | 41491 | 2383 | 86 | 801 | 0 | 1496 | 3.61 | 37.22 | 1.34 | 528.33 | 6.02 |
| 2102540001 | auxiliary | 2501 | 10 | 27099 | 2487 | 254 | 980 | 0 | 1253 | 10.21 | 49.62 | 1.25 | 542.37 | 5.56 |
| 2102540002 | ordinary | 2347 | 39 | 49087 | 2337 | 11 | 870 | 0 | 1456 | 0.47 | 37.70 | 1.36 | 514.42 | 6.81 |
| 2102540002 | auxiliary | 2370 | 0 | 27372 | 2360 | 61 | 831 | 0 | 1468 | 2.58 | 37.80 | 1.51 | 539.42 | 5.76 |
| 2102540003 | ordinary | 2433 | 0 | 40339 | 2419 | 187 | 830 | 0 | 1402 | 7.73 | 42.04 | 1.36 | 469.67 | 6.43 |
| 2102540003 | auxiliary | 2446 | 6 | 27343 | 2432 | 200 | 855 | 0 | 1377 | 8.22 | 43.38 | 2.38 | 611.05 | 6.15 |

Every episode in the four-column outcome decomposition began after the 512 uniform warm-up transitions. The native stochastic policy and its replay changed during collection. The first-discovery step covers all training, including warm-up. Warm-up and split-boundary decompositions are retained in readback.json. This study did not allocate stochastic deployment on the terminal banks.

## Optimizer and cumulative data exposure

| Seed | Arm | Step | Updates per native optimizer | Replay rows | Auxiliary batches | Auxiliary rows | Cumulative unweighted MSE | Contact terminals | Distinct sampled | Terminal-row draws | Temperature |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2102540001 | ordinary | 0 | 0 | 0 | 0 | 0 | — | 0 | 0 | 0 | 1.000000 |
| 2102540001 | ordinary | 10240 | 9728 | 622592 | 0 | 0 | — | 0 | 0 | 0 | 0.053372 |
| 2102540001 | ordinary | 25600 | 25088 | 1605632 | 0 | 0 | — | 0 | 0 | 0 | 0.000726 |
| 2102540001 | ordinary | 51200 | 50688 | 3244032 | 0 | 0 | — | 5 | 3 | 23 | 0.000430 |
| 2102540001 | ordinary | 102400 | 101888 | 6520832 | 0 | 0 | — | 86 | 82 | 1218 | 0.000980 |
| 2102540001 | auxiliary | 0 | 0 | 0 | 0 | 0 | — | 0 | 0 | 0 | 1.000000 |
| 2102540001 | auxiliary | 10240 | 9728 | 622592 | 9728 | 1245184 | 0.08152 | 0 | 0 | 0 | 0.053493 |
| 2102540001 | auxiliary | 25600 | 25088 | 1605632 | 25088 | 3211264 | 0.04993 | 0 | 0 | 0 | 0.000641 |
| 2102540001 | auxiliary | 51200 | 50688 | 3244032 | 50688 | 6488064 | 0.03011 | 68 | 64 | 1204 | 0.000874 |
| 2102540001 | auxiliary | 102400 | 101888 | 6520832 | 101888 | 13041664 | 0.02170 | 254 | 250 | 8048 | 0.001300 |
| 2102540002 | ordinary | 0 | 0 | 0 | 0 | 0 | — | 0 | 0 | 0 | 1.000000 |
| 2102540002 | ordinary | 10240 | 9728 | 622592 | 0 | 0 | — | 0 | 0 | 0 | 0.053764 |
| 2102540002 | ordinary | 25600 | 25088 | 1605632 | 0 | 0 | — | 0 | 0 | 0 | 0.000780 |
| 2102540002 | ordinary | 51200 | 50688 | 3244032 | 0 | 0 | — | 1 | 1 | 4 | 0.000440 |
| 2102540002 | ordinary | 102400 | 101888 | 6520832 | 0 | 0 | — | 11 | 9 | 89 | 0.000619 |
| 2102540002 | auxiliary | 0 | 0 | 0 | 0 | 0 | — | 0 | 0 | 0 | 1.000000 |
| 2102540002 | auxiliary | 10240 | 9728 | 622592 | 9728 | 1245184 | 0.08019 | 0 | 0 | 0 | 0.053771 |
| 2102540002 | auxiliary | 25600 | 25088 | 1605632 | 25088 | 3211264 | 0.04714 | 0 | 0 | 0 | 0.000626 |
| 2102540002 | auxiliary | 51200 | 50688 | 3244032 | 50688 | 6488064 | 0.02755 | 5 | 4 | 65 | 0.000454 |
| 2102540002 | auxiliary | 102400 | 101888 | 6520832 | 101888 | 13041664 | 0.01799 | 61 | 56 | 1055 | 0.000485 |
| 2102540003 | ordinary | 0 | 0 | 0 | 0 | 0 | — | 0 | 0 | 0 | 1.000000 |
| 2102540003 | ordinary | 10240 | 9728 | 622592 | 0 | 0 | — | 0 | 0 | 0 | 0.053725 |
| 2102540003 | ordinary | 25600 | 25088 | 1605632 | 0 | 0 | — | 0 | 0 | 0 | 0.000629 |
| 2102540003 | ordinary | 51200 | 50688 | 3244032 | 0 | 0 | — | 8 | 8 | 47 | 0.000696 |
| 2102540003 | ordinary | 102400 | 101888 | 6520832 | 0 | 0 | — | 187 | 181 | 3505 | 0.001769 |
| 2102540003 | auxiliary | 0 | 0 | 0 | 0 | 0 | — | 0 | 0 | 0 | 1.000000 |
| 2102540003 | auxiliary | 10240 | 9728 | 622592 | 9728 | 1245184 | 0.10443 | 0 | 0 | 0 | 0.053766 |
| 2102540003 | auxiliary | 25600 | 25088 | 1605632 | 25088 | 3211264 | 0.06377 | 0 | 0 | 0 | 0.000623 |
| 2102540003 | auxiliary | 51200 | 50688 | 3244032 | 50688 | 6488064 | 0.03739 | 70 | 66 | 1151 | 0.000818 |
| 2102540003 | auxiliary | 102400 | 101888 | 6520832 | 101888 | 13041664 | 0.02525 | 200 | 197 | 7026 | 0.001005 |

## Sampled gradient norms

| Seed | Arm | Step | Samples per optimizer | Mean actor L2 | Mean critic L2 | Mean temperature L2 | Maximum actor L2 |
|---|---|---|---|---|---|---|---|
| 2102540001 | ordinary | 0 | 0 | — | — | — | — |
| 2102540001 | ordinary | 10240 | 76 | 0.19405 | 1.63221 | 3.33525 | 1.47987 |
| 2102540001 | ordinary | 25600 | 196 | 0.08914 | 0.80986 | 2.89593 | 1.47987 |
| 2102540001 | ordinary | 51200 | 396 | 0.05223 | 0.50867 | 1.69352 | 1.47987 |
| 2102540001 | ordinary | 102400 | 796 | 0.03842 | 0.46603 | 0.99815 | 1.47987 |
| 2102540001 | auxiliary | 0 | 0 | — | — | — | — |
| 2102540001 | auxiliary | 10240 | 76 | 0.21620 | 1.57004 | 3.31554 | 1.47696 |
| 2102540001 | auxiliary | 25600 | 196 | 0.10914 | 0.76710 | 2.93106 | 1.47696 |
| 2102540001 | auxiliary | 51200 | 396 | 0.07444 | 0.48941 | 1.60898 | 1.47696 |
| 2102540001 | auxiliary | 102400 | 796 | 0.07030 | 0.45134 | 0.92644 | 1.47696 |
| 2102540002 | ordinary | 0 | 0 | — | — | — | — |
| 2102540002 | ordinary | 10240 | 76 | 0.22831 | 1.32778 | 3.31078 | 1.03066 |
| 2102540002 | ordinary | 25600 | 196 | 0.10168 | 0.64273 | 2.75973 | 1.03066 |
| 2102540002 | ordinary | 51200 | 396 | 0.06234 | 0.43171 | 1.57658 | 1.03066 |
| 2102540002 | ordinary | 102400 | 796 | 0.04727 | 0.39427 | 0.98151 | 1.03066 |
| 2102540002 | auxiliary | 0 | 0 | — | — | — | — |
| 2102540002 | auxiliary | 10240 | 76 | 0.23876 | 1.57160 | 3.30661 | 0.97287 |
| 2102540002 | auxiliary | 25600 | 196 | 0.12104 | 0.72635 | 2.98289 | 0.97287 |
| 2102540002 | auxiliary | 51200 | 396 | 0.07747 | 0.46217 | 1.68428 | 0.97287 |
| 2102540002 | auxiliary | 102400 | 796 | 0.06406 | 0.42341 | 0.97763 | 0.97287 |
| 2102540003 | ordinary | 0 | 0 | — | — | — | — |
| 2102540003 | ordinary | 10240 | 76 | 0.28333 | 1.30934 | 3.30571 | 1.72414 |
| 2102540003 | ordinary | 25600 | 196 | 0.12526 | 0.61532 | 2.93633 | 1.72414 |
| 2102540003 | ordinary | 51200 | 396 | 0.07053 | 0.37152 | 1.70213 | 1.72414 |
| 2102540003 | ordinary | 102400 | 796 | 0.04816 | 0.31563 | 0.99169 | 1.72414 |
| 2102540003 | auxiliary | 0 | 0 | — | — | — | — |
| 2102540003 | auxiliary | 10240 | 76 | 0.29385 | 1.55417 | 3.28670 | 1.70264 |
| 2102540003 | auxiliary | 25600 | 196 | 0.14030 | 0.70942 | 2.86723 | 1.70264 |
| 2102540003 | auxiliary | 51200 | 396 | 0.08763 | 0.42592 | 1.62537 | 1.70264 |
| 2102540003 | auxiliary | 102400 | 796 | 0.07318 | 0.37409 | 0.93447 | 1.70264 |

Gradients were measured every 128 native updates. Adam received the summed gradient of both treated actor losses. The monitor measured its norm. The cumulative auxiliary draw identity and MSE at each checkpoint are retained. Separate auxiliary-only gradient norms and angles were not recorded.

## Terminal model custody

| Seed | Arm | Actor snapshot SHA-256 | Native endpoint SHA-256 |
|---|---|---|---|
| 2102540001 | ordinary | 95b331aefae29641b72e8990b3eda22c9963ef61e7210662a423a21e6ab5a767 | 052dd4e7b9ae57eb99e700a40c1c98f3350ae9316dd60915cfc3c8ab5d53ca89 |
| 2102540001 | auxiliary | 59a42ea75418962f5608303773a378fa75647f5c8162907a4809c8ea60c44363 | 93a0debd6175732323dbbb340dfa48669677bb1cce795b099e3d5b8028c1ab75 |
| 2102540002 | ordinary | debbcc63ebf188aaf95d8a8da6e7a696e39cfc24d54d5a15833d60656b6783d8 | 1bea9778eee4b656faff59a27f75caccb7bc2d8baa5412d0c70e8d907d85782c |
| 2102540002 | auxiliary | 6cd2687dcf2669ab340d09e938cce9ef42f1ab8ef296b54bfe12247916dc3650 | 30f2d415788e4701d659229beabcaa5cf684b6379187df90944157bf16f8648d |
| 2102540003 | ordinary | bb5e2ed037c0d89c50a9bf253e5085c6a3397926f6a4c0dd6ff6aa2934a05ab8 | 4da3d7f1175dd379f97163a4004a3958e94e87f446144f3a04097a88c89a2ca4 |
| 2102540003 | auxiliary | 83e151652b20c8c7898fe168e57cea2b19077e298307bccb860f540bb19c73a7 | eab7c8a2484987b6e12731461945c87c42b137a9fbc6001be3f3b613a4e57e41 |
