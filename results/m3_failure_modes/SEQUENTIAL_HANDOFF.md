# Sequential preparation handoff for Coordinator 03

**C1 v2 and C2 are sealed for review. D1 validation stopped.** No new scenario was generated, no simulator was constructed or stepped, no official checkpoint was loaded for inference and no gradient or optimizer update was run. The original scientific checkpoint remains intact. Comparing src, tests, configs and notebooks with 27527610 produced an empty diff. All five v1 sealed members, the original registration, both stopped-receipt copies and raw ledger hashes matched. The C1 pair and summary functions also matched v1 by syntax-tree comparison.

| Phase | Actual synthetic result and evidence | Registration SHA-256 |
|---|---|---|
| C1 v2 | One unittest passed with subtests for a valid receipt, rejection cases, persisted output tampering, collision and cumulative time debit. The previously accepted verifier fixture was reused. [Output](gate_c1_v2/test_output.txt) · [All source hashes](gate_c1_v2/registration.json) | `5b889bced9a2eb9718e84e017dcdcd8e95f0c09c686484c722d6379eb6fba845` |
| C2 | Five tests passed covering native action reconstruction and parity, RNG preservation, coupled innovations, realized motion and persistence edge cases, independent paired uncertainty arithmetic, endpoint and receipt integrity. Current published allocations had zero known foreign intersections, including Mohzak at 7682d3d. Private allocations remain outside coverage. [Output](gate_c2/test_output.txt) · [Allocations](gate_c2/allocation_update.json) · [All source hashes](gate_c2/registration.json) | `daf2c95ee2c3cbe0b408d42560df1133746df52b96cf3108198ead1f3bb81496` |
| D1 | Three tests, two passed and one error. Replay and AUC arithmetic passed. Snapshot and isolation validation stopped on a missing registration file. The file was assembled subsequently. There was no second test invocation. [Traceback](gate_d1/test_output.txt) · [Resources, gaps and smoke proposal](gate_d1/IMPLEMENTATION.md) · [All source hashes](gate_d1/registration.json) | `1827824593021abfd1ea7c1cb87d7aa96897207869308a961a7a43e85794db85` |

Tests used the sibling official checkout's pinned Python 3.11.4 with -IB on gate_c1_v2/test_contract.py, gate_c2/test_synthetic.py and gate_d1/test_synthetic.py respectively. C2 exercised native SB3 distributions with synthetic inputs. The C1/C2 full runner, official endpoint reconstruction, real motion traces, predecessor consumption and wall-clock caps have not been exercised end to end. D1's observer on a real native update, live snapshot reload, paired process barriers, optimizer counters, actual memory use and instrumented throughput remain unverified. All new Python files compiled and all published manifest members matched after packaging.

## Separate decisions

1. **C1.** Review v2 and decide whether to release only the technical reproduction on the original 64 IDs. The proposed additional budget is ≤1,024 encounters and ≤163,840 steps. Original consumption is charged in full. Fresh assessment remains a separate later decision. [Protocol and cumulative ceilings](gate_c1_v2/PROTOCOL.md)
2. **C2.** After independent registration and namespace review, decide whether to release only the 64-ID diagnostic (768 encounters, ≤122,880 transitions, within 1,200 seconds combined). Fresh deployment evaluation requires its own release and an accepted C2 diagnostic receipt. [Executable design](gate_c2/REGISTRATION_STATUS.md)
3. **D1.** Review the stopped test and authorize one synthetic snapshot check against the published manifest if desired. The subsequent mechanical smoke is a separate decision contingent on synthetic acceptance. Six-cell training remains unreleased. [D1 implementation](gate_d1/IMPLEMENTATION.md)

## Publication inventory

The following commits were individually published on research-m3-failure-modes-v1. The final handoff commit adds this file and appends the disposition to the consolidated register and presentation evidence index.

### Record independent acceptance of synthetic verifier

[4673877686b55a6a28ee5f0f85b45889fd5a734c](https://github.com/assortedsphinx6/football-1v1-rl/commit/4673877686b55a6a28ee5f0f85b45889fd5a734c)

```text
M	docs/handoffs/m3_failure_mode_investigation.md
```

### Register the separately budgeted C1 technical reproduction

[d78be95dbe1a8fa8583c146077b1c21555af4bb1](https://github.com/assortedsphinx6/football-1v1-rl/commit/d78be95dbe1a8fa8583c146077b1c21555af4bb1)

```text
A	results/m3_failure_modes/gate_c1_v2/PROTOCOL.md
A	results/m3_failure_modes/gate_c1_v2/contract.py
A	results/m3_failure_modes/gate_c1_v2/registration.json
A	results/m3_failure_modes/gate_c1_v2/run.py
A	results/m3_failure_modes/gate_c1_v2/test_contract.py
A	results/m3_failure_modes/gate_c1_v2/test_output.txt
```

### Seal C2 paired native-deployment runner and synthetic validation

[a63a7a78d9a1fceada4865a5dc4638e81e5c8f62](https://github.com/assortedsphinx6/football-1v1-rl/commit/a63a7a78d9a1fceada4865a5dc4638e81e5c8f62)

```text
M	results/m3_failure_modes/gate_c2/REGISTRATION_STATUS.md
A	results/m3_failure_modes/gate_c2/allocation_update.json
A	results/m3_failure_modes/gate_c2/measures.py
A	results/m3_failure_modes/gate_c2/registration.json
A	results/m3_failure_modes/gate_c2/run.py
A	results/m3_failure_modes/gate_c2/test_output.txt
A	results/m3_failure_modes/gate_c2/test_synthetic.py
```

### Preserve D1 native-update harness and incomplete synthetic validation

[a0cd285166f111b54dd3e94b16de8248230b24a5](https://github.com/assortedsphinx6/football-1v1-rl/commit/a0cd285166f111b54dd3e94b16de8248230b24a5)

```text
A	results/m3_failure_modes/gate_d1/IMPLEMENTATION.md
A	results/m3_failure_modes/gate_d1/analysis_d1.py
A	results/m3_failure_modes/gate_d1/registration.json
A	results/m3_failure_modes/gate_d1/run.py
A	results/m3_failure_modes/gate_d1/runtime.json
A	results/m3_failure_modes/gate_d1/test_output.txt
A	results/m3_failure_modes/gate_d1/test_synthetic.py
A	results/m3_failure_modes/gate_d1/trace_d1.py
```

### Record owner research directions and design dependencies

[610ef9d56c7a999e8c979ef1a7ff4c368a906541](https://github.com/assortedsphinx6/football-1v1-rl/commit/610ef9d56c7a999e8c979ef1a7ff4c368a906541)

```text
M	docs/handoffs/m3_failure_mode_investigation.md
```
