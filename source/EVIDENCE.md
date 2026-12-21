# Actual development verification (CPU)
Prior Windows CUDA run: PackNet 4/24 = 16.7% actual closed-loop success. The new
diagnostic is NOT the same three-seed experiment; the comparisons below must
not be portrayed as an independent statistical superiority test.

A one-seed CPU diagnostic (seed 21, 1,200 updates per task, fixed representative
hyperparameters, original 4 training episodes/task) compared the same frozen
networks on 8 final validation simulations per method. It used previous-force
jitter and revised error scaling, without optional reference probes.

| Method | Direct validation passes | Hybrid validation passes | Hybrid held-out test passes | Hybrid held-out motion RMSE |
|---|---:|---:|---:|---:|
| Fine-tuning | 0/8 | 8/8 | 8/8 | 0.719° |
| Replay | 0/8 | 8/8 | 8/8 | 0.190° |
| EWC | 0/8 | 8/8 | 8/8 | 0.473° |
| PackNet | 0/8 | 8/8 | 8/8 | 0.246° |

All 32 final hybrid test rollouts completed and passed immutable-weight checks.
The hybrid experiment uses a fixed identical stabilizer for all methods, so
the large improvement is not attributable to PackNet alone. Replay had lower
tracking RMSE than PackNet here. This diagnostic supports controller reliability,
not proof of PackNet superiority. The respective validation and test trajectories
are separate; the test conditions match the earlier development benchmark.

The expanded 48-episode PID demo collection passed all its trials. The dense
direct-only validation search was stopped after poor first-method validation
results to prioritize diagnosis; the incomplete log is included. The optional
reference-only probe experiment was also run for one training seed, and its
offline outcome did not consistently improve; actual final validation results were Fine-tuning 0/8, Replay 1/8, EWC 0/8, PackNet 0/8. This did not solve the direct-controller instability and is off by default. No experiment
was dropped from the disclosed development history.

Actual unit tests passed: network shape and immutable PackNet subnetworks,
stage checkpoint recovery. Both report-generation paths were exercised on
saved earlier output. Local disposable Git bare-repository backup verified
the remote SHA on initial push and reuse from a second directory. The actual
GitHub connector returned 403 Resource not accessible by integration when
creating the dedicated branch; the real public remote was NOT updated here.
The package uses the previous study's startup write/verification and manual
retry pattern, using local authenticated Git instead of the connector.

CUDA hardware was unavailable in this CPU environment. CPU optimizer preflight
passed; explicit CUDA request failed early rather than silently falling back.
CUDA support is implemented but must be verified in the user's GPU environment
via the included preflight and actual training run.

The final source combines the diagnostic changes, expanded data, validation
selection, separate controller modes, progress and backup improvements. A
complete three-seed run of this final combined package is not yet verified.
