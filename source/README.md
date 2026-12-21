# Arm26 closed-loop tracking development (v2)

This is the next development package, not evidence that PackNet universally wins.
The original OpenSim model/geometry, tasks, 28–64–64–1 tanh network,
PID teacher, test settings and success criteria are retained. All four continual
learners are evaluated on matched data. The teacher is not used at test time.

## Quick start in Windows VS Code (PowerShell)
Activate the original OpenSim/CUDA Python environment, e.g. `conda activate lstm-py312`.
Extract the zip and change to this project's directory. Run:

    python -c "import torch, opensim; print(torch.__version__, torch.cuda.is_available(), opensim.GetVersion())"
    gh auth status
    gh auth login
    gh auth setup-git
    $run = "runs/tracking_v2_" + (Get-Date -Format "yyyyMMdd_HHmmss")
    python run.py --profile pilot --out $run --workers 8 --device cuda --steps 1200 --heads 1 --seeds 21 22 23 --mode ends --controller both --backup

Skip gh auth login if already authenticated. GitHub CLI and Git must be installed
for these commands. If using Git Credential Manager, a previously authenticated
credential also works. GitHub preflight writes and verifies a real source snapshot
on a dedicated arm26-cw-* branch before training. It does NOT modify main.
If remote permissions fail, retry authentication or omit --backup for a local-only
run and use BACKUP_NOW.py later. No password or token is embedded.

The launcher fails early if CUDA is requested but unavailable. No silent CPU
fallback. See cuda_preflight.json for the actual device and CUDA forward/backward/
optimizer check. OpenSim remains CPU-parallel. Estimated percent, elapsed time,
remaining time, and stage ETA are displayed throughout. Workload-based estimate
is approximate, especially while validation simulations are running.

## Improvements and controls
- Eight training trajectories per task (previously four); the original validation
  and test conditions are unchanged.
- Denser physical-state PID queries, including separate angle and velocity
  perturbations. Reference-only counterfactual labels use stored affine
  acceleration gain and the exact PID gains at fixed physical state; training
  only. No new test labels are used. Reference-only counterfactuals are
  an optional --reference-probes experiment (off by default because initial
  diagnostic offline errors did not consistently improve).
- Previous cable-force jitter during SGD breaks a high-correlation shortcut.
  All four algorithms receive the same training augmentation.
- Error feature scaling is less aggressive, so tanh is less easily saturated.
- 1,200 updates/task, with two candidate configurations per method shortlisted
  using offline validation, then evaluated on actual validation OpenSim rollouts.
  The selection rule maximizes passes, then completion, then penalized RMSE.
- Test weights frozen and hash-checked. Report records all methods, failures,
  hyperparameter trials and mean ± sample SD.
- Direct neural force controller remains the original experiment.
- **Separate hybrid experiment:** learned nominal force (reference input set to
  measured angle/speed, integral zero) + identical fixed error correction
  (120*position_error + 22*velocity_error + 15*integral)/0.32 N. Nominal gain
  0.32 (rad/s²)/N is based on teacher-training recorded gains. No inverse
  dynamics or PID expert force during evaluation. Same frozen model weights.
  This is not a pure neural controller, and must be disclosed to advisors.
  The more reliable tracking may reduce differences among continual methods.
- No relaxed success threshold (5-degree motion RMSE, 15-degree max error,
  completion and geometry criteria), no physical model changes, no removed baseline.

## Outputs and recovery
- report.html: pure frozen neural controller; plots and Table 1 analogue
- report_hybrid.html: separate controlled shared feedback result
- summary.json / summary_hybrid.json: numerical metrics and all physical outcomes
- cuda_preflight.json: hardware/device check
- backup_status.json: verified remote SHA and branch or exact failure
- launcher_logs/: per-stage logs
- Checkpoints and completed simulations are recovered by rerunning the same
  command on the **same run directory**. Use a new directory for another
  protocol, controller comparison or seed set. Do not overwrite prior results.
- For independent test conditions add --confirm and use a NEW output directory
  and seeds 31 32 33. Only test trajectory generator seed changes; do not
  use confirmation results for tuning.
- --mode ends is the faster pilot (final and new-task physical evaluations;
  physical forward transfer unavailable). --mode all additionally evaluates
  all retention stages, learning curves, and single-task physical baselines.
  It is substantially slower. Offline forward transfer is present in either mode.

Manual backup: `python BACKUP_NOW.py --run $run`.
If no prior branch is recorded: `python BACKUP_NOW.py --run $run --branch arm26-cw-tracking-v2-manual`.
Retrying a backup does not retrain.

BigBlue: submit RUN_BIGBLUE.sbatch after setting ARM26_PYTHON to the path to
a working CUDA-enabled PyTorch + OpenSim environment. The same scripts run
on Windows and Linux. Set ARM26_BACKUP=1 only with non-interactive authenticated
Git access. Remote backups include source and checkpoint/summary files, not raw
multi-gigabyte OpenSim states.

## Evidence limits
See EVIDENCE.md and verification/ for actual CPU diagnostic results. CUDA
hardware was unavailable in the development environment; the user must execute
the GPU preflight locally. The earlier direct-only diagnostic did not improve
tracking. Shared feedback improved one-seed matched validation tracking for all
four methods; it does not by itself show that PackNet is superior.
Do not present a validation diagnostic as a multi-seed independent test.
