# Scientific interpretation and next experiments

## Reference values (CW20 Table 1, from the supplied paper)
| Method | Performance | Forgetting | Forward transfer |
|---|---:|---:|---:|
| Fine-tuning | 0.05 | 0.73 | 0.20 |
| Perfect Memory | 0.12 | 0.07 | -1.34 |
| EWC | 0.60 | 0.02 | -0.17 |
| PackNet | 0.80 | 0.00 | 0.19 |

The authors used 20 runs and 90% intervals, and the performance measure was robotic success. In their supplementary Appendix G.3, the standard multihead CW10 results favored PackNet; the single-head variant also included task identity via one-hot encoding, unlike the required 28-input Arm26 network. These architectural and learning-problem differences are fundamental. The original benchmark's Perfect Memory is not the same algorithm as bounded supervised Replay; replay may work especially well in stationary supervised regression because historical labels remain valid, whereas off-policy reinforcement learning experiences reflect different policies and objectives.

## Observed development experiments
Pilot, 2 kg: all 32 PID episodes qualified, average teacher motion RMSE 0.0282 degrees, 1,684 exact perturbed-state expert queries. Three held-out network seeds.
| Method | final force RMSE N (mean) | offline success | offline forgetting | acquisition force RMSE N |
|---|---:|---:|---:|---:|
| Fine-tuning | 8.80 | .875 | .125 | 5.36 |
| Replay | 3.32 | 1.000 | .000 | 5.60 |
| EWC | 6.77 | .958 | .042 | 5.54 |
| PackNet | 5.48 | 1.000 | .000 | 5.48 |

PackNet modestly improves acquisition RMSE over EWC and Replay in the pilot, but is worse than Fine-tuning, with only a small absolute difference; do not claim statistical significance. PackNet has exact retention and lower final RMSE than EWC/fine-tuning, but Replay has lower final RMSE. The four-head control experiment (same features and methods) again shows PackNet's zero forgetting and lower final RMSE than EWC, but Replay retains the lowest force RMSE.

Robust independent 5 kg study: all 32 PID episodes qualified (teacher average motion RMSE 0.0256 degrees); 32,904 exact perturbed-state PID queries. Original load and excitation, faster development control step than production.
| Method | final force RMSE N | offline success | offline forgetting | acquisition RMSE N |
|---|---:|---:|---:|---:|
| Fine-tuning | 14.53 | .375 | .333 | 11.74 |
| Replay | 11.10 | .792 | -.083 | 11.86 |
| EWC | 16.04 | .375 | .292 | 12.63 |
| PackNet | 13.32 | .625 | .000 | 13.32 |

PackNet's normalized offline transfer is positive and its retention exact, but its acquisition RMSE is worse than all competitors in this independent harder configuration. Negative forgetting is allowed under the original metric (backward transfer); not an error or clipping artifact.

## Important closed-loop limitation
A neural policy is not proven usable by a low open-loop force error on expert trajectories. The actual rollout creates new states in response to its own errors. Most neural policies left the safe elbow envelope or completed with excessive tracking error. The 2 kg final performance for 24 planned trials per method was 0/24 Fine-tuning, 0/24 Replay, 5/24 EWC, 2/24 PackNet. The 5 kg final performance was 0/24 Fine-tuning, 1/24 Replay, 0/24 EWC, 0/24 PackNet. These are genuine adverse results, not suppressed. All teacher runs qualified, which suggests policy training/distribution shift rather than an infeasible task definition. Plausible explanations (not causal proof) include insufficient learned feedback gain, shortcut use of previous cable tension, nonlinear cable saturation, and incomplete coverage of learner-visited states. The dense expert probe experiment provides evidence that additional coverage alone at this training budget did not solve instability.

## Recommended next scientific step
First establish single-task autonomous tracking capability for each task on validation-only closed-loop episodes. Compare 0.005/0.01/0.02 s step convergence, increase the matched optimizer budget, select LR via validation physical tracking, and add a bounded real PID expert query at learner-visited training states (DAgger style) with identical budget for all methods. Because the expert's instantaneous affine-PID calculation does not directly depend on the previous-tension feature, a controlled training-only history-feature augmentation experiment can diagnose shortcut reliance while retaining the 28-input architecture. Then freeze data/selection rules, evaluate a new test dataset, at least five seeds and independently fixed task orders; run the full physical learning curves for forward transfer. Do not select an order or criterion merely because PackNet wins. The necessary CL evaluation machinery is in this package; these next experiments are not represented as already performed.

Sources: Wołczyk et al. 2021 Section 4.1, Table 1, Appendix A.4/A.5/G.2/G.3, https://arxiv.org/pdf/2105.10919; official implementation https://github.com/awarelab/continual_world/tree/73f63bb4fa0b5d00bda973e20dfb783bfcf1b8aa.
