# Washer-bore policy experiments

All policy inputs are standard schema-v3 observations and internal policy state. Simulator poses and contact were inspected only by the diagnostic trace, not by the candidate.

| Candidate | Change | Exact paired screen |
| --- | --- | --- |
| cand-v1 | Skip full M33 washer bore replays after any nearby seated bolt. | Broad subset: 70→73 holds (+4/−1), +2.136 points on 88 matches. One `prospective_065` hold lost. |
| cand-v2 | Restrict gate to an M16 seat; try squeezing the M20 washer when the gripper opening falls during carry. | Broad subset: 42→45 holds on 52 matches. Priority subset: 15→15 on 16, no rescue on `priorityrule_007-2`. |
| cand-v3 | Try releasing a slipping M20 washer early when held-pose prediction is already over the bore. | Repaired `priorityrule_007-2` (7.5→73.2); four `priorityrule_034` controls hit the act budget in the same run. The host also experienced cgroup OOM pressure, so the cause of those compute-time failures is not isolated. Not promoted. |
| cand-v4 | Keep the M16 gate and open only to .53 for 9 steps before withdrawal on the analytical path; no M20 change. | Targeted failed starts: broad 0→4 holds, +70.314 mean points; holdout 0→4, +76.401; no protective stops on those eight starts. |
| cand-v5 | Combine v4 with experimental M20 early release. | Not independently evaluated. |
| cand-v6 | Combine v5 with a requested-size tray proposal filter for ordered washer-over-bolt then nut-to-tray. | Targeted: broad 7→12 holds on 16, holdout 9→13 on 16, priority 7→8 on 8, priority holdout 6→6 on 8. Repaired `prospective_046-3803` and `priorityrule_007-2`, in addition to the eight M33 repairs. No lost holds, new protective stops, or budget stops in the screen. The v3 budget failures did not recur on the same priority controls under this lower-load run. |
| cand-v7 | Source-equivalent to v4; clean full copy of base. | All six panels in `washer-bore-v7`: public 128→128 with identical actions; broad 339→342, weighted +0.548; holdout 338→342, weighted +0.735; fresh public and priority holdout unchanged. The original run had three new budget stops on non-target controls. All three reran with identical-to-base action hashes under `washer-bore-v7-recheck` at 3 jobs. Original rows were preserved. |

## Findings

- In base `prospective_063-3801` the M30 bolt physically sits in the previous bore. The subsequent M33 transfer still has pad contact; at release initiation the ring is centered within about 1 mm of the policy target. Full-open release and withdrawal leave it about 6 mm away on the first attempt, and retries worsen the terminal error. A shifted bore target or a transfer slip does not explain this trace. The targeted result validates the combined policy change, not a claim that every repaired instance used the same physical mechanism.
- The shipping gate requires an M33 washer, an M16 seat, and a prior bolt-bore placement in the policy's obstacle list within 120 mm of the intended seat. The list is policy bookkeeping from placement verification and can also represent an inferred placement, not simulator truth.
- In the M20 priority miss the gripper opening falls while the predicted held pose approaches the bore; the observed release experiment helped one case but is not proven safe. Next: combine the aperture trend with one camera fit, cap recovery attempts and compute, then replay matched controls at low load.
- In `prospective_046-3801`, after the washer phase perception repeatedly proposes the wrong nut size; `prospective_046-3802` does propose the requested M16 but still retries. Picking the requested size alone is therefore not a complete explanation or recovery. Next: separately validate target-size priors and distinguish M16 pickup failures from tray verification failures.
- The checkout is an exported tree without Git metadata; the recursive diff against the base is the source audit. Candidate screen runs use case intersections, so targeted means are not panel scores. The baseline owner completed the priority holdout; no base rerun was started by this agent.
