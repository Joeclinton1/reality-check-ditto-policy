# Nut-pocket policy experiments

Paired against `base-260796f` using the read-only strict harness. Only schema-v3 RGB and proprioception drive the policy. Simulator pose is printed separately by `trace.py` for diagnosis; the diagnostic wrapper does not change the baseline actions (all 16 failing replays matched their baseline action hashes).

## Broad392 failure triage

| Case | Observed failure |
|---|---|
| 011-3802, 013-3801, 013-3804 | Edge M12 nut lost before place; nut remained at table height while the empty hand proceeded to release. |
| 011-3803 | Estimated flat at pickup; arrived and rested on edge inside oversized pocket. Subsequent grasp attempts could not lift it. |
| 015-3803 | Edge M16 dropped on first transfer. Retry transported it, but the nut was still upright at release and repeated near-pocket pickups failed. |
| 019-3804 | Edge M20 arrived upright on first release. Deck retry displaced it to the table; following attempt hit the 185.8 N force stop. |
| 025-3801, 025-3803 | Matching M24 nuts arrived flat and nearly centered, about 25° off clock and 4 mm proud; step-limit after RGB verification returned unknown/true respectively. |
| 027-3801 | M30 arrived upright on initial release. Retries got it closer and almost flat but left it 5.4 mm proud, tilted and off-center (final yaw near nominal). |
| 056-3804 | M30 bore was held. M16 arrived upright at M24 pocket; retries still left it on edge close to the pocket. |
| 067-3804 | First M16/M36 seated. Second M12/M24 arrived upright, then retries included a redundant revisit of the first seat and later a false M12 rebind. |
| 070-3803, 070-3804 | In 3803 first M12 reached the pocket upright and was subsequently knocked back to the table. In 3804 it never lifted off the table; neither reached the tray placement. |
| 074-3802, 074-3803 | Pocket goal met. M30 tray nut lost during carry in 3802; tray move hit a force stop in 3803. |
| 076-3803 | Pocket goal met. M33 washer was about 6 mm off its M24 bore center. |

Three-camera captures: `diagnosis/<case>/frames` and `sheet.jpg`. Exact per-phase poses and camera verifier outputs: `trace-base/`; read with `read_trace.py`.

## Candidates

- **v1:** Let an early matching M24 edge-source placement use the existing proud-nut reseat only when its stereo fit is near center, raised, and near half-clock, with a corroborating view. Existing retry gate stays intact.
- **v2:** Close farther on analytically planned small, standing table nuts headed to a pocket. Tests whether a positive pinch prevents initial empty grasps and slippage.

### Targeted screens (Broad392 subsets; not the acceptance run)

- **v1** (`nut-pocket-v1-screen`): 20→22 holds out of 28 paired, +5.931 mean points. Both M24 failures recovered (025-3801: 4.2→82.0, 025-3803: 4.2→93.3). One unrelated tray case had a compute-budget stop during the heavily loaded screen; check the full run separately.
- **v2** (`nut-pocket-v2-screen`): 69→60 holds out of 84 paired, −7.355 mean points. Single nut pockets went from 51/60 to 46/60. M16 pickup gains on 015-3803 and 056-3804 did not offset lost single and ordered holds. Rejected.

For the remaining edge-pickup failures, first verify lift using gripper opening and multi-view object/jaw motion, then separate empty grasps (early rebind) from retained but upright nuts (pose-conditioned regrasp or reorientation). Handle failed second goals without invalidating a first goal that is still visually seated.

### Final: v1 (`nut-pocket-v1`)

All six panels are fully paired against `base-260796f`. Public128 remained 128/128 with identical actions; no lost holds, new protective stops, or act-budget stops in the completed comparison. Broad392 single nut pockets rose from 51/60 to 53/60; all other Broad392 actions were unchanged.

| Panel | Holds (base → v1) | Points (base → v1) |
|---|---:|---:|
| public128 | 128 → 128 | 97.132 → 97.132 |
| priority144 | 136 → 136 | 86.582 → 86.649 |
| broad392 | 339 → 341 | 76.297 → 76.350 (weighted) |
| freshpub128 | 127 → 127 | 97.150 → 97.150 |
| holdout392 | 338 → 338 | 78.829 → 78.829 (weighted) |
| priority_holdout144 | 125 → 126 | 80.076 → 80.623 |

The first six-job run hit shared memory pressure and worker deaths. Two Broad392 budget-stop rows were preserved under `overloaded-v1-results/`. Once the host load eased, the same candidate was resumed at six jobs to fill missing rows and rerun those two episodes. Both reruns matched baseline actions; the completed panel logs report zero budget stops. See `v1-full.log`.

`final.diff` contains only the policy source change in `ditto.py` (generated Python bytecode excluded).
