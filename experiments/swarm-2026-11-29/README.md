# Swarm experiments (2026-11-29)

Base: release 260796f. Eight parallel agents each built a gated change on the Vast box
(`/workspace/rc-ditto-63112833/devin/agents/<label>/`). Results are paired against the base on six fixed strict panels
(60 s act budget, enforced safety stops) using `devrun.py` in this folder (results: `devin/results/<name>/`).

`policy/` on this branch is `orch-merged-v3`: base + these patches from `patches/`, applied in order:
standing-tray v2, nut-pocket v1, fixture-retry-speed v2, motion-blending v5, bolt-bore v2, m16-washer-tray v9,
washer-bore v6, tray-speed v7. One hunk of tray-speed v7 (the settle check in `Motion.delta`) conflicted with motion-blending v5
and was merged by hand. Motion-blending's settle-sample wait is skipped for `fast_tray` parts, which use tray-speed's settle rules.
`orch-merged-v1` (the first push) used bolt-bore v1 and left out washer-bore and tray-speed.

| Change | public128 | priority144 | broad392 (weighted) | holdout392 (weighted) | other |
|---|---|---|---|---|---|
| standing-tray v2 | 128/128 | = | +5/-0 (76.30 -> 78.03) | +5/-0 (78.83 -> 80.56) | fresh, priority_holdout = |
| nut-pocket v1 | 128/128 | = (-202 steps) | +2/-0 (76.30 -> 76.35) | = | priority_holdout +1/-0 |
| fixture-retry-speed v2 | 128/128, seed 59 1005 -> 468 steps | = | = (-63 steps) | = (-60 steps) | 0 losses |
| motion-blending v5 | 128/128, -164 steps | = (-83 steps) | = (-156 steps) | = (-203 steps, partial) | fresh -198 steps |
| bolt-bore v1 | 128/128 | +2/-0, stops 1 -> 0 | = | = | priority_holdout -0.30 pts (more steps) |
| m16-washer-tray v9 | 128/128 | +5/-1 (86.58 -> 88.91) | = | = (partial) | |
| bolt-bore v2 | 128/128 | +2/-0, stops 1 -> 0 | = (partial) | | no extra steps, unlike v1 |
| washer-bore v6 | 128/128, identical actions | +1/-0 (007-2) | +5/-0 (76.30 -> 77.16) | +4/-0 (78.83 -> 79.56) | fresh, priority_holdout = |
| tray-speed v7 | 128/128, 97.13 -> 99.77 (-2266 steps) | = (-334 steps) | = (76.30 -> 76.93, -834 steps) | = (78.83 -> 79.30) | fresh 97.15 -> 99.73 |

Superseded/not merged: bolt-bore v1, washer-bore v7 (priority -2) and tray-speed v4 (-3 holds, +1 stop).
Per-agent notes, including failure diagnoses and next ideas, are in `notes/`.

## Combined regression (`orch-merged-v1`, this branch's `policy/`)

| Panel | Base 260796f | Merged | Paired holds |
|---|---|---|---|
| public128 | 128/128, 97.13 | 128/128, 97.37 (-701 steps) | +0/-0 |
| priority144 | 136/144, 86.58, 1 stop | 142/144, 90.16, 0 stops | +7/-1 (lost priorityrule_035-3) |
| broad392 | 339/392, weighted 76.30, 5 stops | 346/392, weighted 78.19, 5 stops | +7/-0 |
| freshpub128 | 127/128, 97.15 | 127/128, 97.36 | +0/-0 |
| holdout392 | 338/392, weighted 78.83, 4 stops | 343/392, weighted 80.62, 4 stops | +5/-0 |
| priority_holdout144 | 125/144, 80.08, 2 stops | 135/144, 85.74, 2 stops | +10/-0 |

No new protective or act-budget stops. The one loss, priorityrule_035-3, comes from the M16 washer profile (m16-washer-tray v9).

## Combined regression (`orch-merged-v3`, this branch's `policy/`)

| Panel | Base 260796f | merged-v3 | Paired holds |
|---|---|---|---|
| public128 | 128/128, 97.13 | 128/128, 99.84 (-2803 steps) | +0/-0 |
| priority144 | 136/144, 86.58, 1 stop | 143/144, 90.91, 0 stops | +8/-1 (lost priorityrule_035-3) |
| broad392 | 339/392, weighted 76.30, 5 stops | 351/392, weighted 79.59, 5 stops | +12/-0 |
| freshpub128 | 127/128, 97.15 | 127/128, 99.73 | +0/-0 |
| holdout392 | 338/392, weighted 78.83, 4 stops | 347/392, weighted 81.78, 4 stops | +9/-0 |
| priority_holdout144 | 125/144, 80.08, 2 stops | 135/144, 86.26, 2 stops | +10/-0 |

No new protective or act-budget stops. Max policy compute per episode is 23.2 s, on holdout392. `scripts/selftest.py`: 16 passed, ALL PASS.
These are local proxy estimates, not official hidden-set scores.
