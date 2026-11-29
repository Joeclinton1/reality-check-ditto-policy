# Swarm experiments (2026-11-29)

Base: release 260796f. Eight parallel agents each built a gated change on the Vast box
(`/workspace/rc-ditto-63112833/devin/agents/<label>/`). Results are paired against the base on six fixed strict panels
(60 s act budget, enforced safety stops) using `devrun.py` in this folder (results: `devin/results/<name>/`).

`policy/` on this branch = base + the six patches in `patches/`, applied in this order:
standing-tray v2, nut-pocket v1, fixture-retry-speed v2, motion-blending v5, bolt-bore v1, m16-washer-tray v9.

| Change | public128 | priority144 | broad392 (weighted) | holdout392 (weighted) | other |
|---|---|---|---|---|---|
| standing-tray v2 | 128/128 | = | +5/-0 (76.30 -> 78.03) | +5/-0 (78.83 -> 80.56) | fresh, priority_holdout = |
| nut-pocket v1 | 128/128 | = (-202 steps) | +2/-0 (76.30 -> 76.35) | = | priority_holdout +1/-0 |
| fixture-retry-speed v2 | 128/128, seed 59 1005 -> 468 steps | = | = (-63 steps) | = (-60 steps) | 0 losses |
| motion-blending v5 | 128/128, -164 steps | = (-83 steps) | = (-156 steps) | = (-203 steps, partial) | fresh -198 steps |
| bolt-bore v1 | 128/128 | +2/-0, stops 1 -> 0 | = | = | priority_holdout -0.30 pts (more steps) |
| m16-washer-tray v9 | 128/128 | +5/-1 (86.58 -> 88.91) | = | = (partial) | |

Not merged: washer-bore v7 (broad +4/-1, holdout +4/-0, priority -2) and tray-speed v4 (broad -743 steps, but -3 holds, +1 stop).
Per-agent notes, including failure diagnoses and next ideas, are in `notes/`.
Combined-candidate regression: run name `orch-merged-v1` on the box (see the commit message / follow-up commit).
