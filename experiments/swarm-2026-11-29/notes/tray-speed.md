# tray-speed Candidate Notes

## Goal
Speed up `bolt_to_tray` and single-goal flat tray transfers (`single:tray`, `bolt_tray`, `washer_tray`) while preserving 128/128 on `public128`, 0 new protective/budget stops, and non-negative contest-weighted points on `broad392` and all held-out panels (`freshpub128`, `holdout392`, `priority_holdout144`).

## Baseline Diagnosis (`base-260796f`)
- `bolt_to_tray` `quality_limit` is `None` on all 64/64 cases in both `public128` and `freshpub128` (Q = 1.0 everywhere; speed is the sole score lever).
- Phase profiling showed large stationary/idle overhead on flat tray transfers (approach, grasp/place settling, 9-step close hold, 5-8 step release hold, excess transfer/approach height) and single-goal `"Pick up the bolt and place it in the tray."` instructions being excluded from `single_tray_flow` by the generic `"and"` sequence regex.
- M33 washer tray transfers were still using recorded replays instead of the analytic path.

## Candidates
- **cand-v1**: Initial `policy/tray_speed.py` + `policy/ditto.py` hooks (single-tray instruction gating, M33 analytic bypass, gripper pre-open, relaxed settling, flow lookahead). `public128` `bolt_to_tray`: 63/64 (-1 hold, 108.52 pts).
- **cand-v2**: Tightened grasp/close safety and tuned flat drop/transfer.
- **cand-v3**: Aggressive flat transfer height cap (`0.095m`). Fast, but caused 2 protective stops on `public128` and 2 on `freshpub128` (171-211 N TCP force clipping the fixture block top at `0.115m`).
- **cand-v4**: Raised non-standing transfer height cap to `0.115m`, flat drop raise `+0.038m`, conservative standing-source bolts.
  - `public128` `bolt_to_tray`: 64/64, 0 stops, 113.623 pts (+5.131, -2,201 steps).
  - `freshpub128` `bolt_to_tray`: 64/64, 0 stops, 113.868 pts (+5.010, -2,101 steps).
  - `broad392` revealed two bugs: (1) upright M36 nuts (`prospective_029`, `abs(axis_z) < 0.35`) use oblique pinch+flatten and failed 3/4 seeds when given flat-nut fast_tray; (2) small flat M16 bolt (`prospective_000-3801`) retried under `grasp` error `< 0.024`.
- **cand-v5**: Fixed upright M36 nuts (`axis_z >= 0.35` gate for nuts) and small-bolt grasp settling (`error < 0.012` for `size <= 20`), plus attempted aggressive post-grasp speedup on standing-source bolts (`drop_raise=0.028`, `settled=True` on place, full `0.54/0.042` speed, `FLOW_SKIP_PHASES`). Fixed `prospective_029` and `prospective_000-3801` and gained +3.52 pts on `priority144` tray, but caused 14 standing M30 bolt misses (landing 1-3 cm past tray lip).
- **cand-v6**: Conservative standing-bolt place (`drop_raise=0.012`, `place error < 0.012`, `strict=True` on place). Fixed 13/14 standing M30 misses (`179/180` screen, 0 stops); only `bolt_to_tray-10` remained.
- **cand-v7**: Preserved the `transfer` endpoint for standing-source bolts (`STANDING_SKIP_PHASES = ("approach", "lift", "carry")`), set standing `drop_raise=0.0`, `place error < 0.006`, and standing carry/transfer/place speed `0.40/0.018`.
  - 180-case tray screen: **180/180 holds, 0 stops, 0 budget stops, max policy compute 0.55s**:
    - `public128` `bolt_to_tray`: 64/64, 108.492 -> 113.775 (+5.283 pts, -2,266 steps)
    - `freshpub128` `bolt_to_tray`: 64/64, 108.858 -> 114.008 (+5.150 pts, -2,161 steps)
    - `priority144` (20 tray cases): 20/20, 106.972 -> 109.144 (+2.171 pts, -334 steps)
    - `broad392` (32 tray cases): 32/32, 108.487 -> 112.370 (+3.883 pts, -834 steps, weighted +4.002 pts)
  - Full 6-panel run: `tray-speed-v7-all6` (in progress).

### Final 6-Panel Comparison (`base-260796f` vs `tray-speed-v7-all6`)
```
public128            n=128 holds 128->128 (+0/-0) pts 97.132->99.774 (+2.641) stops 0->0 changed=64 dsteps(both-held)=-2266
priority144          n=144 holds 136->136 (+0/-0) pts 86.582->86.884 (+0.302) stops 1->1 changed=20 dsteps(both-held)=-334
broad392             n=392 holds 339->339 (+0/-0) pts 78.491->78.808 (+0.317) stops 5->5 changed=28 dsteps(both-held)=-834 weighted 76.297->76.926
freshpub128          n=128 holds 127->127 (+0/-0) pts 97.150->99.725 (+2.575) stops 0->0 changed=64 dsteps(both-held)=-2161
holdout392           n=392 holds 338->338 (+0/-0) pts 78.987->79.264 (+0.277) stops 4->4 changed=29 dsteps(both-held)=-742 weighted 78.829->79.304
priority_holdout144  n=144 holds 125->125 (+0/-0) pts 80.076->80.363 (+0.287) stops 2->2 changed=20 dsteps(both-held)=-317
```
All 6 panels: 0 lost holds, 0 new protective stops, 0 act-budget stops, 0 errors, strictly positive on every panel.
Final diff written to `devin/agents/tray-speed/final.diff` (223 lines; only `policy/tray_speed.py` and `policy/ditto.py`).
