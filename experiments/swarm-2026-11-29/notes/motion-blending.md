# Motion blending

## Profiling

`cand-v0` was an instrumentation-only copy, not a submission candidate. Six
individual public replays (four fixture, two tray) reported 1,667 commanded
motion samples. Approach hit the 0.0495 rad/step cap on 226/380 samples, and
transfer on 156/246; there is little room at those samples to raise the speed
limit. Grasp and place had 89 and 117 stationary samples respectively
(max commanded joint motion <0.001 rad). Both require tight measured joint
settling, but originally reuse one observation for as many as four commands,
so a chunk can wait redundantly after the actual joints settle.

## Candidates

- `cand-v1` / `motion-blending-v1`: relaxed the flange command limit
  from 0.41 to 0.46 m/s for high open approaches, without changing the joint
  cap or acceleration. All public and priority holds retained, but mean
  points -0.113 and -0.227 despite saving 87 and 41 paired-held steps. Rejected.
- `cand-v2` / `motion-blending-v2`: ended stale chunks early near the
  existing grasp/place settle tolerance, preserving original joint target
  and settle tolerances. Saved 654 paired-held public steps but lost two
  fixture holds (both bolts), plus one paired priority hold. Rejected.
- `cand-v3` / `motion-blending-v3`: restricts v2 to tray destinations.
  The chunk stops early only while a no-dwell grasp/place endpoint is
  already commanded, the action is nearly stationary, and measured joint
  error is within 3x the existing settle tolerance. The next observation
  can satisfy the original tolerance sooner; command limits and required
  dwell times are unchanged. Public: 128/128 retained, +0.270 points,
  -274 steps (all savings on tray), with identical per-case Q and no
  protective or act-budget stops. Priority: 136/144 retained, +0.086 points
  and -104 paired-held steps. Broad regressed on a two-tray sequence
  (separate from three compute-budget failures during shared-box memory
  pressure). Compound tasks also had changes in Q. Stopped this rejected
  candidate after broad instead of spending the remaining hold-outs.
- `cand-v4`: drafted high, empty near-collinear knot blending, but did
  not run it; the smaller settle change was more promising.
- `cand-v5` / `motion-blending-v5`: v3 additionally restricted to the
  existing single-goal/no-explicit-sequence scope. Prevents changing
  timing before later parts in compound tasks. SDK self-test: 16 passed,
  0 skipped. Public: 128/128 retained, +0.170 points and -164 steps, with
  exact per-case Q preserved. The conservative sequence scope excludes
  even some otherwise eligible single-goal phrasings.

## Recommended: cand-v5

Exact pair results from `devin/results/motion-blending-v5`, against release
`base-260796f`. Step deltas include only pairs that held under both policies.

| Panel | Holds retained | Steps | Mean points | Contest-weighted points |
|---|---:|---:|---:|---:|
| public128 | 128/128 | -164 | +0.169685 | — |
| priority144 | 136/136 | -83 | +0.063550 | — |
| broad392 | 339/339 | -156 | +0.046806 | +0.043906 |
| freshpub128 | 127/127 | -198 | +0.204421 | — |
| holdout392 | 338/338 | -224 | +0.049617 | +0.039176 |
| priority_holdout144 | 125/125 | -77 | +0.063800 | — |

All 1,328 paired Q values and end reasons were exactly identical: no lost
holds, no new protective stops, and no act-budget stops. Public fixture was
unmodified; the speedup is specific to single-goal tray motion. The merge
artifact is `final.diff` (only `policy/ditto.py`; Python bytecode caches
excluded), checked with `patch --dry-run`.

The shared cgroup logged OOM kills during the runs with abrupt worker
death. Lower worker counts and skipping already-measured cases allowed
the runs to continue without touching any other run.
