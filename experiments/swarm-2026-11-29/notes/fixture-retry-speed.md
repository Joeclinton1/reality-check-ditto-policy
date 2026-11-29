# fixture-retry-speed notes

Root cause (public bolt_and_nut_to_fixture-59, seed 159280123): after the bolt placement the arm joint target
(IK seed) is wound (wrist1 ~4.1 rad). Every nut pickup IK from that seed fails (all attempts 0..7), whereas the same
pickup compiles from HOME or from the configuration reached after two late-recovery park moves (step 838).
The 500 idle steps were waiting for LATE_ENDGAME (step>=800) to park the arm a third time.

## cand-v1
policy/home_reseed.py: last fallback in _begin for compound tasks (expected_goals>=2, a placed obstacle exists, open
hand, target >.35 rad from HOME): lift empty hand to z=.26 (cartesian), joint-space bridge 34/67/100% toward HOME
(clearance + placed-part checked, palm z>=.12), plan the pickup from the bridged seed.
Seed 59: 1005 -> 468 steps, 75.83 -> 84.15.
v1 full run: priority144 lost 3 holds to act-budget stops (~130 s): the fallback ran inside nested _begin retry loops.

## cand-v2 (RECOMMENDED, final.diff)
v1 plus gating: the reseed is allowed only for the act-loop queue-pop _begin (home_reseed_allowed) and runs at most
2 times per episode. Full six-panel run fixture-retry-speed-v2 hit host OOM kills/overload (load ~90, 37+ oom_kill);
11 cases ended in act-budget stops, including one at step 0 with 103 s of compute. When those 11 were rerun at
6 jobs as fixture-retry-speed-v2r, they all matched the base with no budget stops. The merged result is
fixture-retry-speed-v2m. Compared with base:
public128 128/128 +0.065 (fixture-59 1005->468, 75.83->84.15); priority144 +0; broad392 +0.003 (062-3802 510->447);
freshpub128 +0; holdout392 +0.004 (062-3811 525->465); priority_holdout144 +0. No lost holds, new stops or budget stops.
At low host load, the worst-case priority compute for v2 was 8.8 s (base 8.9 s).

## cand-v3 (rejected)
v2 with a single bridge to full HOME (no 34/67% shares): fixture-59 83.09 (<84.15), so it was rejected.
