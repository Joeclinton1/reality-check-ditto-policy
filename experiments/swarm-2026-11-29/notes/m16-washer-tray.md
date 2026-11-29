# M16 washer-to-tray experiments

The stock trajectory lifts all five targeted priority washers, then loses them
during transfer. Simulator-only instrumentation recorded actual washer poses
for diagnosis. Each candidate policy uses the existing perceived part geometry
and gripper controller. No modified weights are required.

| Candidate | Experiment | Paired screen on 12 priority cases |
| --- | --- | --- |
| v1 | Transport jaw command .15 on long flat carries | 7→2 holds; no target recoveries |
| v2 | .15 with the grasp orientation preserved during carry | 7→5 holds; no target recoveries |
| v3 | Preserve grasp orientation at stock .20 transport | 7→8 holds; two gains, one loss |
| v4 | Loosen transport to .235, otherwise stock contact | 7→7 holds; one gain, one loss, one new protective stop |
| v5 | Analytical long-carry contact and release from donor profile 52 | 7→11 holds; five gains, one loss |
| v6 | Analytical long-carry contact and release from donor profile 9 | 7→6 holds; four gains, five losses |
| v7 | Delay re-observation after an early tray drop and widen the allowed match radius | 7→7 holds with no new completions; all four broad M16 single-tray starts unchanged |
| v8 | Use v5 for the first attempt only | Same scores and completions as v5; all four broad M16 single-tray starts unchanged |
| v9 | v8 with the stock learned profile retried if the first path fails to compile | Full six-panel run in progress |

The profile-52 parameters came from the provided donor experiment. They use
the existing analytical motion generator and collision-checked compilation.
The gate is a flat M16 washer whose measured horizontal displacement to the
tray is at least 0.48 m. v9 uses the new profile on the first attempt only.
