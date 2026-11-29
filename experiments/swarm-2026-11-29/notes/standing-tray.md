# Standing tray

- `cand-v1`: adds rim clearance for a lying bolt sharing the tray with a standing bolt, plus an explicit singleton standing target fallback. Broad screen (28 placements): 20→24 holds, 71.211→82.919 points, no stops/losses; all four gains were the unordered standing + lying bolt. The singleton fallback produced no changes and was dropped after first-observation probes showed correct targets and source fits.
- `cand-v2`: keeps the mixed-tray rim clearance, drops the disproven perception fallback, and tries alternate approach/transfer wrist poses only when a normal flat-to-standing bolt plan cannot compile. Broad screen `standing-tray-v2-screen` (48 episodes): 34→39 holds, 66.847→75.776 points, one unchanged stop and no budgets; gained all four mixed-tray cases and M30 standing singleton `009-3801`. Full six-panel name: `standing-tray-v2`.

## Diagnostics

- Baseline mixed-tray traces `base-260796f/prospective_083-380{1,2}/trace.log` show the standing bolt remains met. The lying bolt is still, released and low enough, but its tip is outside the ±111 mm length bounds (127.2 mm and 116.6 mm respectively). The ~5 mm diagnostic distance only considers the centre.
- All three failed singletons produce accurate source fits and standing targets at episode start. `compile-prospective_*` logs show repeated rejection of the initial approach (line 372, IK/arm/camera envelope), not a missed pickup. `prospective_080-3801` correctly selects both standing goals but its second bolt repeatedly fails transfer compilation.
- `prospective_085-3804`: the washer has not satisfied the first goal when the bolt first satisfies the second at step 295. The washer finally seats at step 512; the order flag stays false. `prospective_070-3803`: repeated nut pocket placements fail before the queued standing bolt can run. These require seat verification/recovery, not a different tray drop point.
- `prospective_089-3802`: initial source inference identifies both nuts; the M12 approach reaches release but the M12 remains on the source side, while the M20 reaches the tray. The first nut's peripheral edge grasp needs separate work.

## Final six-panel result

- `standing-tray-v2`: public128 128/128 (unchanged); priority144 136/144 (unchanged); broad392 339→344 with weighted points 76.297→78.034; freshpub128 127/128 (unchanged); holdout392 338→343 with weighted points 78.829→80.561; priority_holdout144 125/144 (unchanged). On each broad panel, the mixed standing + lying family improved from 0/4 to 4/4, and one standing singleton was gained. The final paired result has no lost holds, new protective stops, or action-budget stops.
- The eight-worker run initially hit the action budget on holdout nut-only `prospective_011-3811` and `prospective_011-3813` while other worker pools were dying. These episodes do not enter either change. A two-case one-worker recheck replaced those records; both matched the base outcomes (step limit and success) at 3.284 s and 1.827 s policy compute. The final comparison uses those two updated records. Logs: `v2-full.log` and `v2-budget-recheck.log`.
- Next: distinguish approach and transfer clearance failures on the remaining standing bolts, require positive seat evidence before advancing ordered goals, and investigate the peripheral M12 grasp separately.
