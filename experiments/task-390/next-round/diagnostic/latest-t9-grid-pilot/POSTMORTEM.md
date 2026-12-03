# T9/4034 physical grid intervention: valid negative

The failed TRAIN parent was replayed exactly for 100 commands (audit state error 0), then the registered teacher physically ran 944 commands. The original task did not succeed; do not place these commands into any positive actor pool, and do not repeat this consumed intervention. The following reads the measured child `execution.npz` and signed `physical-audit.json`, not the evaluation cohort.

- The open/approach/grasp/lift/carry/place stages moved the bowl up by 165.9 mm. The measured `inside` geometry flag is true from action 243 (during carry, not yet settled) through 344.
- During the generic `bowl:release_up` stage, from 343 to 344, the drawer moves from 173.052 to 180.725 mm and the bowl moves 13.79 mm. At 345 the bowl loses 34.32 mm in height, and `inside` becomes false. At 357 the no-deposit guard stops the teacher rather than closing an empty drawer. No drawer-close command is recorded.
- This localizes the lost-placement failure after a working pick and during withdrawal. It does not identify the exact contact or prove that a different trajectory succeeds. No force/rotation telemetry exists for this comparison.

Future narrow test on a **fresh, actually failed TRAIN parent** only if measured entry transfers: keep the qualified pick/place target, replace the immediate 0.10 m vertical withdrawal with a no-withdrawal hold and 15 actual samples of in-drawer/drawer stability before any guarded retreat/close. Register before a physical trial. A failure during the hold and a failure during retreat are different outcomes. This does not change this negative result or authorize a launch.
