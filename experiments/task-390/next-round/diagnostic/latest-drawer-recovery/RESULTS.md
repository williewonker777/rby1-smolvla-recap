# T4/4030 — repair of a failure from the freshly learned R3 behavior policy

The 516-action R3 autonomous reference stalls at 104.337 mm; original drawer-opening component requires 114.814 mm. Replay independently matched the original at all recorded states. A separate real restarted-at-original-seed trajectory preserves its first 180 applied actions and targets exactly (state error 0). Calibrated grasp/retreat then executes 187 different teacher actions. Original success at observation 367, no additional reset. Actual measured pull was 107.342→131.664 mm. The original horizon failure remains unchanged.

- [Paired 15Hz front-camera comparison](T4-R3-4030-autonomous-vs-restored.mp4)
- [Independent numeric and three-camera qualification](../../pilot-repair-4030-audit.json)
- [Assembly only: physical 803-episode pilot with true latest success](corpus.json)
- [Fresh pilot critic](value/fit-receipt.json) and [fixed equal combination](fixed-ensemble/comparison.json)

No data from screen/confirmation entered this pilot. It includes only 3 of the required 50 current-policy calibration trials and therefore cannot release an actor dataset. The original prior-798 macro MAE is 0.067314. On the shared prior trials, the new 803 primary was 0.072266 and the same fixed equal-weight combination was 0.069566: both outside the preregistered +2% limit in this partial test. The combination reduces degradation without qualifying. Earlier 802 diagnostic was within that one error limit, which illustrates variance across data snapshots, not a stable pass. The actual T4 teacher recording remains valid. Do not change the method/gates or produce a model from these incomplete pilots. 
