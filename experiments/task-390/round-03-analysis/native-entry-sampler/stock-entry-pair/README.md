# Root-custodied native-entry stock example, TRAIN only

The sole historical aligned native case is an autonomous T3/4027 failure
exactly replayed to t100, then a physically different controller reached
the original success. The stock LeRobot dataset factory (PyAV) reads t100
of each original archive. The repair row's actual three images and joint
state are kept together with its actual 50-action teacher command target,
all unpadded and exactly equal to the corresponding raw physical execution.
No image replacement in the training row. Parent remains original failed data.

The original and successful-child cameras are separately archived. Physical
robot state and the camera clock match, but matching decoded pixels are not
assumed; it is not possible to identify codec error versus other residuals.
R5 was loaded once, frozen, and run on both packets with the same two flow
noise seeds and deployed positive prompt. R5 misses the changed left-hand
command on all 50 steps under either camera archive and both seeds. The two
camera conditions' matched 50-step arm prediction delta has RMSE 0.01178
rad; teacher arm RMSE is 0.15459 vs 0.15737 rad. Camera choice did not fix
the missed grip in this one historical case; this is not closed-loop success.

`proof.json` SHA-256 `6a551030374a312d97fe8ec66d67504d5cb1a5faa84ea1f18d0c384dea240401`.
The initial diagnostic failed on the real stock singleton observation history
axis [1,16], corrected in this standalone checker only. No production edit,
optimizer, registration, simulator, held-out result or camera splice.
