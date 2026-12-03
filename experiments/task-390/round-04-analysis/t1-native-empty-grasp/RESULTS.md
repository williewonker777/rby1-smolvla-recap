# New physical R5 TRAIN T1, native-clock empty grasp witness

- Sealed 4040–4044 data: four original successes, original 4040 is a 542-control
  failure. Actual left gripper was commanded closed in all five runs at t100.
  At that genuine 50-step query, measured mean left finger displacement was
  0.007495 mm for 4040 vs 4.75765–5.05362 mm for the four successful parents
  (nominal full open 45 mm per finger). State16 gives mean displacement; it is
  not a contact/force sensor or independently signed finger feedback.
- On the actual source front/left cameras, at 100 the failed bowl is still left
  of the plate and clearly separated from the fingertips, while 4041 holds its
  rim. At 150/200 the failed hand is above the plate with the bowl still off
  it. A prior lift between the sampled cameras is not measurable here.
- Archived runtime FK was reconstructed at all 145 pre/at-handoff observations
  of two genuinely successful same-task recoveries (4035/4039), with maximum
  discrepancy zero. The 4040 archived robot state at t100 admits 40 stock
  windows of sustained commanded closure plus >40 mm retreat (max 176.01 mm).
  At t50/t150/t200 there are zero such windows. A full 442 controls remain at
  t100; the old real successes used 271 and 279 teacher controls from their own
  handoffs, not from this state. This screen does not assert future timing.
- Actual object pose/height/contact data were not logged in the parent numeric
  array. A future repair may attempt only under a separate registration and
  with the unchanged live stock empty-grasp detector (object rise/distances)
  and exact causal original-action replay. No movement or success is claimed
  here, no earlier labels are edited, and the failure stays negative.

Archive SHA256: `proof.json` 37c520e977af696d63b56d748524f36e57836bff4ebd45eae767c77d0488d7b9
and `tcp-clock-proof.json` 87bf083387ba598904f2d1c6dc148edc478315e26dbf9481fbc7ddd3425ac070.
Three CPU checks passed and actual source video sheet inspected. TRAIN only.
