# BONES box-attachment pilots (rescued 2026-08-27)

Origin: the parent repo's untracked `HOI_real2sim2real/scripts/` — the
pre-HOID pilot line that gave object-less BONES motions a box. Rescued here
verbatim for the formal `objectize_bones` stage; none of it is wired into
the production chain yet.

  retarget_bones_bvh.py   BONES BVH -> HU_D04 pilot (recipe now lives in
                          retargeting/run.py; keep for the calibration notes)
  boxfit.py               three-stage box fit: carry-segment detection ->
                          box pose trajectory -> write into the object slot
  onehand_fakebox.py      rigid palm-mount fake box; valid-frame gating
                          (in front of body + no self-collision + height band)
  onehand_grasp.py        v3: ik_pnp grasp geometry + arm IK
  onehand_pilot.py        end-to-end 30-clip pilot with report
  boxify_v10_1h.py/_batch GRAB/ParaHome one-hand boxification (same recipe)
  griplock_box.py         box grip-lock post-process
  footflat.py             foot flattening post-process

Known pathologies from that era (memory: retarget jump taxonomy): first-frame
jumps (fixed by shimming), fade-slope for flips, branch jumps unresolved.
Scene XMLs: retargeting/models/hu_d04/hu_d04_31dof_w_{fakebox1h,fitbox_crate270}.xml.
