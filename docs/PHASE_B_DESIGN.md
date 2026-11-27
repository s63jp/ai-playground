# Phase B — Humanoid Learning Curriculum: Design Record (in-repository copy)

**Status:** Design record for Phase B. Nothing described here as proposed is implemented yet.

**Created:** 2026-11-27, under milestone **M-B1** (execution class **DOC**), approved by the owner.

## 1. Where the controlling specification lives

The controlling Phase B specification is the **rev 3 document set**. It is kept **outside this repository**, in `C:\Users\jamie\audit_recovery_20261122\phase_b_kickoff_20261125\`:

| Document | SHA-256 |
|---|---|
| `PHASE_B_IMPLEMENTATION_SPEC_rev3.md` | `0a123b848f3115670df3106a199eff2b090a1db9088fc33fb076aa9b14d005af` |
| `PHASE_B_CAPABILITY_GATE_MATRIX_rev3.md` | `924f4b0002ff3a0e3464c759612beebdecb72efaca45acf02af524a4ef95f66f` |
| `PHASE_B_DECISIONS_D1_D12_rev3.md` | `8426452a6863a764f1d95e45ab34e2e4b875de868d8955b0568591a6f3a180de` |
| `PHASE_B_MILESTONE_PLAN_rev3.md` | `9ed9190b296d6e87ae5aeeccf307d3f596120fbe863077c19a3a8d519f38c5d7` |
| `REV3_CHANGELOG.md` | `809462f709f99282f1b64a6eefec72f60c577b6367618a8eff18f948922ef199` |
| `REV3_CROSS_DOCUMENT_AUDIT.md` | `f699b7a42767e916de06b5ad3ce4de61b39cebd4005c9e3bcde0a0c46bbb0a40` |
| `SHA256SUMS.txt` (manifest of the six above) | `279e1e3988fbe3dd0415c86dff0def62e32da96c5f120fbf4d080310bc3393b2` |

**If this file disagrees with those documents, the rev 3 documents win.** This file summarises them; it does not amend them.

Owner decisions are recorded in the same folder:
- `M-B0_DECISION_RECORD.md`;
- `PA-COMMIT_RECORD.md`.

## 2. Naming
- **B3 and B4** refer only to the protected comparison brains `baselines/b3_run1`, `baselines/b4_head1` and `baselines/b4_posture1`.
- Curriculum stages are **PB0–PB8**.
- Milestones are **M-B0…M-B16**; "M-B" means "milestone, Phase B" and never refers to a brain.

## 3. Curriculum (summary of rev 3)

| Stage | Kind | Capability |
|---|---|---|
| PB0 | measurement readiness (**not** a learned capability) | condition families, diversity, calibrated and sealed bands, validity triads, evidence reader, noise floor |
| PB1 | learned | independent control of each limb: holds, transitions and isolation of the other limbs |
| PB2 | learned | controlled limb trajectories with correct mechanics |
| PB3 | learned | head and neck, trunk, posture during limb motion, and a final all-limbs coordination gate |
| PB4 | learned | weight shifting using the limbs |
| PB5 | learned | whole-body balance with standing assistance withdrawn step by step |
| PB6 | learned | recovery from controlled disturbances |
| PB7 | learned | walking fundamentals: foot lift, placement, single step, rhythm, coordinated steps |
| PB8 | learned | progressive locomotion (speeds are proposed design targets only, owner decision OD-1) |

**Principles fixed by rev 3:**
- Progression depends on demonstrated capability, never on step counts.
- Every learned-capability gate must pass a validity triad: a reference controller passes, zero action fails, and an untrained policy fails.
- Holding a steady pose alone never passes a movement gate.
- Neutral standing is a non-degradation check, not evidence of balance.
- Only independently **confirmed** results satisfy a prerequisite; a development pass is not a confirmation (decision D10).

## 4. Execution discipline
Every milestone and every step has exactly one execution class and needs its own explicit owner approval. Nothing is inherited from an earlier approval.

| Class | Covers |
|---|---|
| DOC | documentation only |
| CODE | source and tests, pure synthetic tests only |
| SIM | env construction or stepping, no optimiser updates |
| SEAL | condition sets and bands |
| REVIEW | reading, decisions, reports |
| TRAIN | one approved run |

**Constructing `LocoEnv` or `PhysicsWorld` is simulation:** `PhysicsWorld` construction runs a 0.6 s `mj_step` settle (`playground/world/physics.py:523-525`).

## 5. Correction to `reports/M7_1A_S1_GATE.md` §5 (DEF-17)
That historical report's §5 still describes the S1 launch gate through a flag named `M7_S1_PROVISIONAL`. The report already carries an annotation saying the gate was corrected. **The code has no such flag.** The actual gate is `M7_S1_LAUNCH_AUTHORISED` in `playground/rl/curriculum.py`, checked first by `m7_s1_launch_block_reason()`, with the calibration-window check second.

`M7_S1_LAUNCH_AUTHORISED` is **False** and, under rev 3 decision D1, stays False permanently for the frozen `m7_s1` ladder. Phase B training is planned on a new ladder (`m7_pb`, decision D2), with its own launch control.

By owner decision **OD-2**, the historical report is left unchanged and this correction is recorded only here.

## 6. Provenance defects in the existing S1 thresholds
These are recorded findings, not fixes. The probes and evaluators are unchanged.

- **DEF-3 — S1 bands come only from ±0.35 rad holds.**
  - The P2 PD-reference script (`C:\Users\jamie\ai-playground-audit\m7_p2_pd_reference.py`) builds its summary by iterating the single-seed ±0.35/±0.7 `cases`, then the ±0.35-only `repeatability` rows.
  - The second loop **overwrites** each joint's entry, so the band (2 × the surviving worst-window error) reflects ±0.35 holds only.
  - S1 nevertheless commands ±0.7 rad, where the measured P2 errors were up to about twice as large.
- **DEF-4 — the band and the score use different statistics and windows.**
  - The bands use the worst-window error over the last 30 of 50 hold windows, one joint commanded from neutral with a constant action.
  - `playground/rl/s1_eval.py` scores the **mean** error over whole holds, settling included, with the whole limb group commanded.
- **DEF-12 — the probe paths are not reproducible from this checkout.**
  - `reports/m7_s1_probe.py` resolves the P2 data to a path that does not exist from this repository.
  - The P2 script imported code from a different checkout, so the exact code version that produced P2 cannot be established from this repository (rev 3 U-5, resolved by supersession in calibration).

### U-1 — Standing assist vs S1 target range (unresolved)
- With `upright_assist = w`, the PD targets of `spine_L2`, both hips and both knees are scaled by (1 − w) (`playground/rl/env.py:791-799`).
- At the S1 setting w = 0.6, the reachable PD target is ±0.6283 rad, while S1 commands ±0.7 rad. That is a shortfall of at least 0.0717 rad in the target itself, before any load effects.
- P2 appears to have been measured without assist. This is inferred, not verified, because of DEF-12.
- **No existing S1 threshold is treated as valid for Phase B.**
- Resolution needs approved calibration probes (rev 3 M-B6, P-1…P-4) and then owner decision D4.

## 7. Owner decisions so far (M-B0, 2026-11-27)

| ID | Decision |
|---|---|
| OD-2 | Correction recorded in this document only; the historical gate report is untouched. |
| D10 | Confirmation semantics accepted as recommended. p and K are set at M-B7.1. |
| ER-1 | Phase A signed off and committed (`41a1701`). Open items carried forward: the D6 SACL audit; the full suite is not training-free; D8. |
| ER-2 / ER-3 | A versioned test guard in `tests/` (to be built in M-B2) detects MuJoCo model loading, `mj_step`, `backward`, `Optimizer.step` and `save_checkpoint`. The rule against code-milestone tests importing MuJoCo applies to direct imports; the runtime guard is the binding control. |

All other decisions (D1–D9, D11, D12, OD-1, OD-3–OD-5, ER-4–ER-8) remain open.

## 8. Phase A execution-restriction record (D8)
Phase A's deviation **D8** is part of the project record and is **not** amended here. See `C:\Users\jamie\audit_recovery_20261122\phaseA_closeout_20261123\DEVIATIONS.md` and `TRAINING_AUDIT_NORMAL_RUN.md`.

D8 records that Phase A full-suite runs performed real optimiser updates and MuJoCo physics stepping despite the intended execution restriction. Phase B's test policy (rev 3 milestone plan, rule R4) exists to prevent that from recurring.
