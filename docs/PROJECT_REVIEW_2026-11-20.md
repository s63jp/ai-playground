# AI Playground — Project Review (2026-11-20)

**Status:** review document only. No code, curriculum gate, implementation plan, or
existing document was changed. Nothing was moved or merged from the second checkout.
Everything in §6 marked **Recommended** is a proposal awaiting owner approval.

**Sources reconciled:** `README.md`; `docs/specifications/claims-remediation-mission.md`;
`reports/M7_AUDIT_AND_DESIGN_20261118.md`; `reports/M7_0_CONTRACT_FREEZE_20261118_DRAFT.md`;
`reports/M7_0A_ENV_V4_CHANGE.md`; `reports/M7_0B_LOADING_LAW_CHANGE.md`;
`reports/M7_1A_LIMB_STAGES_CHANGE.md`; `reports/M7_1A_S1_GATE.md`;
`reports/B4_GRAVITY_CURRICULUM_DESIGN.md`; `reports/B4_HEAD_FIX_20261118.md`;
`docs/RL_ENVIRONMENT.md`; `docs/ML_LAB.md`; `docs/ML_INTERFACE.md`; `docs/LIVE_TRAINING.md`;
`docs/PHYSICS_EXTENSION.md`; `docs/CLAIMS_MATRIX.md`; `docs/OPERATING.md`; git history
(`git log`, branches `main`, `feature/humanoid-v2`, `feature/m7-s1-limb-training` on origin).

---

## 1. The vision (one integrated system)

AI Playground is **one project**: a laboratory in which autonomous AI agents live in a
real MuJoCo 3D island as articulated humanoids, learn physical skills, keep written
memory, and produce measured evidence about whether experience improves performance.
The neural-network side (ML Lab, brains, training, portability) is part of the same
system and must be integrated into the same architecture, not built as a separate product.

The vision is stated across the mission spec, README and M7 audit. Consolidated:

| # | Capability | Where stated |
|---|---|---|
| V1 | Preserve the 3D island, free exploration, multi-agent shared world, individual identities and memories | Mission §1 "Simulation and evidence" |
| V2 | SHA-256-chained action log, replay, measurable experiment results, provider independence, the structured tool interface | Mission §1; README §5 |
| V3 | Physical body: stand, balance, walk, run, turn, jump/land, fall, detect falls, recover, uneven terrain | Mission §1 "Physical body" |
| V4 | Object interaction: reach, grasp, lift, carry, push/pull, throw, catch | Mission §1 "Object interaction" |
| V5 | Combat and equipment with physical consequences; duels, teams, replay | Mission §1 "Combat" |
| V6 | LLM agents make high-level decisions; physical controllers handle high-frequency control | Mission §1 "Intelligence" |
| V7 | Reinforcement learning trains and improves physical behaviours; reusable skills | Mission §1; M7 audit |
| V8 | Individual limb control → balance / weight shift → coordinated standing → recovery under disturbance → gaits incl. turning → navigation to targets | M7 audit §2 (Jamie's six stages) |
| V9 | Neural Network Studio: visual architecture design, configurable networks, generation, training, save/load, portable `.aipg` packages, transfer of trained brains into other compatible agents, testing and evaluation in the simulation | Owner clarification (this review) + ML_LAB §Overview, `RL_ENVIRONMENT.md` header note ("`.aipg` brain files (B5)") |
| V10 | Brain lifecycle and transfer as core requirements (§3 below) | Owner requirement; M7 audit §3 |
| V11 | Experiments measure whether memory and learning improve performance; forgetting is measured, not assumed | Mission §1; M7 audit §3.3 |

**Owner clarification (recorded):** "Neural Network Studio" means evolving the existing
ML Lab and dashboard ML tab into the fuller brain-development environment. It is not a
separate product and does not replace the existing ML infrastructure (`playground/ml/`,
`playground/rl/`, `playground/rl_live/`, `playground/dashboard/`).

### 1.1 Standing principles (already in the repo; apply to every item below)

- **MuJoCo is authoritative.** No script or agent path writes qpos/qvel (README §5).
- **Contracts are append-only.** Observation extensions append; v3 stays a strict prefix.
  Action extensions append at the end of the joint order (M7 audit §2 "Cross-stage").
- **One env, one reward pipeline, one curriculum mechanism.** Stages are data plus measured
  gates, not forked trainers (M7 audit §2).
- **Gate, then report.** Every sub-milestone gates before the next. Surfaces (dashboard) come last
  (M7 audit §0, §4).
- **Measured, never declared.** Forgetting bands and thresholds come from data (M7 audit §3.3).
- **Protected baselines.** B3, b4_head1 and b4_posture1 are read-only comparison brains
  (`tests/test_protected_baselines.py`, `baselines/manifest.json`).
- **Honest statuses.** `completed / partial / failed`; the agent cannot certify itself (README §5).
- **No silent curriculum edits.** A failing forgetting gate leads to a separate measured
  experiment, not a quiet change (M7 audit §3.3).

---

## 2. Current implementation

Status key: **Built** = implemented and tested per docs; **Partial** = exists with a stated
limit; **Gated** = implemented but its launch is held by a gate; **Not started** = no code.

### 2.1 Simulation, body and agents

| Area | Status | Evidence |
|---|---|---|
| 3D island, MuJoCo world, deterministic stepping, checkpoints, frames | Built | README §1 |
| Box body and articulated humanoid (contact walking, PD joints, recovery, carrying) | Built, with documented limits: no in-place turn, long walks drift, deep leg-fold crumples stay wedged, jump is a payload rocket | README §2; `docs/BUGLOG_2026-11-17.md` |
| humanoid_v2 visual robot shell (visual geometry only; physics identical) | Built | README §2; `assets/humanoid_v2/INTEGRATION.md` |
| 65-tool structured interface, lifecycle statuses, action log hash chain | Built | README §3; `playground/interface/` |
| Skills catalogue (16 skills) and `run_chain` composition | Built | README §3; `playground/skills/` |
| Memory with evidence-gated statuses, audit trail, provenance stamps | Built | `playground/memory/store.py` |
| Multi-agent arena, combat, equipment, human Player pane | Built | README §4; M4/M5 commits |
| Provider-neutral adapters (OpenAI-compatible, Anthropic, policy, external) | Built | `playground/agents/adapters.py` |

### 2.2 Reinforcement learning (locomotion and limb control)

| Area | Status | Evidence |
|---|---|---|
| `rl_env` v4 contract, 68 obs / 15 actions, command block, waist at action 15 | Built | `docs/RL_ENVIRONMENT.md`; commit `9889ffc` |
| Legacy v3 mode, read-only | Built | same |
| Single reward pipeline, curriculum via `set_phase`, reserved stages (disturbance, terrain, navigation with `env_ready=False`) | Built; three stages reserved | `docs/RL_ENVIRONMENT.md` §6 |
| PPO actor-critic trainer, seeded checkpoints (`rl_checkpoint/1`), resume | Built | B3 report; `playground/rl/ppo.py`, `checkpoint.py` |
| Loading law: op tags `fresh / resume / continue_fork / transfer_fork`; fork immutability watch; surgery loader with mandatory round-trip proof, reachable only via `transfer_fork` | Built | commit `60e18e7` (M7-0b); `playground/rl/transfer.py` |
| B3 brain (2,000,896 steps) — playback in the dashboard, read-only | Built | commit `cda7aba` |
| B4 posture-ask lineages (b4_head1, b4_posture1) | Built; protected | `reports/B4_HEAD_FIX_20261118.md` |
| M7-0 contract freeze (command block, append-only promise, surgery spec) | Built | M7-0a/0b reports |
| M7-1a S1 individual-limb ladder (`M7_S1_STAGES`), calibration probe, `limb_tracking` w = 2.0 | Built; **Gated** (see §5, D-2) | `reports/M7_1A_S1_GATE.md`; `playground/rl/curriculum.py` |
| Live neural training in the dashboard (untrained brain learns to walk, pause, save) | Built | `docs/LIVE_TRAINING.md` |
| M7-2 balance / weight shift, M7-3 disturbance and recovery, M7-4 gait ladder and waist unlock, M7-5 navigation, M7-6 registry and `.aipg` | **Not started** | M7 audit §4 |
| B6 demonstration playback for each lineage | Not started (machinery reusable) | M7 audit §5 |
| B7 anthropometry and gravity curriculum | Designed, not started; insertion point undecided | `reports/B4_GRAVITY_CURRICULUM_DESIGN.md`; M7 audit §5 |

### 2.3 ML Lab (the base of the Neural Network Studio)

| Area | Status | Evidence |
|---|---|---|
| Dataset generation from real physics (`playground ml generate`) | Built | `playground/ml/data.py`, `datasets.py` |
| Supervised MLP training (`playground ml train`, configurable `--hidden`, CPU/XPU/auto) | Built | `playground/ml/nets.py`; `playground/cli.py` L519+ |
| Spec validation (`nets.validate_spec`) | Built | `docs/ML_INTERFACE.md` §3 |
| Model registry with versions, `save_model`/`load_model`/`attach` (researcher and agent owners) | Built | `playground/ml/registry.py` |
| Evaluation, leaderboard, closed-loop evaluation | Built | `playground/ml/evaluate.py`, `leaderboard.py`; `tests/test_closed_loop_eval.py` |
| Neural controller as an agent brain (`neural` adapter type) | Built | `playground/ml/controller.py`; `tests/test_nn_lab_stage1.py` |
| Agent-operable `nn_*` tools | Built | `playground/ml/agent_tools.py` |
| Dashboard ML tab (models, predict, train jobs, closed-loop run) | Built | `playground/dashboard/static/app.js`, `server.py` |
| Visual architecture designer | **Not started** | no code or spec |
| Configurable architectures beyond MLP | **Not started** (declared "configurable (MLP default)" in ML_LAB) | `docs/ML_LAB.md` |
| Import/export of brains (`.aipg`) | **Not started** | `docs/ML_LAB.md` §CLI lists `ml export`; not in `cli.py` (see D-5) |
| Learning-from-memory end-to-end (LLM agent train → deploy → verify) | **Not demonstrated** | `docs/ML_LAB.md` limitations; README §10 |

### 2.4 Dashboard and evidence

| Area | Status | Evidence |
|---|---|---|
| One dashboard server, one port (:8765) | Built | commit `1fd6e44`; memory note |
| Live training, checkpoint playback, ML, arena, memory editor, analytics, Player | Built | `playground/dashboard/` |
| Provenance audit of brain vs recorded adapter | Built | `scripts/audit_provenance.py` |
| Real-model 13-agent × 60-minute memory study | Not run (operational run, not pre-recorded) | README §10; `docs/OPERATING.md` |

---

## 3. The brain lifecycle (core requirement)

Owner requirement: brains are first-class, reusable, portable and testable. The lifecycle
below is the target. Each stage shows what exists today.

| Stage | Requirement | Today | Gap |
|---|---|---|---|
| L0 Design | Visual/configurable architecture (widths, depth, activation) validated against the contract | MLP widths only (`--hidden`); RL actor fixed-shape per contract; hidden widths not in checkpoint meta (M7 audit §3.2) | Architecture spec + validator shared by RL and ML Lab; hidden widths recorded in meta |
| L1 Generate | Data from real physics with provenance (ML) or rollouts through the contract (RL) | ML: `ml generate`; RL: `LocoEnv` rollouts | Unified provenance record across both |
| L2 Train | Supervised (ML) and RL (PPO) training with resume | Both exist; separate registries and CLIs | One brain abstraction that either path produces |
| L3 Checkpoint | Hash-verified, contract-fingerprinted | `rl_checkpoint/1` (SHA-256, strict load); ML registry versions | Unify manifest fields |
| L4 Register | Write-once, lineage-tracked, eval-before rows at registration | RL run dirs and lineage convention (80% in place, M7 audit §1.2); B3/b4 protected | Registry as first-class structure (M7-6 planned); `brains/` home proposed but not created |
| L5 Save / load | Load refuses any contract mismatch unless a declared transfer path applies | Strict loader; surgery loader for declared prefixes | Surgery path has round-trip tests on synthetic prefixes only (M7-0b); no real brain transferred yet |
| L6 Export `.aipg` | Package = checkpoint + manifest reproducing `observation_layout()`/`action_layout()` byte-for-byte + lineage + eval rows | Layout functions exist; comments say the `.aipg` manifest "must reproduce" them | Format not designed as a file; no producer, no consumer |
| L7 Import / transfer into an agent | Compatible brain runs as an agent's brain through the tool interface, honouring its operation tag | Closed-loop evaluation of ML-lab models as brains exists; **no path deploys an RL policy into an LLM agent's body** (RL_ENVIRONMENT §7) | Deployment adapter; compatibility check at import |
| L8 Test in simulation | Matched-protocol evaluation, zero-action control, scripted benchmark, forgetting gate | `rl/eval.py` harness; standing/sustained re-evals exist (B4) | Per-brain evaluation records stored in the registry |
| L9 Fork | `resume`, `continue_fork`, `transfer_fork` as three distinct, separately evidenced operations | All three in the loading law (M7-0b); continue and transfer forks not yet run on real brains | Real-brain fork runs with parent-immutability evidence |
| L10 Compare / retire | Compare lineages; tombstone rather than delete | Compare: benchmark and leaderboard; tombstone: memory store | Brain-level compare view in the Studio |

**Compatibility rule (recommended to formalise; the pieces exist):** two brains are
interchangeable only if their observation layout, action layout, joint order, PD gains,
rig SHA and hidden widths match. Partial matches are allowed only through a declared
transfer path (surgery) with a round-trip proof. This matches the M7 audit §3.2 and the
loader's existing fingerprint check.

---

## 4. Missing capabilities and their dependencies

Dependency reading: an arrow means "needs". Items within a row can run in parallel.

| ID | Missing capability | Needs | Needed by |
|---|---|---|---|
| M-1 | M7-1 S1 limb control trained and gated | owner launch approval (D-2); S1 gate bands | M7-2 (strictly after, owner decision) |
| M-2 | M7-2 balance / weight-shift stage family | M7-1 closed | M7-3, M7-4 |
| M-3 | M7-3 disturbance hook + recovery | M7-2 (posture baseline); B1 attribution | M7-4 |
| M-4 | M7-4 gait ladder and waist unlock | waist capacity measured against turn loads (M7 audit §6.2) | M7-5 |
| M-5 | M7-5 navigation (target observation, sampling, reward) | M-4; obs append | M-6 |
| M-6 | First full brain-lineage exercise: one `continue_fork` and one `transfer_fork` on the M7-4 walking brain | M-5; registry (L4); surgery on real brain | Forgetting gate record |
| M-7 | Brain registry (write-once, `brains/`) | L3 manifest; L4 design | M-8, M-9 |
| M-8 | `.aipg` export + import with round-trip proof | M-7; L6 format design | L7, Studio export UI |
| M-9 | RL policy deployment adapter into an agent | M-8 or direct checkpoint load; compatibility check | Learning-from-memory experiments |
| M-10 | Unified brain abstraction over ML Lab MLPs and RL actor-critic checkpoints | decision D-4 | Studio UI, cross-type compare |
| M-11 | Studio architecture designer (visual, configurable, validated) | M-10; `nets.validate_spec` extended | Studio training and evaluation UI |
| M-12 | Studio evaluation view (matched protocol, forgetting, compare) | M-7; L8 records | Owner review |
| M-13 | B6 demonstration playback per lineage | M-7 (lineage browsing) | Owner demos |
| M-14 | B7 anthropometry and gravity curriculum | insertion decision D-3 | Owner decision |
| M-15 | Learning-from-memory with an LLM agent (train → deploy → verify) | M-9; ML Lab agent tools | Core project question (README §10) |
| M-16 | Real-model 13-agent memory study | operational run; LM Studio/Ollama availability | Evidence claims |

---

## 5. Discrepancies

These are recorded, not resolved. Nothing was moved or merged.

| ID | Discrepancy | Evidence | Status |
|---|---|---|---|
| D-1 | **2M run not in this checkout.** The memory index names `experiments/rl_live/m7_256_2m_run` (2,000,896 steps). It is absent from `C:\Users\jamie\Projects\ai-playground\experiments\`. `experiments/rl/` here contains only `b3_run1`, `b4_head1`, `b4_posture1`, `baselines`, `m7_256_pilot_001`. | `ls experiments/rl_live` shows only `hv2_viewer_check`; `find` found the run only under `C:\Users\jamie\ai-playground\experiments\rl_live\m7_256_2m_run` and `C:\Users\jamie\ai-playground-backups\preservation_2026-11-20\second_checkout\experiments\rl_live\m7_256_2m_run` | **Decided 2026-11-20:** the copy in the second checkout is authoritative; the preservation backup is its protected reference. Not moved or merged. |
| D-2 | **Launch gate: documentation vs code.** `reports/M7_1A_S1_GATE.md` §5 says the S1 launch is "STILL CLOSED pending authorization" and names `M7_S1_PROVISIONAL`. That name now appears only in comments. The code's `m7_s1_launch_block_reason()` checks only that `w` lies in the measured window; with w = 2.0 it returns `None`, so the launcher is not blocked. | `playground/rl/curriculum.py` L145–147, L216–226; `scripts/rl_ppo.py` L167–168 | **Decided 2026-11-20:** S1 launch is NOT authorised. Investigated in §8.1: the launcher passed because the code gate was changed on 2026-11-19 without updating the gate report. **Fix implemented 2026-11-20:** `M7_S1_LAUNCH_AUTHORISED = False` checked first; tests updated; gate report §5 annotated. Targeted tests pass (43 S1/RL tests; RL-keyword subset all pass). |
| D-3 | **Branch of record.** The memory note says the M7 work is on `feature/m7-s1-limb-training` and a PR is being opened manually. The checked-out branch is `feature/humanoid-v2`; `feature/m7-s1-limb-training` exists on origin at `1fd6e44`, which is already in this branch's history. | `git branch -a`; `git log`; §8.2 | **Decided 2026-11-20:** `feature/humanoid-v2` is the integration branch. No switching or pushing. |
| D-4 | **Two model registries.** ML Lab (`playground/ml/registry.py`, `experiments/ml/`) and RL checkpoints (`playground/rl/checkpoint.py`, `experiments/rl/`) use different formats, owners, and CLIs. The ML_LAB claims a single registry layout `experiments/ml/researcher|nn/`. | `ml/registry.py`; `rl/checkpoint.py`; `docs/ML_LAB.md` "Registry Layout" | **Decided 2026-11-20:** one unified logical registry; internal formats are not forced to match. Proposed design in §8.3, awaiting approval. |
| D-5 | **ML_LAB documents commands the CLI does not have.** ML_LAB lists `ml inspect`, `ml export`, `ml list`, `ml show`, `ml devices`, `ml evaluate --model`, `ml generate --spec`. `cli.py` exposes `ml` with ops `status, generate, train, list, evaluate, controller` and flags `--name`, `--dataset`, `--inputs`, `--target`, `--hidden`, `--epochs`, `--device`. ML_LAB itself says it describes "per interface contract". | `playground/cli.py` L519–530; `docs/ML_LAB.md` CLI section | **Decided 2026-11-20:** docs will be corrected to match the CLI, later. Full comparison in §8.4. |
| D-6 | **RL_ENVIRONMENT says no deployment path exists for neural policies, while the README says trained networks run as agent brains.** The README and `dashboard/server.py` (~L925, ~L972) describe running a trained network as an agent's brain. Those paths appear to use ML Lab models (`ml/controller.py`); RL checkpoints do not appear to have that path. | `docs/RL_ENVIRONMENT.md` §7; `README.md` §4 and §10; `dashboard/server.py` | Open. Needs a check: which brain types the closed-loop path accepts. |
| D-7 | **`LIVE_TRAINING.md` says trainer modules are "absent on this branch" and B3 must merge to main.** Current code contains `playground/rl/ppo.py` and tests reference live-training B3. The text looks stale. | `docs/LIVE_TRAINING.md` §7; `playground/rl/ppo.py` | Open. Likely stale text; confirm before editing. |
| D-8 | **Second checkout holds M7 work that main lacks** (memory note). The second checkout is `C:\Users\jamie\ai-playground`. | memory index; `ls` | Open. Not merged, per owner instruction. |
| D-9 | **Test counts.** README cites 789 passed / 3 skipped / 792 collected. This review did not run the suite. | README §9 | Not verified in this review. |
| D-10 | **"Neural Network Studio" term** appears in the owner's brief but in no repository document before this review. The closest existing items are the ML Lab and the dashboard ML tab. | repo-wide search | Resolved by owner clarification (§1). Recorded so future docs use the term consistently. |

---

## 6. Recommended development sequence

### 6.1 Already approved (from the repo's record and the owner's stated rulings)

These are decisions the owner has already made, per the documents. They are not
changed by this review.

- **A-1** Three distinct transfer operations: `resume`, `continue_fork`, `transfer_fork`,
  never presented as interchangeable; each with its own evidence (M7 audit §3.2, owner ruling 2026-11-18).
- **A-2** M7-1 and M7-2 are strictly separate; the M7-1 gate must pass and close before any M7-2 lineage (M7 audit §4).
- **A-3** Surfaces (dashboard) come last in each sub-milestone (M7 audit §0, §4).
- **A-4** M7-0 contract freeze and its approved design (M7-0a/0b implemented, commit `60e18e7`).
- **A-5** B3, b4_head1 and b4_posture1 are protected read-only comparison brains.
- **A-6** Calibrated limb-tracking coefficient `w = 2.0` is validated within `[0.75, 5.18]` (M7-1a gate report); **launch remains an owner decision** (D-2).
- **A-7** Single env, single reward pipeline, single curriculum mechanism; no forked trainers.

### 6.1a Owner decisions, 2026-11-20 (second round)

These are approved by the owner. They supersede the recommendations in §6.2 where they differ.

- **A-8** Resolve architecture and discrepancies before further development.
- **A-9** Complete the foundational humanoid learning stages, and continue the movement curriculum.
- **A-10** Establish one unified logical brain registry supporting different brain types through their existing loaders and formats.
- **A-11** Establish the brain abstraction before implementing the portable `.aipg` format.
- **A-12** Demonstrate save, reload, transfer, continue-fork and evaluation using a real trained brain.
- **A-13** Evolve the existing ML Lab and dashboard ML tab incrementally into the full Neural Network Studio (no separate product).
- **A-14** Demonstrate the complete brain lifecycle across compatible agents.
- **A-15** S1 launch is **NOT authorised**. The documented-closed versus actual-open discrepancy must be investigated and resolved (§8.1 done; fix awaits approval).
- **A-16** One unified logical brain registry. ML and RL brains are not forced into identical internal formats.
- **A-17** The 2M run in the second checkout is authoritative, with the preservation backup as its protected reference. Do not move or merge it.
- **A-18** `feature/humanoid-v2` remains the current integration branch. Do not switch branches or push.
- **A-19** Preferred B7 sequence: after M7-2 balance and weight shifting, before M7-3 disturbance recovery. Not implemented yet.
- **A-20** D-5 documentation must eventually reflect the actual CLI.

### 6.2 Recommended (not yet approved; for owner decision)

- **R-1 (now, documentation only):** resolve D-2 (is S1 launch authorised?), D-4 (one or
  two registries?), D-5 (correct ML_LAB or the CLI).
- **R-2 Decide the brain abstraction (D-4 / M-10) before writing `.aipg`.** A single manifest
  covering ML Lab MLPs and RL checkpoints avoids two export formats.
- **R-3 Move the brain registry (M-7) earlier than M7-6.** The registry is needed to record
  M7-1 and M7-2 lineages correctly; M7-6 currently comes last (M7 audit §4). This changes
  the order of the B5 `.aipg` fold-in, not the design.
- **R-4 Keep the M7 ladder as approved** (M7-1 → M7-2 → M7-3 → M7-4 → M7-5), with each gate
  closed before the next, and the waist capacity measurement before the waist unlock (M7 audit §6.2).
- **R-5 Run the first real transfer exercise early:** after M7-1 closes, run a `transfer_fork`
  of the S1 brain into the S2 contract and a `continue_fork` with parent SHA evidence. This gives
  L9 real evidence before M7-5.
- **R-6 B7 placement, decided 2026-11-20:** after M7-2 and before M7-3. Not implemented.
  The design doc already supports either.
- **R-7 Studio work last.** Architecture designer (M-11) and evaluation view (M-12) start only after
  L3–L8 have real records. The dashboard ML tab extends what exists; it is not replaced.
- **R-8 Learning-from-memory experiment (M-15)** after M-9 (RL deployment adapter) and M-8 exist,
  with the operational 13-agent study (M-16) as its evidence run.

### 6.3 Proposed order (recommendation; revised by §6.1a and §9)

| Step | Work | Gate to proceed |
|---|---|---|
| 0 | Owner decisions D-2, D-4, D-5, D-3 | Owner approval |
| 1 | M7-1 S1 training run (fresh lineage, `--operation fresh`) | M7-1 gate bands (`M7_1A_S1_GATE.md` §4) |
| 2 | Brain manifest and write-once registry for protected lineages (read-only) | Protected-baseline tests pass; SHA unchanged |
| 3 | Real `transfer_fork` and `continue_fork` on the S1 brain | Round-trip proof; parent immutability; forgetting record |
| 4 | M7-2 balance / weight shift (separate lineage) | M7-2 gate |
| 5 | `.aipg` export and import with round-trip proof | Export → import → identical outputs on shared slice |
| 6 | M7-3 disturbance and recovery | Recovery grid |
| 7 | Waist capacity measurement, then M7-4 gait ladder | Capacity gate, then speed/turn fixtures |
| 8 | RL deployment adapter into an agent (M-9) | Compatibility check; agent runs the brain through the tool interface |
| 9 | M7-5 navigation; B6 demonstrations | Stop-distance gate; playback |
| 10 | Studio: architecture designer, evaluation and compare views on the dashboard ML tab | Owner review |
| 11 | LLM learning-from-memory run and 13-agent study | Operational evidence |

Steps 2 and 5 can run beside M7-2 and M7-3 because they touch the registry and export code,
not the environment or reward. Steps 0 and 1 are blocking.

---

## 7. Open questions for the owner

1. Is the S1 launch authorised? (D-2) — the gate report says no; the code allows it.
2. One brain registry, or keep ML and RL separate with a shared manifest? (D-4)
3. Which location is authoritative for the 2M run? (D-1) Confirm before any move.
4. Is `feature/humanoid-v2` or `feature/m7-s1-limb-training` the integration branch? (D-3)
5. Where does B7 go: after M7-2 or after M7-5? (R-6)
6. Is the rig extension for sideways arm raise (abduction) wanted? (M7 audit §6.1, unresolved)

---

## 8. Investigation findings (read-only, 2026-11-20)

No code, gate, checkpoint, database, baseline or branch was changed. No training or playback was started. Findings come from reading source, git history and documents; no command that writes was run.

### 8.1 D-2: why the S1 launcher passes despite the documented closed gate

**Mechanism (current code).**
- `playground/rl/curriculum.py` L213–226: `_M7_S1_W_WINDOW = (0.75, 5.18)` and `_M7_S1_W = 2.0`. `m7_s1_launch_block_reason()` returns `None` when `w` lies in the window. With the shipped value, it returns `None`.
- Launch paths that call it:
  - `scripts/rl_ppo.py` L166–170: checked only when `--stages m7_s1` is given.
  - `playground/rl_live/session.py` L186–192: checked for objectives with `s1`.
  - `playground/rl_live/interop.py` `m7_s1_limb_ladder` L105: no check of its own; it relies on the session's check.
- Grep found no other constructor of the S1 ladder. `playground/rl/s1_eval.py` only reads the stages.

**History.**
- `cf18ad3` (2026-11-19 12:05 UTC): `M7_S1_PROVISIONAL = True` as a boolean. This matches `reports/M7_1A_S1_GATE.md` §5 ("STILL CLOSED pending authorization"). The gate report's last commit is `cf18ad3`.
- `a514d9f` (same day, "M7-1a S1 on the main dashboard + playback migrated"): removed the boolean and replaced it with the window check. Its comments say the gate is "SATISFIED by recorded calibration evidence … not removed".
- The gate report was never updated. Its §5 still describes the closed state.
- `tests/test_rl_m7_s1_stages.py` `test_s1_launch_gate_cleared_when_calibrated` asserts `None`. A second test monkeypatches `_M7_S1_W` to check that an out-of-window value blocks.

**Conclusion.** The closed state was superseded in code deliberately, but without a recorded owner decision and without updating the report. Under the owner's 2026-11-20 decision (A-15), the current code would allow `scripts/rl_ppo.py train --stages m7_s1` and the dashboard S1 objectives to start training. This was confirmed by reading the code only; the launch was not run.

**Smallest safe correction (proposed, not implemented).**
1. Add one explicit constant in `playground/rl/curriculum.py`, e.g. `M7_S1_LAUNCH_AUTHORISED = False`.
2. Check it first in `m7_s1_launch_block_reason()` and return a reason such as "S1 launch not authorised by the owner (decision 2026-11-20)". Keep the window check second.
3. Both the CLI and the live session already route through this function, so one change covers both paths.
4. Tests: `test_s1_launch_gate_cleared_when_calibrated` should assert the new blocked reason. Tests that exercise S1 training (`tests/test_rl_m7_s1_stages.py`, `tests/test_rl_s1_pipeline.py`, `tests/test_rl_live_rest.py`) need to monkeypatch the authorisation constant. Their exact impact has not been checked by running them.
5. Correct the gate report §5 to state the decided status.

This changes a gate, so it needs your approval before implementation.

### 8.2 D-3: branch of record

| Ref | Position | Fact |
|---|---|---|
| Current branch `feature/humanoid-v2` | `088bd8b` | 42 commits ahead of `main`; 0 behind. 2 commits ahead of `origin/feature/humanoid-v2` (`088bd8b`, `95e2d83`), not pushed. |
| `origin/feature/humanoid-v2` | `801bc11` | Behind local by those 2 commits. |
| `origin/feature/m7-s1-limb-training` | `1fd6e44` | Ancestor of the current branch (it is in this branch's history). |
| Second checkout `C:\Users\jamie\ai-playground` | branch `feature/m7-s1-limb-training` at `1fd6e44` | Matches origin. This is where the memory note's branch name applies. |
| `main` | `0348f95` | Does not contain `1fd6e44` or `801bc11`. The M7/humanoid work is on feature branches only. |

- The M7 audit's reference to `main` at `cda7aba` is historical; `main` has since moved.
- **Decided (A-18):** `feature/humanoid-v2` is the integration branch. Nothing has been switched or pushed. The two unpushed commits are noted for the owner's awareness only.
- D-3 was in the review's §5 and was missing from the list you received. It is now restated here.

### 8.3 D-4: proposed architecture for one logical registry

**Current stores (unchanged; loaders stay as they are).**
- **ML Lab:** `experiments/ml/datasets/<name>.json`; `experiments/ml/models/<owner>/<name>/v<k>.json` (JSON with spec, state_dict, normaliser, metrics, dataset hash). Each file carries a `content_sha256` over the whole body. Loader: `Registry.load_model` (`playground/ml/registry.py`), and `make_controller_adapter` (`playground/ml/controller.py`). Agent-scoped models live under the agent memory root.
- **RL:** `experiments/rl/<run>/ckpt_*.json`, format `rl_checkpoint/1`, with `content_sha256`, contract fingerprints (obs, action, joint order, PD gains), optimiser and RNG state. Loader: `load_checkpoint` (strict) and the surgery path in `playground/rl/transfer.py`. Lineage is held by run directories and `progress.jsonl`.
- **Protected reference:** `baselines/manifest.json` (manifest_version 3) already holds content hashes and file lists for B3 and B4, enforced by `tests/test_protected_baselines.py`.
- **Not reusable:** the SQLite `checkpoints` table holds physics world-state checkpoints, not brains.

**Proposal.**
1. **The registry is a derived index over the existing artifacts.** Each artifact stays in its own store, in its own format. The index is rebuildable by scanning, and deleting it loses nothing.
2. **One manifest per brain** (`brain_id`, one JSON file each), stored separately from the artifacts. It holds:
   - `brain_type`: `ml_mlp` or `rl_actor_critic`
   - `artifact`: store and path, plus the artifact's own `content_sha256`, read and not recomputed
   - `contract`: for ML, the spec inputs, target and hidden widths; for RL, `contract_version`, dimensions, fingerprints and hidden widths
   - `lineage`: `parent_brain_id`, `parent_sha256` and an op tag (`fresh`, `resume`, `continue_fork`, `transfer_fork`, or `ml_train`)
   - `status`: `protected`, `active` or `archived`
   - `eval_rows`: appended evaluation records
   - `owner` and `scope`
3. **Dispatch, not conversion.** `registry.load(brain_id)` calls the existing loader for its type: `Registry.load_model` for ML, `load_checkpoint` for RL. The same dispatch serves the "run as an agent's brain" path.
4. **Write-once.** A manifest is never overwritten. Evaluation is added as new records, not in-place edits.
5. **Verify.** `verify` re-hashes each artifact and compares it with the recorded hash. Protected brains are checked against `baselines/manifest.json`.
6. **Compatibility.** `compatible(a, b)` compares contract fields only within the same `brain_type`. Cross-type transfer is refused until a declared path exists. Within RL, the existing fingerprint rules apply.
7. **Location (owner decision needed).** Options: `experiments/brains/` (untracked, like other run data), or a tracked `brains/` folder as the earlier M7 audit proposed. This proposal does not choose.
8. **Phasing:**
   - (a) a read-only indexer over the existing ML artifacts, RL checkpoints and baselines, with no writes to existing files;
   - (b) manifest creation for new runs only;
   - (c) dispatch load;
   - (d) evaluation records.

### 8.4 D-5: documented versus implemented CLI

Comparison by reading `playground/cli.py` (ML subcommand, L519–541 and dispatch L327–420) against `docs/ML_LAB.md`, `docs/ML_INTERFACE.md` §3.5, `docs/OPERATING.md` and `README.md`.

**Implemented `ml` ops:** `status`, `generate`, `train`, `list`, `evaluate`, `controller`.
**Implemented flags:** `--name`, `--dataset`, `--n`, `--seed`, `--inputs`, `--target`, `--hidden`, `--epochs`, `--device` (cpu, xpu, auto; default cpu), `--owner`, `--scope` (researcher, agent), `--task`, `--version`, `--fresh`, `--closed-loop`.

| Documented | Where | Implemented | Status |
|---|---|---|---|
| `ml generate --spec SPEC --output DIR` | ML_LAB §Data Generation, §CLI | `ml generate --name N [--n --seed --scope --owner]` | Mismatch: no `--spec`, `--output`, `--sessions`. Generates the throw dataset only. |
| `ml inspect --data DIR` | ML_LAB §CLI | — | Missing |
| `ml train --spec SPEC --data DIR [OPTIONS]` | ML_LAB §CLI, OPERATING | `ml train --dataset NAME --name MODEL …` | Mismatch: no `--spec` or `--data`; `--name` also required |
| `ml train --spec … --experiment … --tags …` | ML_LAB (example L78–82) | — | Missing: `--experiment`, `--tags`, `--device` as W&B-style tracking |
| `ml evaluate --model MODEL --data DIR` | ML_LAB §CLI, §Evaluation | `ml evaluate --name M [--version K] [--fresh N] [--closed-loop]` | Mismatch: no `--model`, `--data`, `--mode`, `--sessions`, `--agent` |
| `ml list` | ML_LAB, OPERATING, ML_INTERFACE §3.5 | `ml list [--owner X]` | Matches |
| `ml show MODEL` | ML_LAB §CLI | — | Missing |
| `ml export MODEL --output FILE` | ML_LAB §CLI | — | Missing (this is the `.aipg` gap, B5/M-8) |
| `ml devices` | ML_LAB §CLI, OPERATING §293 | — | Missing. Closest: `ml status` (torch status JSON) |
| `ml status` | README §8, ML_INTERFACE §3.5 | `ml status` | Matches |
| `ml generate --name N --n 1500 --seed 7` | ML_INTERFACE §3.5 | same | Matches |
| `ml train --dataset N --name M --inputs … --target … [--hidden] [--epochs] [--device]` | ML_INTERFACE §3.5 | same | Matches. Default device differs in docs (auto listed first) from code (cpu). |
| `ml evaluate --owner researcher --name M [--version K] [--fresh 200] [--closed-loop]` | ML_INTERFACE §3.5 | same | Matches |
| `ml controller --name M` | ML_INTERFACE §3.5 | `ml controller` with `--name`, `--task` (default throw_height) | Matches on op and `--name` |
| `ml generate --dataset throws --agent agent_001` | README L409 | `--agent` does not exist; use `--owner` and `--scope agent` | Mismatch |
| `ml train --dataset throws --device xpu` | README L410 | valid, but `--name` also required | Partial |
| `playground datasets` | README L411 | `datasets` subcommand | Matches |

**Summary.** Of the ML commands in ML_LAB, 6 are missing or differ in shape (`inspect`, `show`, `export`, `devices`, `generate --spec`, `evaluate --model/--data`). Of the commands in ML_INTERFACE §3.5, all match. README L409 uses a flag that does not exist. Correction is deferred (A-20); the fix is documentation-only.

---

## 9. Decisions and sequence (status after 2026-11-20 owner review)

**Approved (A-8 to A-20):** see §6.1a.

**Recommended revised order (not yet approved; for the owner to confirm):**

| Step | Work | Gate to proceed |
|---|---|---|
| 0 | Approve the §8.1 authorisation fix (D-2) and the §8.3 registry design (D-4), and choose the registry location | Owner approval |
| 1 | Registry phase (a): read-only index over existing ML, RL and baselines artifacts. Touches no trainer or env code, so it can run while the S1 launch stays closed | Index rebuilt and verified; protected baseline hashes unchanged |
| 2 | Brain abstraction and dispatch (phases b–c) | Dispatch loads each existing brain type through its own loader |
| 3 | Real-brain lifecycle demonstration: save, reload, `continue_fork` and evaluation of a real trained brain. Use a fork of a protected brain (for example the B3 2M brain or `b4_posture1`), never the protected files themselves | Parent SHA unchanged; eval rows recorded |
| 4 | `.aipg` export and import (M-8), after steps 2–3 | Round-trip proof: identical outputs on the shared slice |
| 5 | Authorised M7-1 S1 launch, once step 0 is done | M7-1 gate bands (`reports/M7_1A_S1_GATE.md` §4) |
| 6 | M7-2 balance and weight shift (separate lineage) | M7-2 gate |
| 7 | B7 anthropometry and gravity curriculum (A-19) | Owner-approved B7 design |
| 8 | M7-3 disturbance and recovery | Recovery grid |
| 9 | Waist capacity measurement, then M7-4 gait ladder | Capacity gate, then fixtures |
| 10 | M7-5 navigation; `transfer_fork` of a walking brain into a new contract | Stop-distance gate; forgetting record |
| 11 | Studio: incremental additions to the ML Lab and dashboard ML tab | Owner review of each addition |
| 12 | Cross-agent lifecycle demonstration (A-14) | Same brain driving two compatible agents, with evidence |

Step 1 is the only item that can start now without touching the movement curriculum.

---

## 10. Questions still open for the owner

1. Registry location: `experiments/brains/` or a tracked `brains/` folder? (§8.3 item 7)
2. Approve the authorisation constant in §8.1, so it can be implemented?
3. Confirm the revised order in §9, in particular whether step 1 (the registry index) may start before the S1 launch decision.

*This review was written without changing curriculum gates, implementation plans, source code,
or existing architecture, and without starting development. The only file created is this document.*
