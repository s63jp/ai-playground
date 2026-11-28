# AI Playground — Brain Lifecycle Design

**Status:** DESIGN ONLY. Nothing in this document is implemented. Each milestone that follows needs its own owner approval.
**Date:** 2026-11-20 (revision 3: Q1–Q6 approved; baseline trust anchor added; registry lock specified; still design-only)
**Builds on:** the read-only registry committed as `360d73b` (`playground/brains/`), the B3 checkpoint format (`playground/rl/checkpoint.py`, `rl_checkpoint/1`), the transfer-fork surgery (`playground/rl/transfer.py`), and the ML registry (`playground/ml/registry.py`).

**Scope note:** the request for this design was cut off after "Show how the existing ML" in Part 5. Part 5 below covers the ML and RL integration points that exist in the code. Tell me if you wanted something different there.

---

## 0. Ground rules that every part must respect

1. **Native artefacts are not re-encoded.** An ML model stays `experiments/ml/models/<owner>/<name>/v<k>.json`. An RL checkpoint stays `rl_checkpoint/1` JSON. The registry and `.aipg` wrap these bytes; they never convert them into a shared tensor format.
2. **Existing loaders and writers are the only way weights enter or leave memory.** `checkpoint.load_checkpoint` (strict), `transfer.surgery_transfer` (prefix-subset surgery) and `ml.registry.load_model` are the sole loaders. New operations call them; they do not reimplement them.
3. **Artefacts are immutable once registered.** The registry records each artefact's file hash at registration. Any change is a new artefact, a new brain, and a new manifest.
4. **Identity is not a file name.** A brain has a permanent identity, separate from its path, its version number and its content hash.
5. **Protected brains stay protected.** `baselines/` and the B3/B4 reference brains are read-only. They may be *registered* (a manifest in `experiments/brains/`) but never moved, rewritten or re-sealed.
6. **Rejection is the default.** An incompatible load or transfer is refused with a named reason. Nothing is silently truncated, padded or reshaped unless a documented rule applies.

---

## Part 1 — Registration

Registration is the act of giving an existing artefact a permanent place in the unified registry. It writes exactly one new file, a manifest. It never touches the artefact.

### 1.1 Identity

| Field | Meaning | Rule |
|---|---|---|
| `brain_uid` | Permanent identity of one trained weight state | UUIDv4, assigned once at registration. Never reused. |
| `brain_id` | Human-readable slug, as in the current registry | Unique within the registry; may be reassigned only by writing a new manifest (old one remains). |
| `lineage_id` | The training lineage this brain belongs to | Shared by every brain in one run/fork chain. Assigned when a lineage starts. |
| `artefact_sha256` | SHA-256 of the artefact file bytes | Identifies the bytes. Two brains with equal bytes are the same weights. |
| `content_sha256` | The artefact's own internal seal | Already present in both ML and RL formats. |

A **brain** is one weight state. Training a checkpoint produces a new brain with a new `brain_uid`, even if the lineage is the same. This keeps the lineage graph exact: each node is one artefact.

### 1.1a Brain identity and training identity

Two identities are kept separate, because they change at different times.

**Brain identity (artefact identity): `brain_uid`.**
- Identifies one weight state together with its contract: `identity_sha256 = sha256(brain_type, artefact_sha256, contract_sha256)`.
- Assigned once. A brain's weights and contract never change. Any change produces a new brain with a new `brain_uid`.
- The registry refuses to register two brains with the same `identity_sha256` (a duplicate). The duplicate check uses the derived index. The manifest file is named by the UID, so a UID cannot collide on disk.
- `version` is an integer position within a lineage (1, 2, 3 …). It is for display and ordering only. It is never an identity and is never reused.

**Training identity: `training_run_id` and `lineage_id`.**
- `training_run_id` is one training run record: a run folder, or a live session.
- `lineage_id` is the chain of brains that one run, or one chain of forks, has produced. A lineage is a training history, not a weight state. Its weights change at every step.

Continuing training changes the weights, so it creates a new brain identity. It does not change the training identity. The three training-continuation operations affect the two identities as follows:

| Operation | Brain identity (`brain_uid`) | Training identity | `version` | `parent_brain_uid` | Contract |
|---|---|---|---|---|---|
| **Resume** | A new brain for each saved checkpoint. The previous brain is untouched. | Same `training_run_id` and `lineage_id`. | Previous + 1 | The previous checkpoint's brain | Unchanged; must match exactly |
| **Continue-fork** | The source keeps its identity. The fork's first registered brain is new, because its weights have moved on from the source. | New `training_run_id` and `lineage_id`. | 1, in the new lineage | The source brain | Unchanged; must match exactly |
| **Transfer-fork** | The source keeps its identity. The ported child is a new brain. | New `training_run_id` and `lineage_id`. | 1, in the new lineage | The source brain (weights) | The child's own contract. The source's contract is recorded under `lineage.sources`. |

Two consequences follow:
- A continue-fork's starting weights are exactly the source's. If the fork were registered before any training step, its identity would equal the source's, so the registry refuses it as a duplicate and the fork references the source instead. A fork is registered only once its weights differ from the source's.
- A transfer-fork's ported weights differ from the source, because the contract differs. The port is therefore registered as version 1 of the new lineage, even before any training.

### 1.2 Manifest, write-once

`experiments/brains/manifests/<brain_uid>.json` is created with exclusive-create (`open(..., "x")`). If the file exists, registration fails; it never overwrites. The file name is the UID, not the slug, so two brains can never collide on disk.

Each manifest is sealed by its own `content_sha256`, the same convention the current registry verifies.

Manifest fields (`brain_manifest/2`; `/1` remains readable as currently implemented):

```
format, brain_uid, brain_id, brain_type, created_at, registered_by
artefact:      {path, file_sha256, bytes, native_format}
architecture:  {kind, ...type-specific}              (1.4)
contract:      {...type-specific, versioned}          (1.5)
compatibility: {profiles: [...]}                      (1.6)
training:      {...}                                  (1.3)
lineage:       {lineage_id, parent_brain_uid, operation, ancestors_sha256}   (1.7)
evaluations:   [] — NOT stored here; see 1.8
content_sha256
```

`evaluations` is deliberately absent from the write-once manifest (see 1.8).

### 1.3 Training metadata

Recorded at registration, copied from the artefact's own metadata. Nothing is inferred.

- **RL:** `meta.seed`, `meta.ppo_config`, `meta.policy.log_std` summary, `meta.run_total_steps`, `meta.training_steps`, `meta.stage`, `meta.operation` (`fresh` / `resume` / `continue_fork` / `transfer_fork`), `meta.run`, `meta.trained_through`.
- **ML:** `version`, `train_config`, `dataset` (source, rows, `rows_sha256`, seed), `physics_config_hash`, `split`, `epochs_run`, `best_epoch`, `seconds`, `device`.
- **Code provenance (new, both):** the git commit of the code that wrote the artefact, when it can be determined. If it cannot, the field is `null`. It is never guessed.

### 1.4 Brain type and architecture

Recorded as a typed block, so the kind of brain is explicit.

- **`rl_checkpoint`:** `policy.class` (`TanhGaussianActor`), `policy.hidden` (the recorded widths, falling back to the derived widths exactly as `transfer.py` already does), `obs_dim`, `action_dim`, `log_std_min`, `log_std_max`.
- **`ml_model`:** `spec` (layers, activation, inputs, target), `parameters` count, `normaliser` identity (a hash of the normaliser block).

A brain type is a registry key. The registry dispatches on it; new types are added as new verifiers and new architecture blocks, not as changes to the envelope.

### 1.5 Input and output contracts

Contracts are the single most important compatibility data, so they are stored in full.

- **RL:** `contract` (observation layout with sections, joint order, joint ranges, action mapping, per-joint `kp`/`kd`/`range_rad`), `contract_version`, `obs_dim`, `action_dim`. This is the same fingerprint the strict loader already compares.
- **ML:** `inputs` (named features in order), `target`, and the normaliser statistics hash. The feature *definitions* are referenced by name and version; if the feature code changes, the version changes.

Each contract carries its own version. A contract change is a new contract version, never an edit.

### 1.6 Compatibility requirements

Compatibility is declared by the brain, not inferred by the registry.

Each brain declares zero or more **compatibility profiles**. A profile names the exact contract it accepts and the rules that apply:

```
profile: {name: "rl_prefix_subset_v4", accepts: "contract_prefix", min_contract_version: 3}
```

Profiles are the only way a brain can be loaded into a different contract. A brain with no profile accepts only an exact match. The existing transfer-fork law (strict prefix subset, no downgrade, control mechanics equal) becomes the `contract_prefix` profile. Nothing new is invented for it.

### 1.7 Parent and ancestor lineage

- `lineage_id` groups brains from one training chain.
- `parent_brain_uid` is the immediate parent, or `null` for a fresh start.
- `ancestors_sha256` is a hash of the ordered list of ancestor `brain_uid`s and their `artefact_sha256`s. It lets a reader verify the whole chain by checking one value, and it makes a tampered ancestor visible.
- `operation` records how this brain came to exist (see Part 2).

Lineage is a DAG, not a list. A brain can have one parent in the common case. A transfer may list a second source as provenance, recorded under `lineage.sources`, but the weight parent is always exactly one brain.

### 1.8 Evaluation history

Evaluations are the one part of a brain's history that accrues over time. They must not mutate the manifest.

Each evaluation is a separate, write-once file:

```
experiments/brains/evaluations/<brain_uid>/<evaluation_uid>.json
  {brain_uid, evaluation_uid, created_at, protocol, seeds, result, verdict,
   measured_against_manifest_sha256}
```

The registry lists evaluations for a brain by scanning that folder. Evaluations are append-only: a new evaluation is a new file.

**Conflict (decision D1 below):** `ml.registry.attach()` rewrites a stored model in place and re-hashes it. That is incompatible with write-once artefacts. The clarified position:
- `attach()` stays for legacy callers, and this design does not change it.
- New registration and lifecycle code does not call `attach()`, and no unified-path code mutates a registered artefact through it.
- If a legacy `attach()` does change a registered model, the registry reports `artefact_mismatch` on the next verification. It does not accept the change silently.
- Evaluations for unified brains go to separate records (above). Migrating ML evaluation writes is milestone M-G.

### 1.10 Baseline references (decision D3)

The protected baselines are registered by reference, never by copy. The registry validates each reference against the existing `baselines/manifest.json`, and refuses anything that manifest does not name.

**Reference manifest form.** A reference manifest uses `artefact.reference` in place of `artefact.path`. Exactly one of the two must be present.

```
artefact: {
  reference: {
    kind: "baseline",
    baseline_key: "b3_run1",                  # an exact key of "brains" in baselines/manifest.json
    source_manifest_sha256: "<sha256 of baselines/manifest.json bytes at registration>",
    entry_sha256: "<sha256 of canonical JSON of that brain's entry>",
    entry_path: "b3_run1/ckpt_final.json"     # the entry's final_checkpoint, for display only
  },
  file_sha256: "<sha256 of the checkpoint bytes>"
}
```

The manifest never stores a filesystem path to a baseline. It stores a key and hashes.

**Validation rules (read-only).**
1. `baseline_key` must match `^[a-z0-9_]{1,40}$` and must be an exact key of `brains` in the baselines manifest. Lookup is by key. Nothing is globbed or searched.
2. The source is one fixed location, `<project root>/baselines/manifest.json`. That path is a code constant. A manifest cannot name a different source.
3. The reference's `source_manifest_sha256` must be a value in the **trust anchor** (1.11), not merely a hash the registry recorded at registration time. A reference bound to a hash that is not trusted is `untrusted_reference`.
4. Read `baselines/manifest.json`. Its file hash must equal the reference's `source_manifest_sha256`. Otherwise the status is `artefact_mismatch` ("baseline manifest changed since registration").
5. Read the named entry. Its canonical-JSON hash must equal `entry_sha256`. Otherwise `artefact_mismatch`.
6. The path to the bytes comes from the entry's `final_checkpoint`, never from the reference manifest. It must be relative, contain no `..`, and resolve inside `baselines/` after symlink resolution. This is the same containment routine used for `experiments/`, with a different allowed root.
7. Hash the bytes against `file_sha256`, then verify the internal seal with the type's verifier.

**Allowed roots.** The registry's permitted roots are two code constants: `experiments/` for owned artefacts, and `baselines/` for reference artefacts. A manifest selects neither. An owned artefact is always under `experiments/`. Only a `reference` artefact of kind `baseline` may point into `baselines/`. A manifest cannot add a root, and no path outside those two roots is ever opened.

**What is never done.** Baseline files are never copied, moved, renamed, re-sealed, have their permissions changed, or opened for writing. The reference manifest lives in `experiments/brains/`, not in `baselines/`. `baselines/manifest.json` is only read.

**Current code gap.** The read-only registry (M-A) allows only `experiments/` as its root. The `baselines/` root and the `reference` form are added in M-C, and are not in the code today.

### 1.11 Baseline trust anchor (revision 3, Q4)

A reference is only as trustworthy as the hash it is bound to. Recording whatever hash exists at registration time would let a changed baseline manifest be registered as if it were the original. So the expected hash is held outside the registry, in a reviewed record.

**The trust anchor.** A tracked file, `config/baseline_trust.json` (proposed location), that lists every trusted hash of `baselines/manifest.json`, in order, with a reviewer and a date for each:

```
{
  "format": "baseline_trust/1",
  "source": "baselines/manifest.json",
  "trusted": [
    {"sha256": "<hash>", "reviewed_by": "<owner>", "reviewed_on": "<date>", "reason": "<why>", "status": "current"}
  ]
}
```

- The file is committed to git. Git history gives an independently reviewable record: a change to it is visible in a commit, and the commit is the review.
- The registry only reads the trust anchor. It never writes it.
- **Bootstrap.** The first `current` entry is added by the owner in a reviewed commit, after the owner has checked the hash of `baselines/manifest.json` themselves. It is not computed and written by the registry.
- **Observed value, not trusted.** At the time of this revision, `baselines/manifest.json` hashes to `e9e6c751d788491432ce800cee4733bfd634f70874178879fabdaf3ca102b2f6` (tracked in git, last changed in `134f829`). That is the value the owner would review. Until the owner adds it to the trust anchor, no reference can be registered.

**Rules.**
1. **Registration** of a reference is refused unless the current `baselines/manifest.json` hash is `current` in the trust anchor. The reference records that hash.
2. **Existing references stay bound to their original hash.** A reference is never silently re-registered, rewritten or replaced.
3. **A trusted change needs a reviewed trust update.** When the baseline manifest is legitimately changed, the owner adds a new `current` entry in a reviewed commit, and marks the previous entry `superseded`. The change is never applied automatically.
4. **Status of existing references under a trust update:**
   - a reference whose bound hash is `current` → `ok` (if its other checks pass);
   - a reference whose bound hash is `superseded` → `superseded_reference`: listed and readable, not usable, with the reason;
   - a reference whose bound hash is not in the trust anchor at all → `untrusted_reference`: listed, not usable, never loaded.
5. **A new reference to the changed manifest** is a separate, named registration (its own `brain_uid`), made only after the trust update is committed. It does not replace the old reference, which stays bound to the old hash.
6. Neither status can be cleared by the registry. Only a reviewed commit to the trust anchor changes which hashes are `current`.

**New statuses** (added to the list in the registry header when implemented): `untrusted_reference`, `superseded_reference`.

### 1.9 Discovery and the first registration pass

Registration is explicit. The registry never silently registers what it finds. A discovery pass lists unregistered artefacts:

- ML researcher models: `experiments/ml/models/*/*/v*.json`
- ML agent models: `<memory>/<agent>/nn/models/<agent>/*/v*.json`
- RL run checkpoints: `experiments/rl/**/ckpt_*.json`, `experiments/rl_live/**/ckpt_*.json`
- Protected baselines: `baselines/**/ckpt_*.json`, described by `baselines/manifest.json`

Each candidate is shown with its type, hash and whether it already has a manifest. Registering a candidate is a separate, named action. Baselines are registered by reference to their existing `baselines/manifest.json` hashes; the baseline files are never opened for writing.

---

## Part 2 — Lifecycle operations

Six operations. They differ in what they create, and in what they leave alone.

| Operation | Creates a new brain? | New lineage? | Weights change? | Parent | Identity effect | Metadata effect |
|---|---|---|---|---|---|---|
| **Register** | No (the brain already exists) | No | No, bytes identical | Recorded as given | New manifest; the brain's identity is established | Manifest written once |
| **Load** | No | No | No (in-memory copy only) | — | None | None (read-only) |
| **Resume** | Yes | No (same `lineage_id`) | Yes, continued training | Previous checkpoint | Same lineage, new `brain_uid` per checkpoint | Optimizer and RNG restored; `operation: resume` |
| **Continue-fork** | Yes | Yes (new `lineage_id`) | Yes, from the source's weights | Source brain | New lineage, new `brain_uid` | `operation: continue_fork`; source untouched |
| **Transfer-fork** | Yes | Yes (new `lineage_id`) | Yes, ported into a different contract | Source brain (weights), recorded as `lineage.sources` | New lineage, new `brain_uid` | `operation: transfer_fork`; port map recorded |
| **Export / import (.aipg)** | Import may create a registry entry | Preserved as recorded | No, bytes identical | Preserved | Same `brain_uid` on import; a different UID is a different brain | Carried in the package; verified on import |

### 2.1 Register

**What it does.** Writes a manifest for an existing artefact. The brain is the artefact.

**Identity.** Assigned here if the artefact has never been registered. If the same artefact bytes are already registered, registration is refused as a duplicate (the existing `brain_uid` is reported).

**Lineage.** Recorded as supplied by the artefact's own metadata (`meta.operation`, `meta.run_parent`). Registration does not create lineage. Where the artefact carries no lineage information, the manifest says so (`lineage: null`), rather than inventing a root.

**Weights.** Not touched.

**Failure modes.** Artefact missing; artefact fails its own seal; manifest for these bytes already exists; artefact type not supported by any loader.

### 2.2 Load

**What it does.** Reads a registered brain into memory for use. Read-only.

**Path.** Look up the manifest, verify the artefact file hash and its internal seal, then hand the bytes to the existing loader for its type:
- RL: `checkpoint.load_checkpoint` with the live environment fingerprints (strict). If the stored contract is not an exact match, the load is refused unless a compatibility profile (Part 3) explicitly permits the transfer path.
- ML: `ml.registry.load_model`, which already re-checks the content hash.

**Identity, lineage, weights, metadata.** All unchanged. Load writes nothing.

**Distinction from resume.** Load gives you a brain to *use* (act, evaluate, or inspect). Resume gives you a brain to *continue training*. Load does not return optimizer state to a training run.

### 2.3 Resume

**What it does.** Continues the same training run. The next checkpoint belongs to the same lineage.

**Path.** Load the checkpoint strictly (optimizer state and RNG included), attach it to the same run record, and continue. The run's `lineage_id` does not change. Each saved checkpoint is registered as a new brain with `parent_brain_uid` pointing at the one before it, and `operation: resume`.

**Identity.** `lineage_id` is stable across the run. `brain_uid` changes at every checkpoint, since each is a different weight state.

**Weights.** Change, by training.

**Metadata.** The optimizer and RNG state are restored from the checkpoint, so the run continues bit-for-bit as far as the current loader already guarantees. The step count continues from the saved `training_steps`.

**Current code:** `scripts/rl_ppo.py` already does this with `operation=resume` and a parent-lineage watchdog. This design only adds the manifest step after the existing save.

### 2.4 Continue-fork

**What it does.** Starts a new lineage from an existing brain and trains it further, without changing the source.

**Path.** Load the source strictly, copy its weights and optimizer state into a new run, seed the RNG anew (so the fork's randomness is its own and is recorded), and train. The new run gets a new `lineage_id`. The first checkpoint's `parent_brain_uid` is the source.

**Identity.** New lineage. The source brain keeps its identity and its manifest.

**Weights.** The source is byte-unchanged. The fork's weights diverge as it trains.

**Metadata.** `operation: continue_fork`. The existing parent-lineage watchdog (`parent_sha256`) is kept: the source's file hash is recorded before the run and verified after, and the run aborts if it changed.

### 2.5 Transfer-fork

**What it does.** Creates a new lineage by moving a brain's weights into a *different* agent or contract. The child can be wider in observation or action than the parent, not narrower.

**Path.** Only for `rl_checkpoint` brains with a `contract_prefix` profile. The existing `transfer.surgery_transfer` runs unchanged. It verifies the prefix-subset rule before any port, performs the port, and runs the round-trip proof (outputs equal on the shared slice to 1e-6, log_std exact, critic to 1e-5). The record of the port (which inputs and actions were copied, which were zero-initialised) becomes part of the child's lineage metadata.

**Identity.** New lineage. The source keeps its identity. `lineage.sources` lists the source `brain_uid`; `parent_brain_uid` is the same brain, because the weights come from it.

**Weights.** The child's weights are a surgery of the parent's: copied where the contracts overlap, zero where they do not. The child is then trained as normal.

**Metadata.** `operation: transfer_fork`, with the port map and the round-trip proof results stored in the child's `training.transfer` block. The source is watched as in continue-fork.

**Distinction from continue-fork.** Continue-fork keeps the contract; transfer-fork changes it. Continue-fork is a copy; transfer-fork is a surgery with a documented map.

### 2.6 Export and import (.aipg)

**Export.** Packages a registered brain and its manifest into one `.aipg` file (Part 4). The package contains the native artefact bytes, unchanged. Export reads only.

**Import.** Opens a `.aipg`, verifies every member's hash and the package's integrity block *before writing anything*, then registers the brain.

- If the `brain_uid` is new to this registry, the brain is registered with its recorded lineage, marked `imported_from` the package.
- If the `brain_uid` already exists with **identical** bytes, import is a no-op and reports it.
- If the `brain_uid` already exists with **different** bytes, import is refused. A UID is one weight state; two different states cannot share one.

Import never overwrites. It never changes the lineage of an existing brain.

### 2.7 Source immutability and rejection (all derived operations)

These rules apply to resume, continue-fork, transfer-fork and any future derived operation. They are stated once here.

1. **The source is read-only.** The source brain's artefact, manifest and evaluation files are never written. The source's file hash is recorded before the operation and verified after it. A change aborts the operation and removes only the operation's own new outputs. This extends the existing `parent_sha256` watchdog in `scripts/rl_ppo.py`.
2. **Nothing is written before the checks pass.** Compatibility and contract checks run first. A rejected operation writes no artefact and no manifest.
3. **Outputs are published last.** New artefacts and manifests are staged under `experiments/brains/staging/<op_id>/`. A brain is visible to the registry only when its manifest exists in `manifests/`, and the manifest is written last. A crash leaves staging debris, which the registry ignores and a cleanup step removes.
4. **Every output is a new brain.** It has its own `brain_uid`, `identity_sha256`, `parent_brain_uid`, compatibility record and evaluation history. Evaluations of the source are not inherited: they measured a different weight state or contract.
5. **No back-links in the source.** The source's manifest is never edited to record its children. Children are found by `parent_brain_uid` in the derived index.
6. **A rejection is a result, not an exception.**

```
{"status": "rejected", "rule": "R3_KP_KD_RANGE", "message": "...",
 "source_brain_uid": "...", "source_file_sha256": "...", "written": []}
```

| Rule | Condition |
|---|---|
| `R1_CONTRACT_NOT_EXACT` | Contracts differ, and the source has no profile that accepts the difference |
| `R2_PREFIX_NOT_STRICT` | Contract is not a strict prefix, or the contract version would downgrade |
| `R3_KP_KD_RANGE` | Same joints with different `kp`, `kd` or `range_rad` |
| `R4_NORMALISER` | Normaliser differs or is unknown |
| `R5_MORPHOLOGY_UNPROFILED` | Body differs and no morphology profile names the change |
| `R6_ARCHITECTURE` | Hidden widths or depth differ from what the operation can produce |
| `R7_ADAPTER_UNMAPPED` | A required input or output has no declared mapping |
| `R8_ADAPTER_UNEVALUATED` | An adapter exists, but its evaluation has not passed |
| `R9_SOURCE_CHANGED` | The source's file hash changed during the operation |
| `R10_SOURCE_UNVERIFIED` | The source failed its own hash or seal check before the operation |
| `R11_DUPLICATE_IDENTITY` | The resulting `identity_sha256` already exists; the existing `brain_uid` is returned |

The existing `transfer.surgery_transfer` raises `TransferError` on its refusals. The wrapper in M-F translates each refusal into a rejection record with a rule ID. The surgery itself is not changed.

### 2.8 Registry lock and stale-lock handling (Q3)

Any operation that publishes a brain (registration, post-save registration, the lifecycle wrappers, import) takes an exclusive lock on `experiments/brains/.lock` across its duplicate check and publish.

**Lock contents.** The lock file is created with exclusive-create. It records `{owner_id, hostname, pid, started_at, operation}`. While held, the holder refreshes a `heartbeat_at` timestamp in the same file at a fixed interval.

**Acquisition.** If the lock exists, the new operation is refused with `lock_held` and the holder's details. It does not wait indefinitely.

**Stale lock.** A lock is stale only when **both** of these hold:
1. `heartbeat_at` is older than a fixed threshold (proposed: 10 minutes), **and**
2. the holder's `pid` is not running on the same `hostname`.

A lock whose holder is on a different host is never treated as stale automatically, because the local process table cannot confirm it is dead.

**Stale-lock removal is never automatic.** A stale lock is reported, with its details, and the operation is refused. Removal is a deliberate command, `brain unlock --confirm`, run by the owner after reviewing the report. It removes only a lock that still matches the reported details, so it cannot remove a lock that has been replaced in the meantime.

**Crash safety.** Publish writes the manifest last (2.7), so a crashed holder leaves no visible brain. Staging debris under `experiments/brains/staging/` is removed only by the same owner-run cleanup.

---

## Part 3 — Agent compatibility

A brain is trained for an agent: an observation layout, an action layout, a normaliser, a body, and a set of actuators. Another agent will not match these exactly. The question for each transfer is which of four outcomes applies.

### 3.1 The four outcomes

| Outcome | When | What happens |
|---|---|---|
| **Direct** | The contract matches exactly. | Load strictly. No port. |
| **Surgery (prefix subset)** | The child's contract strictly contains the parent's as a prefix, under the existing law. | `transfer_fork`; surgery copies the overlap and zero-initialises the rest. |
| **Adapter** | The mapping between contracts is declared and checkable, but is not a prefix. | A versioned adapter maps inputs and outputs. The adapter is recorded in the child's manifest and must pass an evaluation before the child is used. |
| **Reject** | Any of the conditions below. | Refused with a named reason. Nothing is ported. |

### 3.2 Each difference, and its rule

**Observation inputs.**
- Identical sections, slices and joint order → direct.
- Child is a strict superset (prefix) → surgery.
- Same features but reordered, or renamed with the same meaning → adapter, with the mapping declared.
- Missing features that the policy depends on → reject. Missing features with a documented zero or neutral value → adapter, with the default recorded.

**Action outputs.**
- Identical joints with identical `kp`, `kd` and `range_rad` → direct.
- Child has extra actuators (prefix) → surgery; extra outputs start at zero.
- Same joints with different gains or ranges → **reject**. The existing law treats two brains with different `kd` or ranges as different policies, not as the same policy.
- Fewer actuators than the parent → adapter that drops the outputs, evaluated before use. Silent truncation is not allowed.

**Normalisation.**
- RL observation scaling is part of the contract's joint ranges. A range difference is handled by the observation rule above.
- ML normalisers are statistics (means, deviations). If the child's normaliser differs from the parent's, direct transfer is rejected. An adapter may carry the parent's normaliser forward, but only if it is recorded as part of the adapter.
- A brain whose normaliser is unknown (no hash recorded) is rejected for transfer.

**Body morphology.**
- Same joint names and ranges but different mass, limb length or height → **not automatically compatible**. Transfer requires a compatibility profile that names the morphology change, and an evaluation on the child body before the child is trusted. Without a profile, reject.
- Different joint set → treated as an actuator difference (above).

**Available actuators.** Covered by the action rules: extra actuators zero-initialised, missing actuators handled by adapter or rejected.

**Neural architecture.**
- The child inherits the parent's trunk widths (the existing rule). A child that asks for different widths is **rejected** for transfer, because the surgery law does not resize hidden layers. A width change would be a new operation and is not designed here.
- Depth differences are rejected for the same reason.

**Controller adapters.** This is the ML-to-agent interface. Today, `playground/ml/controller.py` exposes a neural model as a policy adapter (`agents.adapters.PolicyAdapter`). The same mechanism is the natural home for the adapter outcome above. An adapter is a versioned, named piece of code with three declared parts: its input map, its output map, and its normaliser handling. It is never implicit.

### 3.3 Decision rule (summary)

```
if contracts identical (and architecture, normaliser, morphology profile match):
    direct
elif stored contract is strict prefix under the existing law and architecture matches:
    surgery (transfer_fork)
elif a declared adapter maps every required input and output, and its evaluation passes:
    adapter
else:
    reject, with the first failing rule named
```

Every refusal names the first rule that failed. A refusal is not an error to be worked around silently. Refusals are rejection records with the rule IDs in 2.7, and nothing is written for them.

---

## Part 4 — Portable `.aipg` format

### 4.1 Purpose

A single file that carries one brain between installations, with enough information to verify it, understand it and load it, without the original registry.

### 4.2 Container

A ZIP archive (deflate), written deterministically: fixed member order, fixed timestamps, so an identical brain exports to identical bytes. Zip is chosen because it is standard, streams well, and tooling exists everywhere. The container is an implementation detail; the members are the format.

Members:

```
aipg.json                 envelope: format "aipg/1", brain_type, brain_uid,
                          created_at, payload_kind, writer version
manifest.json             the brain's manifest (sealed), exactly as registered
contract.json             the input/output contract (1.5)
compatibility.json        declared profiles (1.6)
lineage.json              lineage block and ancestors (1.7)
training.json             training metadata (1.3)
payload/                  the native artefact, byte-for-byte:
    rl:  payload/ckpt.json      (rl_checkpoint/1)
    ml:  payload/model.json     (ML model JSON)
evaluations/*.json        evaluation records, optional, read-only history
SHA256SUMS                sha256 of every member above
```

### 4.3 Integrity

- Every member is listed in `SHA256SUMS`.
- `aipg.json` carries the sha256 of `SHA256SUMS`, so the list cannot be changed without changing the envelope.
- The payload is verified against the manifest's `file_sha256`, and its internal seal is verified by the existing loader.
- On import, every check happens before any registry write. A failure writes nothing.

### 4.4 Versioning

- `format` is `aipg/<major>`. A reader rejects an unknown **major** version.
- Within a major version, new optional members are allowed. A reader preserves unknown members unchanged and does not rewrite the file.
- `payload_kind` (`rl_checkpoint/1` or the ML model format) is part of the envelope, so a reader knows which loader to call without guessing.

### 4.5 Both brain types, without a shared internal representation

The envelope is common. The payload is native. The `payload_kind` decides which loader runs. ML models and RL checkpoints do not become a common tensor form, so neither needs to change to fit `.aipg`. This is the same rule as Part 0.

### 4.6 Security

- Import rejects any member path that is absolute, contains `..`, or resolves outside the extraction target (zip-slip).
- Import never executes anything in the package. Payloads are JSON read by existing loaders.
- Export excludes nothing silently. The optimizer state inside an RL checkpoint is included only when the export asks for a *resumable* package; the default is a *loadable* package without optimizer state (see D4).

### 4.7 Relation to B5

Milestone B5 is deferred. This design says what B5 must contain, and that the first release wraps native artefacts without re-encoding. Nothing here is implemented.

---

## Part 5 — Integration with the existing ML and RL systems

### 5.1 ML (`playground/ml/`)

| Existing point | Used by the lifecycle as | Change needed now |
|---|---|---|
| `ml_root(cfg)`, `Registry.save_model`, `Registry.load_model` | Native store and loader for ML brains | None. Registration runs after `save_model` returns. |
| `Registry.attach()` | Currently rewrites a model in place | **Conflict** with write-once. Decision D1. |
| `AgentRegistry` under `<memory>/<agent>/nn/` | Agent-owned brains | None. Discovery only. |
| `all_models(cfg, memory_root)` | Existing listing used by dashboard and CLI | Later, read the unified index instead. The listing stays as it is until the index is trusted. |
| `make_controller_adapter` / `PolicyAdapter` | The adapter outcome in Part 3 | Later. Adapters are declared, versioned, recorded. |

### 5.2 RL (`playground/rl/`, `playground/rl_live/`)

| Existing point | Used by the lifecycle as | Change needed now |
|---|---|---|
| `checkpoint.save_checkpoint` | Native writer for every RL brain | None. Registration runs after the save. |
| `checkpoint.load_checkpoint` | Strict loader; load and resume | None. |
| `transfer.surgery_transfer` | Transfer-fork | None. |
| `scripts/rl_ppo.py` (`operation`, `parent_sha256`) | Resume, continue-fork, transfer-fork launcher | Later: write the manifest after each checkpoint. |
| `rl_live/interop.save_session_checkpoint` | Sidecar checkpoint writer | Later: the same post-save registration hook. |
| `baselines/manifest.json` | Protected reference brains | Registration by reference only. |
| `experiments/rl/` run folders | Run records and checkpoints | None. Discovery only. |

### 5.3 Ordering of integration (proposed)

1. **Done:** read-only registry (`360d73b`).
2. **Registration writer**, for brains that already exist: write-once manifests, exclusive-create, sealed. No loader or writer changes. Requires D2 and D3 below.
3. **Post-save hook** in the RL launcher and the live sidecar, registering each checkpoint. This adds a call after the existing save; it does not change the save.
4. **Lifecycle wrappers** for load, resume, continue-fork and transfer-fork. Thin functions over the existing loaders and surgery. No new loader.
5. **Evaluation records** for both brain types. Migrate ML evaluation writes away from `attach()` (D1).
6. **`.aipg` export and import** (B5), with the envelope and verification in 4.3.
7. **Adapters** as a declared, recorded mechanism, starting with the controller adapter.

Each step is a separate milestone with its own approval.

---

### 5.4 Dashboard, agents, simulation and Neural Network Studio

These are the consumers. None of them owns a brain; each reads and writes through the registry and the existing loaders.

| Consumer | Existing point (verified in code) | How it uses the lifecycle | Change needed |
|---|---|---|---|
| **Dashboard ML** | `/api/ml/models`, `/api/ml/models/{scope}/{owner}/{name}`, `/api/ml/train`, `/api/ml/evaluate`, `/api/ml/controller`, `/api/ml/closed-loop-compare`, `/api/models` (combined listing). `server.py` reads agent models through `Registry(cfg, root=agent_nn_root)`. | Model listings and detail views become views over the unified index, with `brain_uid`, lineage and evaluation history added. Training and evaluation keep their routes. | Later: the listing reads the index. Routes keep their shapes; new fields are additive. |
| **Dashboard RL** | `/api/rl/contract`, `/api/rl/curriculum`, `/api/rl/probe`, plus the live session routes. | Brain choice for resume, fork and transfer uses the index. Contract display uses the manifest's contract block. | Later: additive endpoints for brain lifecycle actions. |
| **ML Lab (CLI)** | `playground/cli.py` `cmd_ml` (`generate`, `train`, `list` through `registry_for` and `all_models`). | The CLI gains read commands over the index. Training commands stay as they are, with registration after save. | Later: `ml list --registry` and `brain show <uid>`. |
| **Agent tools** | `playground/ml/agent_tools.py`: `nn_list`, `nn_make_dataset`, `nn_train`, `nn_predict`, `nn_evaluate`. They write into the agent's own store via `agent_models_dir`. | An agent's trained network is a brain owned by that agent. Registration happens on `nn_train`'s save. A `nn_predict` from another agent uses a registered brain with a declared profile only. | Later: register on save. |
| **LLM agent adapters** | `playground/agents/adapters.py`: `OpenAICompatAdapter`, `AnthropicAdapter`, `PolicyAdapter` (a generator wrapper). | These are language-model adapters, not neural controllers. They do **not** load brains. The neural bridge is `ml/controller.py` (`make_controller_policy`, `make_controller_adapter`), which reuses the generic `PolicyAdapter` shape. | Later: a neural controller adapter is declared and recorded per Part 3. |
| **Simulation (world physics)** | `playground/world/physics.py`: torque demands carry a `source` label (`neural_policy` from the RL env, `tool`, or internal control), so saturation is attributed. `rl_live` drives the same physics. | A brain acts in the world only through the RL env's `neural_policy` source. A registered brain's record can name the source it was evaluated under. | None. The lifecycle does not change physics; it records which controller produced a run. |
| **Neural Network Studio** (eventual) | Evolves from the ML Lab and the dashboard ML tab, per the project review. | The Studio is the one place that lists, registers, loads, resumes, forks, transfers, exports and evaluates brains. It calls the same registry and wrappers as the CLI and dashboard. It owns no storage. | Later, as a front end over the Part 6 milestones. |

**Principle.** Every consumer goes through one of three doors: the registry (for identity and listing), the existing loaders (for weights), or the lifecycle wrappers (for resume, forks, transfer, export). No consumer reads a brain file directly, and no consumer keeps its own list of brains.

**Where the dashboard and CLI fit before Studio.** They stay as they are until the index is trusted. Then their listings switch to the index without changing their route shapes. Studio is built on top, so it does not block the lower milestones.

---

## Part 6 — Implementation sequence

Each milestone is small, has a dependency, and has a verification criterion. Each needs its own owner approval. None starts before the one it depends on is committed.

| # | Milestone | Depends on | Scope | Verification |
|---|---|---|---|---|
| **M-A** | Read-only registry | — | **Done** (`360d73b`). | 28 registry tests; focused regression 155 passed; full suite 976 passed, 0 failed. |
| **M-B** | Decisions D1–D7 | — | Owner decisions only. No code. | Decision record in this document, dated and signed off. |
| **M-C** | Registration writer (existing brains) | M-A, M-B (D2, D5) | Exclusive-create manifests for named artefacts. Assigns `brain_uid`. Registers by reference; never writes artefacts. Adds the `baselines/` root and the `reference` form (1.10). | Tests: double-register refused; unchanged artefact bytes (hash before and after); manifest seal; `artefact_mismatch` when an artefact changes after registration; baselines unchanged (hash check on `baselines/`); a reference resolves only when both recorded hashes match; a changed `baselines/manifest.json` gives `artefact_mismatch`; an unknown key is refused without a filesystem lookup; a key containing `/`, `..` or a drive letter is refused; a symlink inside `baselines/` pointing outside is refused. |
| **M-D** | Post-save registration hook (RL and ML) | M-C | After `save_checkpoint` and `save_model` return, register the new brain. The save itself is untouched. | Tests: a saved checkpoint is registered once; a failed registration does not affect the saved file; resume chain gives `parent_brain_uid`. |
| **M-E** | Lifecycle wrappers: load, resume, continue-fork | M-D | Thin wrappers over `load_checkpoint`, `save_checkpoint`, the existing `scripts/rl_ppo.py` operations. No new loader. | Tests: source sha unchanged after fork (existing watchdog); resume reproduces the optimizer and RNG state (existing guarantee); lineage IDs as specified. |
| **M-F** | Transfer-fork wrapper | M-E | Wraps `surgery_transfer`; records the port map and round-trip proof in `training.transfer`. | Tests: existing transfer tests stay green; lineage has `lineage.sources`; a rejected transfer writes nothing. |
| **M-G** | ML evaluation records (D1) | M-C | Write-once evaluation files per `brain_uid`. Migration path away from `attach()` (which is kept for legacy readers). | Tests: evaluation appends a file and never edits the manifest; `attach()` behaviour unchanged for existing callers. |
| **M-H** | Compatibility profiles and the decision rule (Part 3) | M-E, M-F | Profiles declared in the manifest; the four-outcome rule as a pure function returning the named failing rule. | Tests: one case per row of 3.2 (direct, surgery, adapter, reject); a refusal names its rule. |
| **M-I** | `.aipg` export (B5, read) | M-D | Envelope, members, `SHA256SUMS`, deterministic ZIP, D4 option. | Tests: exporting the same brain twice gives identical bytes; payload bytes equal the artefact; a changed member fails verification. |
| **M-J** | `.aipg` import | M-I | Verify everything before writing; UID conflict rules (2.6); zip-slip rejection. | Tests: import of an unchanged package is a no-op; a different content under the same UID is refused; traversal members refused; no registry write on any failure. |
| **M-K** | Adapters (controller first) | M-H | Declared, versioned adapter with input map, output map and normaliser; recorded in the child manifest; evaluation required before use. | Tests: an adapter with an unmapped input is refused; the child's manifest records the adapter version; evaluation gate blocks use until it passes. |
| **M-L** | Dashboard and CLI on the index | M-D | Listing and detail views read the index; route shapes unchanged; new fields additive. | Tests: existing dashboard ML and RL tests pass unchanged; new fields present; no route removed. |
| **M-M** | Neural Network Studio | M-E to M-L | Front end over the wrappers; no storage of its own. | Tests: each Studio action calls the same wrapper as the CLI; a Studio-initiated fork is identical on disk to a CLI-initiated one. |

**Ordering rationale.** Registration (M-C, M-D) comes first, because every later operation needs a stable identity. Lifecycle wrappers (M-E, M-F) come next, because they are thin and reuse loaders that already pass their tests. Compatibility (M-H) follows the operations it governs. `.aipg` (M-I, M-J) comes after registration, because an export needs a manifest to carry. Adapters and the UI come last, because each depends on the layers under it.

**What can run in parallel.** M-G (evaluation records) can run alongside M-E and M-F, since it touches only the evaluation folder. M-L can start once M-D is merged, using the index alone.

**Protection checks for every milestone.** Baselines are hash-checked before and after. No experiment data is written outside `experiments/brains/`. The S1 gate and curriculum are unchanged. The second checkout is untouched. No milestone changes an existing loader or writer unless the owner has approved that specific change (D1 is the only one currently proposed).

---

## Decisions needed from you

- **D1. ML evaluation writes (clarified).** `Registry.attach()` stays available for legacy callers, and this design does not change it. New registration and lifecycle code must not call it, and must not mutate any registered artefact through it. Evaluations for unified brains are separate write-once records (1.8). Approval requested for two things: the M-G migration of ML evaluation writes away from `attach()`, which is a writer change, and whether `attach()` should later log a warning when it touches a registered model.
- **D2. Registration of existing artefacts.** Should the first registration pass register all discovered ML and RL artefacts, or only the ones you name? Recommendation: named only, with the discovery list shown first.
- **D3. Baselines (safeguarded).** Register B3/B4 by reference only, under the rules in 1.10 and the trust anchor in 1.11. Approval requested for the `baselines/` allowed root, the `reference` manifest form and the trust anchor file, all added in M-C. No baseline file is copied, moved, rewritten or re-sealed, and every reference is verified against its recorded hashes on every read.
- **D4. Optimizer state in packages.** Should a default `.aipg` export be loadable-only (no optimizer state, smaller, no resume) with an opt-in resumable variant? Recommendation: yes.
- **D5. Lineage for legacy artefacts.** Artefacts saved before lineage metadata existed have no `run_parent`. Register them with `lineage: null` (recommended), or infer lineage from file paths (not recommended, since inference can be wrong).
- **D6. Morphology profiles.** Who declares that two bodies are compatible for transfer, and what evaluation is required? Recommendation: the owner declares profiles explicitly; no automatic morphology matching.
- **D7. Width changes.** Transfer currently cannot change hidden widths. Is that acceptable for now (recommended), with width change deferred as its own operation?

---

## Decisions approved (revision 3)

- **Q1. Identity hash: approved.** `identity_sha256` includes `brain_type` (1.1a).
- **Q2. Staging: approved.** Staging uses `experiments/brains/staging/` (2.7).
- **Q3. Concurrency: approved, with stale-lock handling.** An exclusive lock file at `experiments/brains/.lock`. A lock is stale only when its heartbeat is old **and** its holder is not running on the same host. A stale lock is never removed automatically; it is removed only by the owner's `brain unlock --confirm` after review, and only if the lock still matches the reported details (2.8).
- **Q4. Baseline manifest hash: conditional approval, with clarification.**
  - The expected hash must be independently trusted, held in the reviewed trust anchor `config/baseline_trust.json` (1.11). The registry does not trust whatever hash exists at registration time.
  - Existing references stay bound to their original manifest hash. They are never silently re-registered, rewritten or replaced.
  - A legitimate future change to the baseline manifest requires an explicit, reviewed trust update. The previous hash is marked `superseded`, and affected references report `superseded_reference`.
  - Under the trust anchor, registration is refused until the owner has added the current hash in a reviewed commit (1.11).
- **Q5. Zero-step fork: approved.** An unchanged zero-step fork remains a source reference, not a separately registered brain (1.1a, 2.7 rule 4).
- **Q6. Child evaluation history: approved.** New child brains start with empty evaluation histories (2.7 rule 4).

## Still open before implementation

- The owner's review and commit of the first trust-anchor entry, which is needed before M-C can register any baseline reference. The observed hash is recorded in 1.11.
- The implementation approval for M-C (registration writer). Nothing in this document is implemented.

## Things this design does not do

- It does not implement registration, lifecycle operations, `.aipg`, adapters or evaluation records.
- It does not change any existing loader, writer, `attach()`, the S1 gate, the curriculum, the baselines or any experiment data.
- It does not decide the B5 wire format beyond the envelope in Part 4.
- It does not cover the dashboard UI, the CLI commands, or LLM agent memory beyond what the ML controller adapter touches.

## Open items

- The full request (Parts 1–6 with protection rules) arrived mid-turn. Part 5 now covers the dashboard, CLI, agent tools, LLM adapters, simulation and Studio (5.4), and Part 6 gives the milestone sequence.
- The document is a new untracked file, `docs/BRAIN_LIFECYCLE_DESIGN.md`. The request said to use the existing project review document only if necessary. It was not necessary to touch that file, and it is unchanged.
- Nothing is implemented. No manifests, registry entries, checkpoints, baselines or experiment data were created or changed.
