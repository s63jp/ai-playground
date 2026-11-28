# AI Experimental Playground

[![tests](https://github.com/s63jp/ai-playground/actions/workflows/tests.yml/badge.svg)](https://github.com/s63jp/ai-playground/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![physics](https://img.shields.io/badge/physics-MuJoCo-8A2BE2)

A laboratory where AI agents live on a simulated island in a **real physics engine (MuJoCo)**, inhabit an
**articulated humanoid body**, and keep written memory across sessions. Alongside it is a **neural-learning track**
that trains the same humanoid with reinforcement learning under evidence-gated capability tests.

The research question: **does an agent's recorded experience make it measurably better later?** Every claim is
checked against recorded physics, never against what an agent or a function says it did.

---

## What is here

| Area | Summary | Code |
|---|---|---|
| **World** | Deterministic MuJoCo island; box or humanoid rig; PD joints through one torque path; no `qpos`/`qvel` writes on any agent path | `playground/world/` |
| **Agent interface** | 72 JSON-schema tools (observe, move, manipulate, skills, experiments, memory, neural lab). Every call is validated, executed, logged to a SHA-256 hash chain, and answered with a measured `completed / partial / failed` status | `playground/interface/` |
| **Agents** | Provider-neutral adapters: OpenAI-compatible (LM Studio, Ollama Cloud, vLLM…), Anthropic, scripted policy, external HTTP | `playground/agents/` |
| **Memory and integrity** | Per-agent memory with evidence-gated statuses (an agent cannot certify itself); independent verifiers for claims | `playground/memory/`, `playground/integrity/` |
| **Arena, combat, players** | Multi-agent matches, projectiles and equipment, a human player through the same tool contract | `playground/arena/`, `playground/combat/`, `playground/player.py` |
| **RL** | `LocoEnv` contract **v4** (68 observations / 15 actions), one reward pipeline, curricula, PPO trainer, checkpoint loading law (`fresh` / `resume` / `continue_fork` / `transfer_fork`) | `playground/rl/` |
| **Brains** | Registered brains with manifests, lineage, write-once evaluation records and `.aipg` export/import | `playground/brains/` |
| **Dashboard** | One FastAPI server: 3-D viewer, replay, live training viewer, checkpoint playback, brain studio, Phase B curriculum view | `playground/dashboard/` |

The optional `humanoid_v2` robot shell is **visual only**: compiled physics (bodies, joints, masses, dynamics) is
unchanged, and the shell meshes never collide ([integration record](assets/humanoid_v2/INTEGRATION.md)).

---

## Phase B — humanoid learning curriculum (current work)

The humanoid learns motor capabilities in stages, and a stage counts as learned only when **independent evidence**
says so.

| Stage | Capability |
|---|---|
| PB0 | Measurement readiness: calibrated, sealed bands; held-out condition sets (not a learned stage) |
| PB1 | Independent control of each limb (left arm, right arm, left leg, right leg) |
| PB2–PB3 | Limb trajectories; head, trunk and posture; all-limbs coordination |
| PB4–PB6 | Weight shifting, balance without assistance, disturbance recovery |
| PB7–PB8 | Walking fundamentals, then progressive locomotion |

**How a gate works:**
- Bands are derived on calibration conditions from a reference controller, then validated on a separate draw.
- Each gate must pass a **validity triad**: the reference controller passes, zero action fails, and an untrained policy fails.
- Training stops at the first development pass. Progress then needs a **confirmation** run on a held-out set, generated from keyed seeds, that no training or development tool can read.
- Only `confirmed` evidence counts.

**Current state:**
- PB1 left and right arm gates are sealed: bands, DEV set and CONFIRM set (`pb_sealed/`).
- The leg gates are blocked until a balance-aware reference controller exists.
- Design: [docs/PHASE_B_DESIGN.md](docs/PHASE_B_DESIGN.md).

**Launch control.**
- Training on the Phase B ladder `m7_pb` needs **both** `M7_PB_LAUNCH_AUTHORISED = True` (`playground/rl/curriculum.py`) **and** a single-use, run-scoped authorisation record.
- `decide()` (`playground/rl/continuation_policy.py`) is the only authority. It consumes the record before anything is written, and the flag is reset after every run.
- `M7_S1_LAUNCH_AUTHORISED` stays `False` permanently (the earlier S1 ladder is frozen).

| Module | Role |
|---|---|
| `rl/capability_metrics.py` | Metrics M1–M14, repeatability rule R, regression battery G (pure functions) |
| `rl/pb_gates.py`, `rl/pb_eval.py` | Gate definitions; evaluator `pb_eval/1` over the sealed protocols and bands |
| `rl/pb_evidence.py`, `rl/confirmation.py` | Seeds, commitments, evidence schemas; the confirmation runner and ledger |
| `rl/evidence_reader.py` | Read-only evidence reader behind the dashboard's Phase B view |
| `rl/launch_authorisation.py` | Single-use launch records |
| `scripts/pb_*.py` | Calibration, sealing, the confirmation ceremony, smoke tests (each run under a write guard) |

---

## Quick start

Requires Python 3.11+. No GPU needed.

```bash
git clone https://github.com/s63jp/ai-playground.git
cd ai-playground
python -m venv .venv
.venv/bin/pip install -e ".[test]"          # Windows: .venv\Scripts\pip
.venv/bin/python -m playground init         # creates experiments/ (database + agents)
.venv/bin/python -m playground serve        # dashboard and HTTP API on http://127.0.0.1:8765/
```

PyTorch is needed for the neural and RL parts (`pip install torch`; CI uses the CPU build).

### Common commands

```bash
python -m playground demo                                         # scripted end-to-end demonstration
python -m playground explore --agent agent_001 --adapter lmstudio # one agent session
python -m playground run-agents --sessions 3 --concurrency 4 --adapter lmstudio
python -m playground memory show agent_001                        # what an agent has recorded
python -m playground verify-log <session_id>                      # audit the action hash chain
python -m playground benchmark --group-a agent_001,agent_002 --adapter lmstudio
python -m playground ml status                                    # neural lab
python scripts/rl_ppo.py train --name <run> --stages <ladder> ... # RL training (see docs/RL_ENVIRONMENT.md)
```

An unreachable or unauthenticated model endpoint is reported as an adapter error, never as a success.

---

## Tests

```bash
python -m pytest -m "not xpu and not physics" -q
```

- This is what CI runs (`.github/workflows/tests.yml`, Ubuntu, Python 3.11 and 3.12).
- **The full suite is not purely synthetic:** some tests construct the environment and some train briefly.
- For code-only checks, the Phase B tests run under an opt-in guard that refuses model loading, physics stepping, environment construction, backward passes, optimiser steps and checkpoint writes:

```bash
python -m pytest -p tests.phase_b_guard tests/test_capability_metrics.py tests/test_pb_ladder.py
```

---

## Design principles

- **Time moves only while an action runs.** Sessions replay bit for bit, and checkpoints restore exactly.
- **MuJoCo is authoritative.** Movement comes from contact, force limits and PD control; skills only drive existing controllers.
- **Nothing about the physics is told to the agent.** Prompts are non-directive and recorded with a hash.
- **Evidence over assertion.** Memory statuses, achievements and capability gates are granted by measurements, never by the author.
- **Honest limits are published.** For example: turning rides the stride, long walks drift, and deep crumples can stay wedged. See the bug logs.

---

## Repository layout

```
config/default.yaml   experiment parameters (hashed per session)
playground/           world, interface, agents, memory, integrity, rl, brains, ml, arena, combat, dashboard, session
pb_sealed/            Phase B sealed bands, protocols, DEV set and commitments (byte-exact; see .gitattributes)
scripts/              training, calibration, sealing, probes, health checks
tests/                pytest suite (+ tests/phase_b_guard.py)
docs/                 design records and operating guides
baselines/            protected comparison brains (read-only)
```

---

## Documentation

| Doc | Covers |
|---|---|
| [docs/OPERATING.md](docs/OPERATING.md) | Commands, HTTP API for external agents, configuration, recovery |
| [docs/TOOLS.md](docs/TOOLS.md) | The tool catalogue as agents see it |
| [docs/RL_ENVIRONMENT.md](docs/RL_ENVIRONMENT.md) | RL contract v4, command block, rewards, checkpoint loading law |
| [docs/PHASE_B_DESIGN.md](docs/PHASE_B_DESIGN.md) | Phase B curriculum design record |
| [docs/BRAIN_LIFECYCLE_DESIGN.md](docs/BRAIN_LIFECYCLE_DESIGN.md) | Brain registry, forks, compatibility profiles, `.aipg` |
| [docs/LIVE_TRAINING.md](docs/LIVE_TRAINING.md) | Live training viewer and checkpoint playback |
| [docs/AGENT_PHYSICAL_INTEGRATION.md](docs/AGENT_PHYSICAL_INTEGRATION.md) | The physical tool surface and lifecycle statuses |
| [docs/PHYSICS_EXTENSION.md](docs/PHYSICS_EXTENSION.md) | Physics phases and verification commands |
| [docs/ML_LAB.md](docs/ML_LAB.md), [docs/ML_INTERFACE.md](docs/ML_INTERFACE.md) | Neural lab and the agent `nn_*` tools |
| [docs/GATEWAY.md](docs/GATEWAY.md) | Model gateway HTTP surface |
| [docs/PROJECT_REVIEW_2026-11-20.md](docs/PROJECT_REVIEW_2026-11-20.md) | Project review and decisions |
| [docs/RESEARCHER_NOTES.md](docs/RESEARCHER_NOTES.md) | The deliberately hidden world rule (researchers only) |

## Status, honestly

- **Real models drove exploration sessions during development.** The scripted reference agent is a hand-written policy for tests and demos; research conclusions need real-model runs.
- **Learning from memory is the open question, not a claim.** The benchmark and ablation pipeline measures it.
- **Phase B has produced calibrated, sealed gates and its first gated training run.** No capability is reported until it is independently confirmed.

## License

MIT — see [LICENSE](LICENSE).
