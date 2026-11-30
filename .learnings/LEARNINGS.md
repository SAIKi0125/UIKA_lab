# Learnings

Corrections, insights, and knowledge gaps captured during development.

**Categories**: correction | insight | knowledge_gap | best_practice

---

## [LRN-20260720-004] knowledge_gap

**Logged**: 2026-07-20T00:00:00+08:00
**Priority**: low
**Status**: resolved
**Area**: environment

### Summary
The default workspace shell has no `python` executable on PATH.

### Details
A planned read-only import check could not start because `/bin/bash` reported `python: command not found`; the tutorial's target conda environment is not active in this shell.

### Suggested Action
Do not treat the workspace base shell as the documented conda environment. Validate source-level command semantics locally and state when runtime installation checks require the target environment.

### Metadata
- Source: error
- Related Files: `docs/tutorials/rl_engineering_beginner.md`
- Tags: python, conda, validation

### Resolution
- **Resolved**: 2026-07-20T00:00:00+08:00
- **Notes**: Continued with source and static verification; no false runtime-pass claim will be made.

---

## [LRN-20260720-003] best_practice

**Logged**: 2026-07-20T00:00:00+08:00
**Priority**: low
**Status**: resolved
**Area**: tooling

### Summary
Re-read shared files before applying a broad review-fix patch.

### Details
An independent review turn left useful documentation edits in the shared workspace, so a patch built against the earlier file state failed its context check.

### Suggested Action
After any subagent turn, inspect the current diff and apply smaller patches against the latest text.

### Metadata
- Source: error
- Related Files: `docs/tutorials/rl_engineering_beginner.md`
- Tags: apply-patch, shared-workspace, review

### Resolution
- **Resolved**: 2026-07-20T00:00:00+08:00
- **Notes**: Preserved the useful edits and reapplied the remaining fixes in smaller context blocks.

---

## [LRN-20260720-002] best_practice

**Logged**: 2026-07-20T00:00:00+08:00
**Priority**: low
**Status**: resolved
**Area**: tooling

### Summary
Do not rely on one serial shell loop to validate many documentation URLs.

### Details
A serial `curl` loop returned no useful output and remained running even though each request had a timeout. This made the validation step slow and opaque.

### Suggested Action
Prefer the web tool for authoritative pages and bounded parallel or individual checks for the remaining URLs; terminate a stalled link checker promptly.

### Metadata
- Source: error
- Related Files: `docs/tutorials/rl_engineering_beginner.md`
- Tags: documentation, link-checking, curl, timeout

### Resolution
- **Resolved**: 2026-07-20T00:00:00+08:00
- **Notes**: Terminated the stalled process and retained verification through official web sources.

---

## [LRN-20260720-001] correction

**Logged**: 2026-07-20T00:00:00+08:00
**Priority**: high
**Status**: pending
**Area**: docs

### Summary
The shareable RL tutorial should start at conda and RL environment setup, omitting Ubuntu, terminal, and NVIDIA driver instruction.

### Details
The prior redesign still allocated substantial front matter to operating-system and driver setup. The user narrowed the intended scope: readers should enter at conda, then learn the minimum pip concept needed to install the fixed Isaac Sim/Isaac Lab stack and project.

### Suggested Action
Begin the public document with prerequisites and a conda environment. Explain pip only after environment activation, then proceed directly through Isaac Sim, CUDA PyTorch, Isaac Lab, project installation, and smoke verification.

### Metadata
- Source: user_feedback
- Related Files: `docs/tutorials/rl_engineering_beginner.md`, `docs/superpowers/specs/2026-07-18-rl-engineering-beginner-course-design.md`
- Tags: tutorial, scope, conda, environment-setup, beginner

---

## [LRN-20260718-003] correction

**Logged**: 2026-07-18T14:23:41+08:00
**Priority**: high
**Status**: pending
**Area**: docs

### Summary
The RL tutorial deliverable must be a clean, standalone student document that can be shared directly, not a teacher-facing course design or experiment-manual draft.

### Details
The first draft foregrounded learning outcomes, course mechanics, engineering cautions, and internal release notes. The intended artifact should instead begin with a patient environment guide for a reader who does not know Ubuntu: explain Ubuntu, GPU drivers, terminal basics, pip, conda, Isaac Sim, Isaac Lab, and project installation in dependency order, with official documentation beside each topic. Internal development state and teacher-only guidance should not appear in the shareable document.

### Suggested Action
Separate internal course design from the public tutorial. Keep one polished student-facing Markdown file, front-load environment setup, define each tool before its first command, use official primary-source links, and move maintainer/version-freeze notes out of the student narrative.

### Metadata
- Source: user_feedback
- Related Files: `docs/tutorials/rl_engineering_beginner.md`, `docs/superpowers/specs/2026-07-18-rl-engineering-beginner-course-design.md`
- Tags: tutorial, beginner, audience, clean-document, environment-setup

---

## [LRN-20260718-002] correction

**Logged**: 2026-07-18T14:23:41+08:00
**Priority**: medium
**Status**: pending
**Area**: docs

### Summary
The teaching machines should not be assumed to have a uniform NVIDIA GPU model.

### Details
Although the learning environment can standardize Ubuntu and the software stack, GPU models vary. Tutorial defaults therefore cannot promise one training duration or use a single parallel-environment count safely across all machines.

### Suggested Action
Add an environment preflight check and VRAM-based training profiles; describe time as a measured local result and teach readers how to reduce `num_envs` when memory is insufficient.

### Metadata
- Source: user_feedback
- Related Files: `README.md`, `scripts/himloco_rsl_rl/train.py`
- Tags: tutorial, gpu, num-envs, vram, prerequisites

---

## [LRN-20260718-001] correction

**Logged**: 2026-07-18T14:23:41+08:00
**Priority**: high
**Status**: pending
**Area**: docs

### Summary
The intended RL tutorial audience knows only basic Python/C and must not be assumed to know Ubuntu or command-line tooling.

### Details
The initial audience framing incorrectly treated basic command-line use as a prerequisite. The tutorial must explicitly teach the minimum Ubuntu workflow needed for this repository, including paths, terminal commands, environments, package installation, and interpreting common errors, while keeping those foundations subordinate to the RL learning goal.

### Suggested Action
State prerequisites precisely and add a short, task-oriented Ubuntu onboarding path before the RL exercises; explain every command the first time it appears and distinguish concepts from commands readers may copy.

### Metadata
- Source: user_feedback
- Related Files: `README_CN.md`
- Tags: tutorial, beginner, ubuntu, prerequisites, documentation

---

## [LRN-20260714-002] correction

**Logged**: 2026-07-14T15:15:00+08:00
**Priority**: low
**Status**: resolved
**Area**: config

### Summary
The requested additional rough normal-gait contact penalty is `contact_forces`, not `feet_contact`.

### Details
`contact_forces` penalizes foot force exceeding a threshold, while the local `feet_contact` helper counts first-contact events rather than instantaneous stance contacts. The requested reward pair is therefore `contact_forces` plus `feet_slide`.

### Suggested Action
Confirm reward names before reasoning about gait-contact semantics; use the existing normal velocity weights as the first tuning baseline unless the user specifies otherwise.

### Metadata
- Source: user_feedback
- Related Files: `source/himloco_lab/himloco_lab/tasks/locomotion/robots/uika/rough_normal_gait_env_cfg.py`, `source/himloco_lab/himloco_lab/tasks/locomotion/robots/uika/velocity_env_cfg.py`
- Tags: reward-semantics, contact-force, feet-slide

### Resolution
- **Resolved**: 2026-07-14T15:15:00+08:00
- **Notes**: Dropped the feet-contact proposal before implementation.

---

## [LRN-20260714-001] correction

**Logged**: 2026-07-14T14:14:23+08:00
**Priority**: high
**Status**: resolved
**Area**: config

### Summary
Derive UIKA body-frame foot-height targets from the root/base reference height, not from an assumed `-0.30 m` stance baseline.

### Details
Both `feet_height_body` and `feet_lift_body` subtract `root_pos_w` from foot world position and rotate the result into the root body frame. UIKA initializes its root at `z=0.3357 m`, so a grounded foot is approximately `z=-0.33 m` in that frame. A nominal 20 cm clearance target is therefore approximately `-0.13 m`.

### Suggested Action
Before tuning body-frame height targets, verify the robot's actual root-to-ground distance or log `foot_pos_body[..., 2]`; use `target = baseline_body_z + desired_lift`.

### Metadata
- Source: user_feedback
- Related Files: `source/himloco_lab/himloco_lab/assets/uika.py`, `source/himloco_lab/himloco_lab/tasks/locomotion/mdp/rewards.py`, `source/himloco_lab/himloco_lab/tasks/locomotion/robots/uika/velocity_env_cfg.py`
- Tags: reward-semantics, body-frame, feet-height, uika
- See Also: LRN-20260713-002

### Resolution
- **Resolved**: 2026-07-14T14:14:23+08:00
- **Notes**: Verified the root-relative formula and UIKA initial root height directly in source.

---

## [LRN-20260713-002] correction

**Logged**: 2026-07-13T19:30:00+08:00
**Priority**: high
**Status**: pending
**Area**: config

### Summary
Do not invert UIKA `feet_height_body` episode reward directly into swing-foot clearance.

### Details
The term sums a body-frame height error over every foot and weights it by body-frame horizontal relative speed, but it has no contact or swing mask. A stance foot therefore contributes strongly while the base moves, so much of the observed penalty can be a stance-phase baseline rather than swing-foot height error.

### Suggested Action
When interpreting this reward, separate stance and swing contributions or log contact-masked foot heights before making claims about swing clearance.

### Metadata
- Source: user_feedback
- Related Files: `source/himloco_lab/himloco_lab/tasks/locomotion/mdp/rewards.py`, `source/himloco_lab/himloco_lab/tasks/locomotion/robots/uika/velocity_env_cfg.py`
- Tags: reward-semantics, feet-height, contact-mask, tensorboard

---

## [LRN-20260713-001] best_practice

**Logged**: 2026-07-13T19:03:50+08:00
**Priority**: high
**Status**: pending
**Area**: tests

### Summary
Validate both headless and GUI Isaac Lab experiences when a compatibility fix changes Kit extension resolution.

### Details
Headless train and Play passed URDF importer smoke tests, but GUI Play uses a different experience whose `isaaclab.python` dependency pins an unavailable importer version. Python-path injection alone cannot override an exact Kit dependency constraint.

### Suggested Action
For pre-AppLauncher compatibility changes, test the default GUI experience as a separate acceptance path instead of treating headless scene construction as sufficient.

### Metadata
- Source: error
- Related Files: `scripts/himloco_rsl_rl/isaacsim_compat.py`, `/home/esd/project/HuangCang-project/IsaacLab/apps/isaaclab.python.kit`
- Tags: isaac-sim, kit, gui, dependency-resolution, testing

---

## 2026-09-24 论文主线纠正

- Category: correction
- Status: promoted
- 用户主线是 HIMLoco 能量相关奖励设计、PACE 参数辨识与复杂地形运动；此前主动收敛为变高度控制偏离用户工作。
- 后续以用户已有方法与实际贡献组织论文，不凭单项能力重新发明研究主线。已同步 AGENTS.md 和 docs/thesis-context.md。
