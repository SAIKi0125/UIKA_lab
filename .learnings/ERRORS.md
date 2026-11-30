# Errors

Command failures and integration errors.

---

## [ERR-20260718-002] git-add-course-docs

**Logged**: 2026-07-18T14:23:41+08:00
**Priority**: low
**Status**: pending
**Area**: docs

### Summary
Git could not stage the new course documents because the managed workspace exposes `.git` as read-only inside the default sandbox.

### Error
```
fatal: cannot create '.git/index.lock': Read-only file system
```

### Context
- Attempted to stage only the new RL course design and tutorial files.
- The document files were written successfully; only Git metadata mutation failed.

### Suggested Fix
Rerun the narrowly scoped `git add` and `git commit` with approved elevated filesystem access.

### Metadata
- Reproducible: yes
- Related Files: `docs/superpowers/specs/2026-07-18-rl-engineering-beginner-course-design.md`, `docs/tutorials/rl_engineering_beginner.md`

---

## [ERR-20260718-001] nvidia-smi

**Logged**: 2026-07-18T14:23:41+08:00
**Priority**: low
**Status**: pending
**Area**: infra

### Summary
The current execution session could not query the NVIDIA GPU while collecting tutorial environment facts.

### Error
```
NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.
```

### Context
- Attempted to identify the standardized teaching-machine GPU and driver.
- Ubuntu 22.04.5 and Python 3.10.19 were still identified successfully.
- The failure may reflect session/container GPU visibility and is not evidence that the target student machines lack a working driver.

### Suggested Fix
Obtain the standardized GPU and driver specification from the course owner or run `nvidia-smi` directly on a target teaching machine.

### Metadata
- Reproducible: unknown
- Related Files: `README.md`, `README_CN.md`

---

## [ERR-20260713-008] local-kit-extension-publish-verification

**Logged**: 2026-07-13T19:24:46+08:00
**Priority**: high
**Status**: resolved
**Area**: config

### Summary
Restoring `skipPublishVerification = false` in the repository-owned GUI experience caused Kit to reject the dynamically discovered local Isaac Lab extensions as untrusted.

### Error
```
One of dependencies, extension 'isaaclab-4.5.22' is untrusted.
```

### Context
- The failure occurred during the post-review real GUI smoke test.
- Dynamic `--ext-folder` discovery worked and Kit reached dependency resolution.
- The earlier successful GUI smoke used `skipPublishVerification = true`.

### Suggested Fix
Keep publish verification skipped for this local development experience and lock that requirement with a static regression assertion.

### Metadata
- Reproducible: yes
- Related Files: `scripts/himloco_rsl_rl/apps/isaaclab.python.isaacsim50.kit`, `tests/test_isaacsim_compat.py`

### Resolution
- **Resolved**: 2026-07-13T19:27:29+08:00
- **Notes**: Generic `--ext-folder` remained untrusted even with an early boolean setting. Supplying the discovered root through `/app/exts/folders/11` preserved trusted experience-folder semantics; the real GUI run then reached playback.

---

## [ERR-20260713-007] shell-redirection-for-temporary-config-copy

**Logged**: 2026-07-13T19:20:00+08:00
**Priority**: low
**Status**: resolved
**Area**: config

### Summary
A read-only config comparison created a temporary file through shell redirection even though task edits must use the patch tool.

### Error
```
Process violation: shell redirection wrote /tmp/isaaclab.python.isaacsim50.prototype.kit
```

### Context
- The temporary file only contained a copy of a stashed `.kit` configuration.
- No repository, Conda, or external Isaac Lab file was modified.

### Suggested Fix
Use direct `git show`/`sed` output for inspection and `apply_patch` for every file creation, modification, or deletion.

### Metadata
- Reproducible: yes
- Related Files: `scripts/himloco_rsl_rl/apps/isaaclab.python.isaacsim50.kit`

### Resolution
- **Resolved**: 2026-07-13T19:21:00+08:00
- **Notes**: Deleted the temporary file with the patch tool and resumed using patch-only edits.

---

## [ERR-20260713-006] gui-play-urdf-version-pin

**Logged**: 2026-07-13T19:03:50+08:00
**Priority**: high
**Status**: resolved
**Area**: config

### Summary
GUI Play loads `isaaclab.python.kit`, whose Isaac Lab 2.3.2 dependency pins URDF importer 2.4.31, but the installed Isaac Sim 5.0 environment only provides 2.4.19.

### Error
```
dependency 'isaacsim.asset.importer.urdf' version '=2.4.31' can't be satisfied
```

### Context
- Headless train and Play use experiences that do not hit this GUI dependency solver conflict.
- The later `omni.kit.usd` import error is a consequence of Kit exiting after dependency resolution fails.

### Suggested Fix
Use a repository-owned Isaac Sim 5.0 GUI experience with the installed URDF importer unpinned, and select it automatically only for non-headless launches on Isaac Sim earlier than 5.1.

### Metadata
- Reproducible: yes
- Related Files: `scripts/himloco_rsl_rl/play.py`, `scripts/himloco_rsl_rl/isaacsim_compat.py`, `/home/esd/project/HuangCang-project/IsaacLab/apps/isaaclab.python.kit`

### Resolution
- **Resolved**: 2026-07-13T19:13:35+08:00
- **Notes**: The repository-owned GUI experience loaded importer 2.4.19, created the UIKA scene, loaded `model_900.pt`, and reached `Starting playback` in a real visible Isaac Sim session.

---

## [ERR-20260713-005] play-video-wrapper-step-arity

**Logged**: 2026-07-13T18:40:59+08:00
**Priority**: medium
**Status**: pending
**Area**: tests

### Summary
The optional Play video smoke reached playback but Gymnasium's RecordVideo wrapper could not unpack the custom environment's extended step result.

### Error
```
ValueError: too many values to unpack (expected 5)
```

### Context
- URDF importer, scene creation, checkpoint loading, JIT export, and ONNX export all succeeded first.
- The failure is specific to `--video`; normal Play does not install this wrapper.

### Suggested Fix
Audit video recording separately by placing the recorder around a standard five-value Gym API adapter or recording inside the custom wrapper.

### Metadata
- Reproducible: yes
- Related Files: `scripts/himloco_rsl_rl/play.py`, `source/himloco_lab/himloco_lab/rsl_rl/wrappers/himloco_vec_env_wrapper.py`

---

## [ERR-20260713-004] pre-launch-third-party-version-parser

**Logged**: 2026-07-13T18:42:00+08:00
**Priority**: medium
**Status**: resolved
**Area**: config

### Summary
The first compatibility implementation depended on `packaging` before AppLauncher, but the pure test interpreter did not provide that third-party module.

### Error
```
ModuleNotFoundError: No module named 'packaging'
```

### Context
- The compatibility module must be safe at the earliest script startup point.
- Only an Isaac Sim major/minor comparison is required.

### Suggested Fix
Parse the leading numeric major/minor version using the standard library.

### Metadata
- Reproducible: yes
- Related Files: `scripts/himloco_rsl_rl/isaacsim_compat.py`

### Resolution
- **Resolved**: 2026-07-13T18:42:00+08:00
- **Notes**: Removed the third-party dependency and added a standard-library major/minor parser.

---

## [ERR-20260713-003] isaac-lab-env-missing-pytest

**Logged**: 2026-07-13T18:40:00+08:00
**Priority**: low
**Status**: in_progress
**Area**: tests

### Summary
The `isaac_lab_50` interpreter cannot run repository unit tests because pytest is not installed in that Conda environment.

### Error
```
No module named pytest
```

### Context
- Command attempted: `isaac_lab_50/bin/python -m pytest`.
- The compatibility tests are pure Python and do not require Isaac Sim.

### Suggested Fix
Run the pure unit suite with an existing system pytest interpreter, or install pytest only if no suitable test interpreter exists.

### Metadata
- Reproducible: yes
- Related Files: `tests/test_isaacsim_compat.py`

---

## [ERR-20260713-001] isaacsim-urdf-importer-startup

**Logged**: 2026-07-13T18:28:09+08:00
**Priority**: high
**Status**: resolved
**Area**: config

### Summary
UIKA training could not construct the articulation because the pip-installed URDF importer extension was not on the Python path or enabled in Kit.

### Error
```
ModuleNotFoundError: No module named 'isaacsim.asset'
```

### Context
- Task: `UIKA-Flat-Velocity` in headless mode.
- Environment: `isaac_lab_50`, Isaac Sim pip packages `5.0.0.0`.
- Extension present on disk: `isaacsim.asset.importer.urdf` version `2.4.19`.

### Suggested Fix
Add a tested, idempotent pre-AppLauncher compatibility layer that exposes and enables pip-installed importer extensions for train and play.

### Metadata
- Reproducible: yes
- Related Files: `scripts/himloco_rsl_rl/train.py`, `scripts/himloco_rsl_rl/play.py`

### Resolution
- **Resolved**: 2026-07-13T19:13:35+08:00
- **Notes**: Unit tests, one-iteration headless training, headless Play, and GUI Play all passed the original importer failure point; GUI Play reached playback.

---

## [ERR-20260713-002] sandbox-gpu-smoke-test

**Logged**: 2026-07-13T18:29:41+08:00
**Priority**: low
**Status**: resolved
**Area**: tests

### Summary
The compatibility smoke test could not complete because the Codex sandbox did not expose the host GPU/NVML/display.

### Error
```
RuntimeError: No CUDA GPUs are available
```

### Context
- The same host GPU was visible in the user's terminal run.
- The smoke test passed the original URDF importer import point before stopping.

### Suggested Fix
Use pure Python regression tests in the sandbox and reserve full Kit/GPU validation for the user's unsandboxed environment.

### Metadata
- Reproducible: yes
- Related Files: `scripts/himloco_rsl_rl/train.py`

### Resolution
- **Resolved**: 2026-07-13T18:29:45+08:00
- **Notes**: Classified as an execution-environment limitation rather than a product-code failure.

---
## [ERR-20260714-001] isaac-lab-source-inspection-without-kit

**Logged**: 2026-07-14T00:00:00+08:00
**Priority**: low
**Status**: resolved
**Area**: config

### Summary
Importing the locomotion MDP with the Conda Python process alone failed because Isaac Sim/Kit had not initialized the `pxr` modules.

### Error
```
ModuleNotFoundError: No module named 'pxr'
```

### Context
- Attempted to inspect `mdp.feet_lift_body` through Python `inspect` without launching Isaac Sim.
- The function source was available locally and could be inspected statically.

### Suggested Fix
For source-only reward analysis, read the defining Python file directly. Use `AppLauncher` only when runtime objects or resolved manager state are needed.

### Metadata
- Reproducible: yes
- Related Files: `source/himloco_lab/himloco_lab/tasks/locomotion/mdp/rewards.py`

### Resolution
- **Resolved**: 2026-07-14T00:00:00+08:00
- **Notes**: Switched to static source inspection; no product-code change was required.

---
## [ERR-20260714-002] pytest-console-script-missing

**Logged**: 2026-07-14T14:30:00+08:00
**Priority**: low
**Status**: resolved
**Area**: tests

### Summary
The workspace shell has the pytest Python module but no `pytest` console script on `PATH`.

### Error
```
/bin/bash: pytest: command not found
```

### Context
- Attempted to verify the test runner before starting the rough normal-gait TDD cycle.
- `python3 -m pytest --version` succeeds with pytest 6.2.5.

### Suggested Fix
Use `python3 -m pytest` as the stable test entry point in this workspace.

### Metadata
- Reproducible: yes
- Related Files: `tests/`

### Resolution
- **Resolved**: 2026-07-14T14:30:00+08:00
- **Notes**: Switched to the module entry point.

---
## [ERR-20260714-003] stale-flat-play-speed-test

**Logged**: 2026-07-14T14:40:00+08:00
**Priority**: low
**Status**: pending
**Area**: tests

### Summary
The existing flat-velocity test expects a `+1.0 m/s` play command, while the user's current working-tree configuration intentionally uses `-0.3 m/s`.

### Error
```
Expected lin_vel_x=(1.0, 1.0), found lin_vel_x=(-0.3, -0.3)
```

### Context
- Found while running the related UIKA regression suite for the new rough normal-gait task.
- The mismatch predates and is unrelated to the new task; both the test and velocity config are user-owned dirty changes.

### Suggested Fix
When the desired play direction is finalized, update the existing flat test and play config together. Do not change either as part of an unrelated reward-environment task.

### Metadata
- Reproducible: yes
- Related Files: `tests/test_uika_flat_velocity.py`, `source/himloco_lab/himloco_lab/tasks/locomotion/robots/uika/velocity_env_cfg.py`

---
## [ERR-20260714-004] repository-wide-test-baseline-failures

**Logged**: 2026-07-14T15:05:00+08:00
**Priority**: medium
**Status**: pending
**Area**: tests

### Summary
The repository-wide test run has 15 failures unrelated to the new rough normal-gait environment.

### Error
```
73 passed, 15 failed, 1 warning
```

### Context
- Missing/out-of-sync parkour and wall files/functions account for several failures.
- Existing UIKA tests expect reward/play values that differ from the user's dirty velocity config.
- One URDF generator test uses system Python without the `trimesh` dependency.
- The new focused test passes 4/4, compileall passes, and a real one-iteration Isaac Sim smoke train passes.

### Suggested Fix
Audit and repair the repository-wide baseline in a separate task. Do not mix those unrelated changes into the isolated reward-environment implementation.

### Metadata
- Reproducible: yes
- Related Files: `tests/`

---
## [ERR-20260727-001] stale-rough-normal-gait-fingerprints

**Logged**: 2026-07-27T00:00:00+08:00
**Priority**: low
**Status**: resolved
**Area**: tests

### Summary
The rough normal-gait fingerprint test did not include later user-owned reward-weight changes.

### Error
```
The difference allowlist omitted two changed terms and retained stale fingerprints for two existing terms.
```

### Context
- Found while verifying the pending working tree before a GitHub push.
- The task config was edited after the test and design document.
- The configured values include `track_lin_vel_xy=1.2`, `track_ang_vel_z=0.6`, `stand_still=-3.0`, and `joint_pos_penalty=-0.0`, versus the locked master-lower baseline of `1.0`, `0.5`, `-2.0`, and `-0.3`.

### Suggested Fix
Keep the immutable master-lower fingerprints and synchronize all intentional tuning values in the explicit difference allowlist and design document.

### Metadata
- Reproducible: yes
- Related Files: `tests/test_uika_rough_normal_gait.py`, `source/himloco_lab/himloco_lab/tasks/locomotion/robots/uika/rough_normal_gait_env_cfg.py`

### Resolution
- **Resolved**: 2026-07-27T00:00:00+08:00
- **Notes**: Updated the allowlist and design documentation, then reran the focused regression suite.

---

## [ERR-20261130-001] GitHub SSH sandbox

**Priority**: low
**Status**: resolved
**Area**: infra

读取远程时 SSH control socket 被沙箱拒绝。按工具权限规则使用 require_escalated 重试成功；不调整仓库或 SSH 配置。

## [ERR-20261130-002] archive Python compatibility

**Priority**: low
**Status**: resolved
**Area**: infra

归档工具由系统 Python 3.10 执行，不能使用 Python 3.11 才有的 hashlib.file_digest；改为分块读取计算校验值。原始资料未改动。

## [ERR-20261130-003] Play recording compatibility

**Priority**: high
**Status**: resolved
**Area**: infra

实际录像暴露两项兼容问题：Gymnasium录制器只解包五返回值，HIMLoco有六值；GUI录像跳过本地5.0 experience导致加载5.1扩展。已局部修复并保留camera启用标记，5个任务headless录像及GUI录像成功。不要只用模型加载成功代替完整step与录制验证。

## [ERR-20261130-004] migration verification tooling

**Priority**: low
**Status**: resolved
**Area**: infra

Isaac环境没有pytest，录像回归改用标准库unittest；兼容性测试用已有系统pytest。GUI监控脚本曾假定wmctrl已安装，导致验证器退出，改为记录子进程退出码并读取实际录像帧。Hydra不能把默认None的viewer.asset_name覆写为str；使用显式Play参数在配置解析后设置相机。小更新push一次exit141，核对远程未更新后重试成功。
