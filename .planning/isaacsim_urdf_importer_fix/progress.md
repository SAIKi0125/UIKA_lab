# 进度日志

## 会话：2026-07-13

### 阶段 1：需求与设计
- **状态：** in_progress
- **开始时间：** 2026-07-13T18:28:04+08:00
- 执行的操作：
  - 读取用户完整训练 traceback。
  - 核对 master 中 URDF importer 相关提交和当前 train/play 启动顺序。
  - 核对 Isaac Sim pip 包、VERSION、扩展目录和 URDF importer 版本。
  - 用等价命令行 workaround 进行分层冒烟验证。
  - 用户选择仓库内永久兼容方案，不升级 Isaac Sim 环境。
  - 用户批准兼容模块设计；已写入正式设计规范，等待自审和书面评审。
  - 设计规范完成自审并以提交 `e32b4b8` 单独提交；等待用户书面评审。
  - 用户批准书面规范并要求开始实现；writing-plans skill 不可用，已将详细 TDD 周期写入 task_plan.md。

### 阶段 2：测试计划与 TDD
- **状态：** complete
- 执行的操作：
  - 将入口接线、5.0 行为、幂等性、5.1 no-op 和降级警告拆分为独立 RED/GREEN 周期。
  - 完成 8 个回归测试的逐项 RED/GREEN；最终 `8 passed`。
- 创建/修改的文件：
  - `.planning/isaacsim_urdf_importer_fix/task_plan.md`
  - `.planning/isaacsim_urdf_importer_fix/progress.md`
  - `tests/test_isaacsim_compat.py`
  - `scripts/himloco_rsl_rl/isaacsim_compat.py`
  - `scripts/himloco_rsl_rl/train.py`
  - `scripts/himloco_rsl_rl/play.py`

### 阶段 4：验证
- **状态：** complete
- 执行的操作：
  - `py_compile`、`git diff --check` 与真实 Conda 路径注入检查通过。
  - 主机 GPU 训练冒烟完成 `Learning iteration 0/1`，退出码 0。
  - 无视频 Play 完成 importer、场景和 checkpoint 加载，按预设 timeout 停止且无 traceback。
  - `--video` 暴露独立 Gym wrapper 返回值数量问题，已记录但不扩展本次范围。

### 阶段 5：交付
- **状态：** in_progress
- 执行的操作：
  - 已派发只读独立代码审查，等待反馈。
- 创建/修改的文件：
  - `.planning/isaacsim_urdf_importer_fix/task_plan.md`
  - `.planning/isaacsim_urdf_importer_fix/findings.md`
  - `.planning/isaacsim_urdf_importer_fix/progress.md`
  - `docs/superpowers/specs/2026-07-13-isaacsim-urdf-importer-compatibility-design.md`

### 阶段 6：GUI Play 补充兼容
- **状态：** in_progress
- 执行的操作：
  - 定位 GUI 默认 experience 对 URDF importer 2.4.31 的精确依赖冲突。
  - 用户批准仓库内 Isaac Sim 5.0 GUI experience 与自动选择方案。
  - 核对现有 `.kit` 原型通过展开依赖绕开外部 `isaaclab.python.kit` 的精确版本约束。
  - 补充规范完成占位符、空白和依赖一致性自检，并以提交 `b5c1566` 单独提交。
  - 用户批准补充后的书面规范。
  - 完成默认 GUI、显式 `--experience`、等号形式与缺失配置警告的逐项 RED/GREEN。
  - headless 和 5.1+ 沿用已有回归约束；当前兼容测试共 12 个且全部通过。
  - 添加仓库内 `isaaclab.python.isaacsim50.kit`，解除当前环境不可满足的 importer 2.4.31 精确约束。
  - 真实 GUI 会话加载本地 experience 和 URDF importer 2.4.19，完成场景构建、`model_900.pt` 加载并进入 `Starting playback`。
  - 成功后仅向冒烟测试会话发送 Ctrl-C；测试进程退出码 0，未操作训练进程。
  - 独立审查发现版本边界、AppLauncher 模式优先级、机器路径、重复 Kit 参数和路径语义问题；全部用新增 RED/GREEN 回归处理。
  - GUI experience 改为 5.0 标识和资产根；Isaac Lab 根由 import spec 动态发现并通过可信 `/app/exts/folders/11` 设置传入。
  - 真实验证证明 generic `--ext-folder` 会触发 unpublished extension 信任失败，改用可信设置数组后再次进入 `Starting playback`。
  - 当前兼容测试扩展到 30 个并全部通过；等待修正后的独立复核。
  - 复核发现旧测试仍断言 post-launch `enable_extension()`，以及空 `--experience` 未按 AppLauncher 未指定语义处理。
  - 更新旧测试并补齐分离空值、等号空值、重复参数的 RED/GREEN；相关跟踪测试现为 49 个全部通过。
  - 最终独立复核确认无 Critical、Important 或实质性 Minor 问题，结论为 Ready to merge。

## 测试结果
| 测试 | 输入 | 预期结果 | 实际结果 | 状态 |
|------|------|---------|---------|------|
| 用户原始启动 | Flat train, headless | 创建 UIKA 场景 | `ModuleNotFoundError: isaacsim.asset` | fail |
| 命令行扩展注入 | PYTHONPATH + `--kit_args --enable ...` | 越过 URDF importer import | 原错误消失，随后在沙箱 GPU 初始化处停止 | partial |

## 错误日志
| 时间戳 | 错误 | 尝试次数 | 解决方案 |
|--------|------|---------|---------|
| 2026-07-13T18:28:09+08:00 | URDF importer 模块未加载 | 1 | 设计仓库级启动兼容层 |
| 2026-07-13T18:29:41+08:00 | 沙箱无 GPU/NVML | 1 | 不重复 Kit 冒烟；改用纯 Python 测试并由用户环境做最终启动验证 |
| 2026-07-13T18:40:00+08:00 | `isaac_lab_50` 未安装 pytest | 1 | 改用系统 pytest 运行不依赖 Isaac Sim 的测试 |
| 2026-07-13T18:42:00+08:00 | 系统 Python 缺少 `packaging` | 1 | 兼容模块改用标准库解析版本，避免第三方启动依赖 |
| 2026-07-13T18:40:59+08:00 | Play `--video` 的 Gym wrapper 只能解包 5 个值 | 1 | 与 importer 无关；记录并改用无视频 Play 冒烟 |
| 2026-07-13T19:03:50+08:00 | GUI Play 无法满足 importer 2.4.31 精确依赖 | 1 | 补充方案已获批准并写入规范；等待书面规范评审后按 TDD 实现 |
| 2026-07-13T19:24:46+08:00 | 动态 `--ext-folder` 被 Kit 判定为 untrusted | 3 | 改用 `/app/exts/folders/11` 可信设置并提前关闭本地扩展发布校验；真实 GUI 通过 |

## 五问重启检查
| 问题 | 答案 |
|------|------|
| 我在哪里？ | 已完成 |
| 我要去哪里？ | 向用户交付正常 Play 命令和验证结果 |
| 目标是什么？ | train/headless play/GUI play 均无需手工兼容参数即可加载 URDF importer |
| 我学到了什么？ | 见 findings.md |
| 我做了什么？ | 见上方记录 |
