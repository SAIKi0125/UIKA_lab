# 发现与决策

## 需求
- 永久解决 master 上 `UIKA-Flat-Velocity` 启动时缺少 `isaacsim.asset` 的问题。
- 正常命令不应再要求用户手工添加环境变量或 Kit 参数。
- train 和 play 应采用相同兼容路径。

## 研究发现
- 当前 Conda 环境名为 `isaac_lab_50`，其中 `isaacsim*` pip 包版本均为 `5.0.0.0`，`isaacsim/VERSION` 为 `5.0.0-rc.45`。
- URDF importer 位于 `site-packages/isaacsim/exts/isaacsim.asset.importer.urdf`，扩展版本为 `2.4.19`。
- 当前 Isaac Lab 的 `UrdfConverter` 只在检测到 Isaac Sim 5.1+ 时主动切换 `2.4.31`；在 5.0 下会直接导入模块，因此 headless experience 未启用扩展时发生 `ModuleNotFoundError`。
- master 的提交 `de8b028` 删除了 train/play 中的显式启用逻辑，但当前 pip 5.0 布局仍需要启动前把扩展目录加入 Python 路径并通过 Kit 参数启用。
- `parkour` stash 中存在未提交的 `isaacsim_compat.py` 原型以及 train/play 接入点，可作为行为参考，但永久实现仍应由失败测试驱动。
- 等价命令行 workaround 已越过原始 URDF importer 错误；Codex 沙箱随后因为不可见 GPU 而停止，和用户本机可见 RTX 3090 的环境不同。
- GUI Play 默认加载外部 `isaaclab.python.kit`，其中 `isaaclab.python-2.3.2` 精确要求 URDF importer 2.4.31；当前环境只有 2.4.19，因此 Python 路径注入无法解决 Kit dependency solver 冲突。
- `parkour` stash 中已有一个完整的 `isaaclab.python.isaacsim50.kit` 原型，依赖结构与 GUI experience 相同但 importer 不锁版本，可作为补充设计的验证基础。
- 该原型不依赖外部 `isaaclab.python` 聚合扩展，而是展开其 Isaac Sim、Kit 和 Isaac Lab 扩展依赖，因此不会重新引入 `2.4.31 exact` 约束。

## 技术决策
| 决策 | 理由 |
|------|------|
| 用户选择仓库内永久兼容，不升级 Conda 环境 | 避免重新安装大体积 Isaac Sim 及其依赖 |
| 候选首选：仓库内自包含兼容层 | 修复 train/play 的启动语义，不要求重装大体积 Isaac Sim 环境 |
| 兼容代码必须在导入 `isaaclab.app.AppLauncher` 前运行 | 需要在 Kit 启动和参数解析前设置 sys.path、PYTHONPATH 与 kit args |
| 通过纯 Python 单元测试覆盖 | 可以在无 Isaac Sim/GPU 的测试上下文验证启动参数行为 |
| Isaac Sim 5.0 GUI 默认选择仓库内 version-matched experience | 绕开外部 2.4.31 精确约束；headless、显式 experience 和 5.1+ 均保持原行为 |

## 遇到的问题
| 问题 | 解决方案 |
|------|---------|
| 项目内 self-improvement skill 随 parkour 改动进入 stash | 使用全局同名 skill |
| Codex 沙箱无法访问 GPU 和用户显示会话 | 只把沙箱用于纯 Python 测试；真实 Kit 启动结果明确标注环境限制 |

## 资源
- `scripts/himloco_rsl_rl/train.py`
- `scripts/himloco_rsl_rl/play.py`
- `/home/esd/project/HuangCang-project/IsaacLab/source/isaaclab/isaaclab/sim/converters/urdf_converter.py`
- `site-packages/isaacsim/exts/isaacsim.asset.importer.urdf/config/extension.toml`
