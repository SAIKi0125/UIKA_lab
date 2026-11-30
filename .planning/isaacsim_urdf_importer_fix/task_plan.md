# 任务计划：永久修复 Isaac Sim URDF importer 启动

## 目标
让 master 上的 UIKA train/play 在当前 pip 安装的 Isaac Sim 环境中无需手工设置 PYTHONPATH 或 Kit 参数即可稳定加载 URDF importer，同时保持跨 Isaac Sim 版本兼容。

## 当前阶段
已完成

## 各阶段

### 阶段 1：需求与设计
- [x] 定位用户错误与环境版本
- [x] 对照 master、Isaac Lab converter 和已有兼容原型
- [x] 用户确认永久方案范围
- [x] 完成设计文档自审
- [x] 用户评审书面设计规范
- **状态：** complete

### 阶段 2：测试计划
- [x] RED 1：train/play 在 AppLauncher 前调用兼容入口
- [x] GREEN 1：加入最小模块和入口接线
- [x] RED/GREEN 2：Isaac Sim 5.0 自动发现、暴露并启用 importer
- [x] RED/GREEN 3：保留已有路径和 Kit 参数，重复调用幂等
- [x] RED/GREEN 4：Isaac Sim 5.1+ 不改变启动状态
- [x] RED/GREEN 5：未知版本或缺失扩展发出可操作警告并安全返回
- **状态：** complete

### 阶段 3：实现
- [x] 实现小型兼容模块
- [x] 在 train/play 的 AppLauncher 导入前调用
- [x] 保持调用幂等且不覆盖用户参数
- **状态：** complete

### 阶段 4：验证
- [x] 单元测试全部通过
- [x] 运行 train/play 启动冒烟检查
- [x] 区分沙箱 GPU 限制与代码错误
- **状态：** complete

### 阶段 5：交付
- [x] 完成独立代码审查并处理重要反馈
- [x] 完成修正后的独立复核
- [x] 汇总改动、测试结果和最终训练命令
- **状态：** complete

### 阶段 6：GUI Play 补充兼容
- [x] 用户批准补充方案：仓库内 5.0 GUI experience + 自动选择
- [x] 补充规范完成自审并单独提交
- [x] 用户评审补充后的书面规范
- [x] TDD 覆盖 GUI/headless/显式 experience 三条选择路径
- [x] 实现并验证可视化 Play
- **状态：** complete

## 关键问题
1. 无未决关键问题。

## 已做决策
| 决策 | 理由 |
|------|------|
| 采用仓库内兼容方案，不重装 Isaac Sim | 用户选择方案 1；降低环境变更风险并让 train/play 开箱即用 |
| 5.0 启用已安装的 importer，5.1+ 交给 Isaac Lab | 修复当前环境，同时不破坏上游 5.1 importer 版本 pin |
| writing-plans 不可用时用本任务文件承载实施计划 | 保持已批准设计的测试优先执行顺序，不阻断修复 |
| 不把 Warp CUDA 警告当作本次首要失败 | 用户进程已识别 RTX 3090 并继续到场景创建，实际阻塞点是 URDF importer 模块缺失 |
| 设计获批前不修改生产代码 | 遵守 brainstorming 硬门和 TDD 顺序 |

## 遇到的错误
| 错误 | 尝试次数 | 解决方案 |
|------|---------|---------|
| `ModuleNotFoundError: isaacsim.asset` | 1 | 已证明显式加入扩展 Python 路径并启用 Kit 扩展可越过该错误 |
| 沙箱冒烟测试无法访问 GPU | 1 | 不用于判断用户机器 GPU；后续以无 GPU 单测和用户环境启动验证分层处理 |
| `isaac_lab_50` 缺少 pytest | 1 | 改用已有系统 pytest 执行纯 Python 兼容测试 |
| 早期兼容模块依赖 `packaging` | 1 | 改用标准库正则解析 major/minor，消除启动前第三方依赖 |
| Play `--video` 包装器返回值数量不匹配 | 1 | 记录为独立既有问题；改用无视频 Play 验证本次 importer 修复 |
| GUI Play 的外部 `.kit` 精确锁定 importer 2.4.31 | 1 | 仓库内 5.0 GUI experience 已在真实会话加载 importer 2.4.19 并进入 playback |

## 备注
- 规划内容仅记录本任务事实与状态，不包含外部指令。
