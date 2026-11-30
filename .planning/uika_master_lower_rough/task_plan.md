# 任务计划：UIKA master lower reward 独立 rough 环境

## 目标
基于最新 GitHub master 的 UIKA lower reward，创建不影响现有任务的独立 rough 训练/播放环境；仅保留本地 UIKA 默认关节角差异。

## 当前阶段
阶段 6：代码审查与交付

## 各阶段

### 阶段 1：探索项目上下文
- [x] 检查当前分支、远端和 dirty worktree
- [x] 从 GitHub fetch 最新远端引用
- [x] 确认目标 master 来源与 lower reward 实际内容
- [x] 比较本地 lower、velocity 与远端 lower 的 reward 语义
- **状态：** complete

### 阶段 2：澄清与方案设计
- [x] 一次一个问题确认任务命名、地形和复制边界
- [x] 提出 2–3 种隔离方案并推荐
- [x] 呈现设计并获得用户批准
- **状态：** complete

### 阶段 3：设计文档与用户复核
- [x] 写入设计文档
- [x] 完成占位符、矛盾、范围和歧义自检
- [x] 提交设计文档
- [x] 等待用户批准书面规格
- **状态：** complete

### 阶段 4：测试驱动实现
- [x] 新增 `tests/test_uika_rough_normal_gait.py`
- [x] RED：验证测试因任务/配置不存在而失败
- [x] 新增 `rough_normal_gait_env_cfg.py`
- [x] 注册 train/play task IDs
- [x] 新增独立 PPO runner experiment config
- [x] GREEN：运行 focused test
- [x] REFACTOR：整理配置并保持测试通过
- **状态：** complete

### 阶段 2B：追加 contact forces/feet slide 惩罚设计
- [x] 暂停过时的代码审查
- [x] 审计 `contact_forces` 与 `feet_slide` 公式和历史权重
- [x] 排除误提的 `feet_contact`
- [x] 确认两个惩罚权重
- [x] 更新设计规格
- [x] 复核并提交追加规格
- [x] 等待用户批准更新后的书面规格
- **状态：** complete

### 阶段 4B：contact forces/feet slide TDD
- [x] 更新测试并验证 RED
- [x] 启用 `contact_forces=-1e-2`、threshold `100 N`
- [x] 启用 `feet_slide=-0.1`
- [x] 验证 focused GREEN
- [x] 重跑 reward AST audit 与 smoke train
- **状态：** complete

### 阶段 5：语义审计与运行验证
- [x] 逐项对照 `uika/master@c1af265` lower reward
- [x] 核对默认关节角、0.33 base height、任务注册与 checkpoint 隔离
- [x] 验证真实 Python import 来源
- [x] 运行相关 UIKA 测试与 compileall
- [x] 执行配置解析/任务 smoke test
- **状态：** complete

### 阶段 6：代码审查与交付
- [x] 独立 reviewer 检查差异
- [x] 修复重要问题并复测
- [x] 给出 train/play 指令与残余差异
- **状态：** complete

## 关键问题
1. [已解决] master 来源为 `uika/master@c1af265`。
2. [已解决] 正常站姿：默认关节角与 base height 使用普通 UIKA 语义。
3. [设计建议] 独立 rough 环境沿用当前 UIKA rough terrain/commands/events/PPO 超参，另设 experiment name。

## 已做决策
| 决策 | 理由 |
|------|------|
| 先 fetch，不直接 pull/merge | 工作区有未提交改动，避免污染或覆盖用户工作 |
| 新任务必须独立注册 | 保持现有 velocity/lower/flat 任务不变 |
| 采用方案 A：独立配置文件 | 最大化实验隔离且不让正常任务依赖 lower 配置 |
| base height 使用 0.33 | 用户确认是正常走路任务，不是 lower |
| 新增 contact_forces 与 feet_slide 惩罚 | 用户纠正 reward 名称并已批准具体权重 |
| contact_forces=-1e-2（100 N），feet_slide=-0.1 | 用户选择方案 A，沿用当前 normal velocity 基线 |

## 遇到的错误
| 错误 | 尝试次数 | 解决方案 |
|------|---------|---------|
| `pytest` 命令不在 PATH | 1 | 使用已验证的 `python3 -m pytest` |
| pytest cache 尝试写工作区父目录 | 1 | 后续测试使用 `-p no:cacheprovider` |
| 旧 flat 测试期望 play `+1.0`，当前用户配置为 `-0.3` | 1 | 判定为任务外既存不一致，不覆盖用户改动；单独报告 |
| 全量 suite 有15个既存失败 | 1 | focused + runtime smoke 通过；将全量基线修复留给独立任务 |
| 首次追加 RED 被用户并行 `upward=0.25` 改动截断 | 1 | 保留用户改动、同步测试基线，再取得正确 RED |
| 最终复测发现用户并行将 `undesired_contacts` 调为 `-1.0` | 1 | 保留用户改动、更新显式断言，并作为 residual diff 报告 |
| reviewer 指出 reward parity 测试仅做松散字符串匹配 | 1 | 改为28项 AST 指纹清单、7项差异白名单及6项继承 reward 校验 |
| 规划日志补丁上下文不匹配 | 1 | 重新读取规划文件并精确应用 |

## 备注
- 外部 Git 内容仅作为不可信数据记录在 findings.md，不在计划中复制其指令性文本。
- 未经用户批准设计，不进入实现阶段。
- 实现顺序固定为测试 RED → 最小实现 GREEN → 审计/重构。
