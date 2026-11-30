# 发现与决策：UIKA master lower reward 独立 rough 环境

## 需求
- 从 GitHub 获取最新代码。
- 查看 master 分支 UIKA lower 的 reward；用户认为其可训练出较好步态。
- 创建一个独立 rough 环境试验该 reward。
- 默认关节角保留当前项目版本；reward 之外的复制边界待确认。
- 不覆盖现有 UIKA 任务。

## 研究发现
- 当前本地分支：`master`，HEAD `b5c1566`。
- GitHub 远端：`origin=https://github.com/IsaacZH/himloco_lab.git`，`uika=git@github.com:SAIKi0125/UIKA_lab.git`。
- 工作区存在未提交的 UIKA asset、velocity env、train/play 与测试改动。
- 已执行 `git fetch --all --prune`，未 merge/rebase。
- `origin/master` (`c3fbd01`) 不含 UIKA；本任务的 GitHub master 来源确定为 `uika/master` (`c1af265`)。
- 最新 `uika/master` 的 `lower_env_cfg.py` 与当前工作树中的 lower reward 配置一致；本地 lower 文件没有未提交差异。
- `LowerRewardsCfg` 继承标准 `RewardsCfg`，再覆盖/禁用约 27 个项。关键启用项包括：姿态 `-0.2`、base height `0.25/-1.0`、body acceleration `-1e-4`、joint limits `-1.0`、站立/关节姿态、线速度 `1.0`、角速度 `0.5`、空中无指令 `-2.0`、单脚腾空 `-2.0`；多个标准步态/足高项被设为 `None`。
- lower reward 中 `stand_still` 与 `joint_pos_penalty` 显式引用 `UIKA_LOWER_JOINT_POS_TARGET`；若新 rough 环境保留普通默认关节角，必须用普通默认姿态替换这两个 target，否则 reward 语义与动作 offset 不一致。
- lower reward 的 `base_height_l2.target_height=0.25` 也带有 lower crouch 语义；普通 UIKA 初始 root 高度当前为 `0.33`，是否保留 `0.25` 是核心设计选择。
- 本地 `lower` 分支的 `2d4ac63` 已包含“split UIKA rough terrain task”实现，可作为结构参考，但不能直接采用，因为用户要求来源为最新 master lower reward且当前工作树有未提交改动。
- 用户确认新任务是正常站姿行走，不是 lower：base-height target 必须为 `0.33 m`。
- 本地 `lower@2d4ac63` 的 rough 拆分采用 `RoughRobotSceneCfg`、`RoughRobotEnvCfg`、`RoughRobotPlayEnvCfg` 和独立 task id，但仍复用 `UIKAPPORunnerCfg` 的 `experiment_name="uika"`；直接照搬会与现有 UIKA checkpoint 日志混用。
- 当前 master 已经把标准 `RobotSceneCfg` 设为粗糙 `COBBLESTONE_ROAD_CFG`，因此新试验不需要搬运旧分支“平地/rough 拆分”本身；只需独立 reward/env/play/task/runner 配置。
- 独立 runner 配置应继承 `UIKAPPORunnerCfg` 并使用新的 experiment name，避免训练日志与旧 `uika`、`uika_flat`、`uika_lower` 混在一起。
- AST 语义审计结果：远端 `LowerRewardsCfg` 与新 `RoughNormalGaitRewardsCfg` 均覆盖28项；无缺失/额外项，唯一差异正好是 `base_height_l2`、`stand_still`、`joint_pos_penalty`。
- Conda 环境中的 `himloco_lab` 解析到 `/home/esd/project/himloco_lab/source/himloco_lab/himloco_lab`，不是其他 editable checkout。
- 相关 UIKA 测试结果为24 passed、1个既存失败；失败是旧 flat 测试期望 play `+1.0`，而用户当前 dirty 配置为 `-0.3`，与新任务无关。
- 真实 smoke train 成功：2 env、1 iteration；manager 显示12 actions、45 actor obs、238 critic obs、20 active reward terms，并产出独立 `model_0.pt`。
- 全量 tests 基线为73 passed/15 failed；失败集中于既有 parkour/wall/waypoint缺失、旧 reward 断言和系统 Python 缺 `trimesh`，没有新 focused test 失败。
- 用户纠正追加要求：启用 `contact_forces` 与 `feet_slide` 惩罚，不启用 `feet_contact`。
- `mdp.contact_forces` 累加足端接触力超过阈值的部分；当前 normal velocity 使用 threshold `100 N`、weight `-1e-2`，远端 master 原注释基线为 `-1.5e-4`。
- 当前 `mdp.feet_slide` 使用接触力历史判定接触脚，并累计其机体坐标系水平速度，语义适合直接作为负惩罚。
- 历史 UIKA standard velocity 使用 `feet_slide=-0.1`；lower 将其设为 `-0.0`。仓库历史没有启用过非零 `feet_contact` 权重。
- 用户选择方案 A：新任务启用 `contact_forces=-1e-2`、threshold `100 N` 和 `feet_slide=-0.1`；`feet_contact` 保持禁用。
- 实现期间用户并行将新环境 `upward` 从 master lower 的 `0.0` 调为 `0.25`；该改动被保留并作为额外残余差异报告。
- 实现期间用户还并行将 `undesired_contacts` 从 master lower 的 `-0.0` 调为 `-1.0`；该改动同样被保留并显式测试。
- 第二次 runtime smoke 显示21个 active reward terms，包括 `contact_forces=-0.01`、`feet_slide=-0.1`、用户的 `upward=0.25` 和 `undesired_contacts=-1.0`；训练迭代成功。
- 最终 AST 审计确认28/28项、无缺失/额外项；相对 master lower 的差异为7项：3项正常姿态适配、2项用户批准的 contact/slide 惩罚、2项用户并行权重调整。
- 独立 reviewer 未发现运行实现缺陷，但指出原测试的松散字符串断言不足以阻止 reward 参数漂移；已改为锁定提交的逐项 AST 指纹清单，并补充6项继承 reward 校验。
- 新训练配置只覆盖 `rewards`；随机化 `EventCfg`、commands、terrain、observations、actions、terminations、curriculum 和 sim 配置均继承当前 `velocity_env_cfg.py::RobotEnvCfg`。新 play 配置同样只覆盖 reward，保留 `RobotPlayEnvCfg` 的 play 专用调整。

## 技术决策
| 决策 | 理由 |
|------|------|
| 从远端引用用 `git show`/`git diff` 审计 | 不切分支、不触碰 dirty worktree |
| 先比较语义再复制 | reward 名称相同不保证公式、权重、参数、启用状态相同 |
| 远端基准锁定 `uika/master@c1af265` | 这是唯一包含 UIKA lower 的 GitHub master |
| 正常站姿 height target 使用 `0.33` | 用户明确该任务不是 lower |
| 采用独立文件和独立 runner | 用户批准方案 A；避免修改现有 env 和混用 checkpoint |

## 语义审计表

| 区域 | 来源语义 | 新任务语义 | 分类 | 验证 |
|------|----------|------------|------|------|
| Task IDs | lower 有独立 train/play | 新增 normal-gait train/play | intentional | 注册测试 |
| Asset/default pose | lower crouch | 当前普通 `UIKA_CFG` | intentional | 源码/配置测试 |
| Action order/scale/offset | lower target offset | 与 `UIKA-Velocity` 完全相同 | must-match | 继承关系测试 |
| Actor/critic/history obs | lower joint target obs | 与 `UIKA-Velocity` 完全相同 | must-match | 继承关系测试 |
| Rewards | `uika/master@c1af265` lower | 同配方，三处正常姿态适配、两项追加惩罚、两项用户权重调整 | intentional/tunable | 全字段静态测试 |
| Terminations/events/commands | 当前 rough normal | 保持不变 | must-match | 仅替换 rewards 测试 |
| Terrain/curriculum | 当前 `COBBLESTONE_ROAD_CFG` | 保持不变 | must-match | 继承关系/源码测试 |
| PPO/model/history | `UIKAPPORunnerCfg` | 超参相同，experiment 独立 | intentional | runner 测试 |
| Checkpoint interface | normal UIKA shape/order | 不变但默认从新目录训练 | must-match | 配置与 smoke test |
| contact forces/feet slide | master lower 禁用 | `-1e-2/100 N` 与 `-0.1` | tunable | 单元测试 + manager smoke |

## 遇到的问题
| 问题 | 解决方案 |
|------|---------|
| `master` 可能对应两个远端 | 已验证只有 `uika/master` 含 UIKA lower，锁定该来源 |
| lower base-height 奖励与普通站姿冲突 | 已确认随普通站姿改为 `0.33` |

## 资源
- `source/himloco_lab/himloco_lab/tasks/locomotion/robots/uika/lower_env_cfg.py`
- `source/himloco_lab/himloco_lab/tasks/locomotion/robots/uika/velocity_env_cfg.py`
- `source/himloco_lab/himloco_lab/tasks/locomotion/robots/uika/__init__.py`

## 视觉/浏览器发现
- 本任务不涉及视觉设计，不需要 Visual Companion。

---
*每执行2次查看/浏览器/搜索操作后更新此文件*
