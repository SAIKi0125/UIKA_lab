# 项目工作指南

## 项目概况

本仓库将 HIMLoco 训练流程适配到 Isaac Lab，并包含 UIKA 四足机器人的模型、训练任务、奖励、执行器建模及策略导出。与用户交流默认使用中文。

毕业设计与论文相关工作开始前，阅读 [论文规划与对话记录](docs/thesis-context.md)。区分用户确认事项、候选方案和待验证结果，不把建议当成已完成工作。

## 代码入口

- `source/himloco_lab/himloco_lab/assets/uika.py`：UIKA 资产与执行器配置。
- `source/himloco_lab/himloco_lab/assets/uika/urdf/`：机器人 URDF。
- `source/himloco_lab/himloco_lab/tasks/locomotion/robots/uika/`：正常、平地、低姿态、粗糙地形任务及注册。
- `source/himloco_lab/himloco_lab/tasks/locomotion/mdp/`：观测、奖励、随机化事件、课程与指令。
- `source/himloco_lab/himloco_lab/tasks/locomotion/agents/`：训练参数。
- `source/himloco_lab/himloco_lab/rsl_rl/`：HIMLoco 算法模块。
- `scripts/himloco_rsl_rl/`：训练、播放与导出入口。
- `tests/`：配置与行为相关测试；部分测试不需启动 Isaac Sim，但仍可能依赖 PyTorch。
- `docs/superpowers/specs/`：已有功能设计及语义说明。
- `deploy/`：部署代码；现有 `deploy/robots/go2/` 是 Go2 实现，不据此宣称已完成 UIKA 部署。

## 环境与常用命令

先确认本机可用的 Isaac Lab/Isaac Sim Python 环境及实际包导入路径，再执行训练或运行时验证。`CLAUDE.md` 中的环境路径和部分参数属于历史记录，当前源码及实际运行配置优先。

在正确环境中，从仓库根目录执行：

```bash
python scripts/himloco_rsl_rl/train.py --task UIKA-Velocity --headless
python scripts/himloco_rsl_rl/play.py --task UIKA-Velocity-Play
python -m pytest -q -p no:cacheprovider tests/test_uika_lower_velocity.py
```

已注册任务包含 `UIKA-Velocity`、`UIKA-Flat-Velocity`、`UIKA-Lower-Velocity`、`UIKA-Parkour-Velocity`、`UIKA-Rough-Normal-Gait` 及各自的 `-Play` 版本。以注册文件为准。

## 修改与验证约定

- 修改前检查工作区状态，保留用户现有改动。实验使用独立配置和日志目录，保留可用基线与已有权重。
- 训练、播放配置中的随机化可能不同；做实验对照时明确记录，不以默认 Play 配置代表全部鲁棒性测试。
- 低姿态与正常策略的动作偏置、关节观测参考和默认姿态存在差异。统一策略或切换策略前核对这些语义，以及历史观测、动作缩放和关节顺序。
- 保留足端 body 与接触传感器需要的模型结构；修改 fixed-joint 合并或碰撞模型时检查其影响。
- 对代码改动运行相关测试；运行时改动视需要做小规模仿真验证。静态测试通过不等于运动性能或实机性能已验证。
- 文档修改检查内容和链接即可，不启动训练。长时间训练与实机实验应有明确任务范围。

## 论文工作约定

- 最新用户主线：基于 HIMLoco 进行能量相关奖励设计，使用 PACE 做执行器参数辨识，研究复杂地形运动与实机迁移。不要将高度调节或双策略合并作为论文重点；此前方案已被用户纠正。
- 用户为本科生，时间相对充裕，控制是毕业大论文重点；机械设计不是用户负责的工作。
- 毕设正文、题目、摘要和贡献描述不引入 ROBOCON 或获奖经历。
- 按用户要求使用适用的 Nature 系列学术技能组织论文工作；采用证据驱动的论证方式，不套用 Nature 投稿的篇幅或创新门槛。
- 区分本人贡献、既有机器人平台和公开算法；HIMLoco 等已有方法需正确归属。
- 不虚构性能、创新性、实机结果或统计数据。用户口述能力、代码实现、历史报告和复现实验分别标明证据来源。
- 当前初始化只记录方向，不构成自动开始合并策略、训练或修改控制代码的指令。
