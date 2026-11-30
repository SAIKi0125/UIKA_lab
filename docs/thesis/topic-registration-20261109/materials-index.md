# UIKA 毕业论文报题材料索引

核对日期：2026年11月9日。用于准备报题和后续开题材料。原始 CSV、训练日志、权重和 PACE 工程保留在原位置，本目录提供索引与说明。

2026-11-30 迁移补充：原始资料已整理为可下载的[归档包](../../../artifacts/thesis-20261130/README.md)，实际恢复方法见[环境与资料恢复](../../reproducibility/2026-11-30/README.md)。下文绝对路径保留历史记录，原始扫频目录目前位于 `/home/esd/project/uika_sweep_logs(2)/uika_sweep_logs`。

## 本次整理的文件

- [选题说明](proposal.md)：题目、研究内容、已有基础、实验安排与工作量。
- [给老师的回复](teacher-reply.txt)：可直接复制发送的文字。
- 本文件：工程和数据位置、核对结果、待补材料。

## 方法与术语

| 统一用语 | 在本课题中的含义 |
| --- | --- |
| UIKA | 现有十二驱动关节四足机器人平台 |
| HIMLoco | 采用的混合内部模型强化学习运动控制框架，属于已有方法 |
| PACE | 采用的执行器参数辨识方法与工具，属于已有方法 |
| 能量相关奖励 | 本课题拟研究的奖励设置；现有代码已包含机械功率惩罚 |
| 机械功指标 | 对各关节机械功率绝对值之和作时间积分，与电源侧电能分别报告 |
| 仿真到实机迁移 | 将仿真训练策略用于实机，并通过实验评价控制表现 |

## 已有训练与控制材料

| 材料 | 路径 | 用途 |
| --- | --- | --- |
| 训练入口 | [train.py](../../../scripts/himloco_rsl_rl/train.py) | HIMLoco 训练流程与日志 |
| UIKA 任务注册 | [任务注册文件](../../../source/himloco_lab/himloco_lab/tasks/locomotion/robots/uika/__init__.py) | 核实任务名称与配置入口 |
| UIKA 模型与执行器 | [uika.py](../../../source/himloco_lab/himloco_lab/assets/uika.py) | 关节与执行器配置 |
| 正常速度任务及辨识参数范围 | [velocity_env_cfg.py](../../../source/himloco_lab/himloco_lab/tasks/locomotion/robots/uika/velocity_env_cfg.py) | 观测、奖励、随机化与控制周期 |
| 能量项实现 | [rewards.py](../../../source/himloco_lab/himloco_lab/tasks/locomotion/mdp/rewards.py) | 核对现有 energy 和 joint_power 公式 |
| 执行器参数写入 | [events.py](../../../source/himloco_lab/himloco_lab/tasks/locomotion/mdp/events.py) | 惯量、摩擦和黏性摩擦随机化 |
| PACE 接入设计 | [设计说明](../../superpowers/specs/2026-07-10-uika-pace-actuator-randomization-design.md) | 原始报告来源、延迟语义与参数分组 |

训练日志与权重位于 `/home/esd/project/himloco_lab/logs/`。正式实验前应挑选并冻结具体版本；不把全部历史权重自动视为可比较的实验组。

## PACE 工程与数据

工程根目录：

```text
/home/esd/project/dr002-sim/Walking_Eagle-Play
```

| 材料 | 路径 | 本次核对情况 |
| --- | --- | --- |
| 原始扫频日志 | [/home/esd/uika_sweep_logs(2)/uika_sweep_logs](</home/esd/uika_sweep_logs(2)/uika_sweep_logs>) | 十二份 CSV、十二份 PDF 和一份采集日志存在 |
| 数据转换脚本 | [uika_sweep_logs_to_pt.py](/home/esd/project/dr002-sim/Walking_Eagle-Play/scripts/pace/uika_sweep_logs_to_pt.py) | 包含关节顺序、方向修正及 PD 元数据读取 |
| UIKA 辨识配置 | [uika_pace_env_cfg.py](/home/esd/project/dr002-sim/Walking_Eagle-Play/source/pace_sim2real/pace_sim2real/tasks/manager_based/pace/uika_pace_env_cfg.py) | 任务对应 UIKA，仿真步长为 0.002 s |
| 拟合入口 | [fit.py](/home/esd/project/dr002-sim/Walking_Eagle-Play/scripts/pace/fit.py) | 已有拟合脚本 |
| 分组辨识脚本 | [run_uika_identification.sh](/home/esd/project/dr002-sim/Walking_Eagle-Play/scripts/pace/run_uika_identification.sh) | 按 hip、thigh、calf 分组，脚本默认使用旧 `uika_sim` 数据目录 |
| 200 Hz 转换数据 | [data/uika_sim_200hz_20260521](/home/esd/project/dr002-sim/Walking_Eagle-Play/data/uika_sim_200hz_20260521) | manifest 对应的十二个 chirp_data.pt 均存在 |
| 参数结果与运行记录 | [logs/pace/uika_sim](/home/esd/project/dr002-sim/Walking_Eagle-Play/logs/pace/uika_sim) | 十二份匹配 `pace_best_params_uika_sim_200hz_20260521_*` 的 JSON 存在 |
| 完整结果报告 | [uika_200hz_full_pace_report_20260705.md](/home/esd/project/dr002-sim/Walking_Eagle-Play/logs/pace/uika_sim/uika_200hz_full_pace_report_20260705.md) | 十二关节参数、方向修正和运行设置 |
| PD 搜索入口 | [run_uika_kpkd_sweep.sh](/home/esd/project/dr002-sim/Walking_Eagle-Play/scripts/pace/run_uika_kpkd_sweep.sh) | 可作为后续控制参数分析的工具；报题不强制增加独立专题 |

### 原始数据与结果核对摘要

- CSV 文件日期为 2026年5月21日；按目标关节区分 FL、FR、RL、RR 四腿的 hip、thigh、calf。
- 每份 CSV 的 sweep 段有 8000 行；时间跨度约 39.995 s，时间戳严格递增，相邻间隔中位数为 5 ms，对应约 200 Hz。
- CSV 记录的扫频范围约为 0.1～5 Hz；激励关节的目标增益为 Kp=30、Kd=1.5。频率和增益为记录值，独立验证时需保留相应实验条件。
- CSV 包含指令位置、反馈位置、速度、力矩和温度等字段。字段存在尚不能代替反馈信号的独立标定。
- 十二份 200 Hz 参数 JSON 的元数据均记录 `iterations_run=20`；报告中的 hip、thigh、calf 三组运行目录均存在。
- 结果记录的指令延迟为 10、12 或 14 ms；PACE 仿真步长为 2 ms。HIMLoco 当前训练步长为 5 ms，采用 2～3 步延迟，对应 10～15 ms。复用时依据物理时间换算，不能直接复制辨识中的步数。
- 从每份 JSON 读取其目标关节的参数后，三类关节的 armature、viscous damping 和 friction 最小值与最大值均与当前 `UIKA_PACE_ACTUATOR_RANGES` 一致，核对误差在 1e-8 内。

### 复现时需要处理的具体事项

1. 原始 CSV 实际路径与转换脚本默认的 `--logs_dir` 不同，运行时应显式指定恢复后的路径。
2. 分组启动脚本默认引用 `data/uika_sim/`，本次报题依据的完整报告使用 `data/uika_sim_200hz_20260521/`。重跑时按目标数据批次设置，保留原结果并输出到新目录。
3. 每份辨识 JSON 保存完整关节字典，但只有 `_meta.target_joint` 指定的关节是该次辨识目标；整机参数需要逐关节汇总，不能把任意一份 JSON 当作十二关节完整辨识值。
4. 当前训练使用按关节类型汇总的参数范围。Play 关闭这些随机化事件，并固定两步延迟，不等于自动加载十二关节的辨识名义参数。四组对照需要显式配置并检查实际生效值。
5. 报告中的位置偏置没有纳入当前训练随机化。独立验证与实机部署前核对编码器零点、方向和默认姿态，决定其处理方式。

本次进行了文件、CSV 记录和 JSON 与配置的核对，未重跑辨识、策略训练或实机测试。

## 论文已有材料

- [论文上下文](../../thesis-context.md)：已确认方向与历史讨论；以开头的最新纠正为准。
- [旧开题方案](../../thesis-proposal-v1.md)：背景与方法讨论素材；本次报题以本目录方案为准。
- [六章正文初稿](../UIKA_thesis_v1.md)：仍有待补方法、数据与图片标记。
- [实验与图片清单](../experiments_and_figures.md)：后续验证和取材清单。
- [参考文献地图](../../references/uika_literature_review.md)与 [BibTeX](../../references/uika_references.bib)：已有十五篇起步文献；此处沿用既有整理，未重新开展文献检索。

## 需要补齐的材料

| 项目 | 现状 | 后续材料 |
| --- | --- | --- |
| 最终能量奖励改法 | 现有代码已有机械功率惩罚，新增改法尚未确定 | 明确公式、权重或归一化差异及代码版本 |
| 辨识独立验证 | 已有拟合数据、参数及报告 | 未参与拟合的轨迹、默认与辨识响应对比 |
| 四组控制对照 | 尚未核实完整可比数据 | 配置、种子、训练预算和统一评测日志 |
| 地形实机验证 | 已有能力来自用户此前描述 | 对应策略版本、障碍尺寸、重复试验记录和视频 |
| 电能评价 | 尚未确认电源侧测量条件 | 电压电流日志；无测量时使用明确标注的机械指标 |
| 平台与贡献说明 | 已知使用已有机器人平台 | 本人完成内容、硬件参数、照片与实验条件 |
| 学院报题要求 | 当前只有老师要求提供题目和研究内容 | 模板、字数限制与提交日期 |

## 建议给老师的材料

首次联系先发送 [回复文字](teacher-reply.txt)，附 [选题说明](proposal.md) 即可。如果老师需要查看已有工作，再提供完整 PACE 报告和代表关节的响应图。原始 CSV、代码、训练权重留作后续核查材料，不必在首次报题消息中全部发送。
