# 基于HIMLoco的能量奖励设计与执行器参数辨识四足机器人复杂地形运动控制研究

本科毕业论文开题与研究方案初稿 · V1 · 2026-09-24

> 本稿用于导师讨论和开题材料编写。尚无完整对照数据，因此研究效果均写为待验证目标。奖励具体改法尚未确认，下文采用候选设计，不表示已经实现。

## 摘要

面向工业设施巡检中台阶、坡道及不平整路面的通行需求，四足机器人需要在完成速度指令的同时维持运动稳定性，并控制运动过程中的能量代价。基于强化学习的运动控制能够在仿真中学习多种地形下的运动行为，但奖励函数对动作偏好的影响，以及执行器模型与实机响应之间的差异，仍需在具体平台上进行联合分析。本课题以UIKA四足机器人为实验平台，在HIMLoco控制框架下研究能量相关奖励设计，并采用PACE进行执行器参数辨识，将辨识结果用于训练环境中的执行器建模。研究拟从运动能量代价与速度跟踪之间的关系出发，比较不同能量奖励设置，分析辨识模型对控制策略实机迁移的影响，并通过奖励修改与参数辨识的四组对照实验，评估各部分对能量代价、速度跟踪和复杂地形通行表现的独立及组合效果。预期形成可复现的UIKA训练与部署流程，以及具有明确测试条件的性能评价结果，为该平台在复杂地形巡检任务中的使用提供实验依据。

**关键词：** 四足机器人；HIMLoco；能量奖励；PACE；参数辨识；仿真到实机迁移

## 一、研究背景与问题提出

工业设施巡检路线可能包含台阶、坡道及局部不平整路面。移动平台需要在这些地形上保持连续通行，才能把摄像头等检查载荷运送到目标位置。对于本课题，巡检任务提供运动控制的应用背景，研究范围限定为给定速度指令下的复杂地形运动。场地尺寸和载荷条件将通过参考现场调查与平台测量确定。机器人本体作为已有实验平台，本文重点研究控制与验证。

基于本体感知的强化学习控制已经支持四足机器人通过复杂自然地形，融合外部感知则为提前调整运动提供了另一条路线。Lee等研究了仅依靠本体反馈的地形运动，Miki等研究了外感知与本体感知的融合。两类方法的观测条件不同，评价时应明确区分。本课题以现有HIMLoco实现为基础，首先研究本体感知条件下的控制与迁移。[[11]](https://arxiv.org/abs/2010.11251) [[12]](https://arxiv.org/abs/2201.08117)

复杂地形通行与降低能量代价需要共同评价。较强的能量惩罚可能影响策略对速度指令的执行，而通行失败或运动速度降低也可能使单次实验的能量积分变小。Liang等对能量正则化权重与跟踪表现进行了分析；Shafiee等从运动可持续性与步态转换角度讨论了稳定运动和能量效率的关系。这些工作提示，本课题应在明确任务完成条件的前提下评价能量指标，并同步报告跟踪误差与通行成功率。[[4]](https://arxiv.org/abs/2403.20001) [[6]](https://www.nature.com/articles/s41467-024-47443-w)

策略优化的结果还依赖执行器模型。仿真中的动作需要经过电机、传动机构和控制链路才能在实机上执行，延迟、摩擦及等效惯量等参数会影响关节响应。Tan等将系统辨识、执行器建模与延迟模拟用于缩小迁移差异，Hwangbo等采用学习得到的执行器模型支持策略部署，PACE则提供参数化建模和系统辨识流程。[[7]](https://roboticsproceedings.org/rss14/p10.html) [[8]](https://arxiv.org/abs/1901.08652) [[2]](https://arxiv.org/abs/2509.06342)

因此，本课题拟回答的问题是：**在UIKA平台上，能量相关奖励设计与执行器参数辨识分别如何影响策略的能量代价和复杂地形运动表现，两者结合后能否在保持通行能力的同时改善运动效率与实机部署表现？**

## 二、相关研究及本课题定位

### 2.1 从本体感知学习地形运动

HIMLoco以机器人历史本体状态为基础，学习包含显式速度估计和隐式表示的混合内部模型，为运动策略提供信息。本课题保留这一框架，将研究变量集中在能量相关奖励及执行器模型上。RMA通过适应模块处理变化的环境与机器人条件，可作为相关工作的比较对象，但不将其在线适应机制与PACE的离线参数辨识混同。[[1]](https://proceedings.iclr.cc/paper_files/paper/2024/hash/3c6bd2021c10462c5164638d22f3d5d8-Abstract-Conference.html) [[9]](https://roboticsproceedings.org/rss17/p011.html)

在训练组织上，Rudin等的大规模并行强化学习与地形课程为训练流程提供了参考。本文拟采用现有Isaac Lab环境和PPO训练流程，固定基本网络、观测及训练预算，以减少其他实现差异对奖励与模型比较的影响。[[13]](https://proceedings.mlr.press/v164/rudin22a.html) [[14]](https://arxiv.org/abs/1707.06347)

### 2.2 能量目标与运动行为

Fu等研究了机械能最小化与不同速度下自然步态形成的关系，并考察了粗糙地形上的运动行为。Liang等进一步研究距离归一化与速度相关的能量正则化。这两项工作共同支持将能量目标视为影响运动行为的设计因素，并通过实验分析其与任务目标的平衡，而不能仅凭增加一个惩罚项推断策略更节能。[[3]](https://proceedings.mlr.press/v164/fu22a.html) [[4]](https://arxiv.org/abs/2403.20001)

能量目标的物理定义也影响解释。Solo12研究将摩擦与焦耳损耗纳入相关分析，PACE研究结合了电损耗、机械功和重力势能相关项。它们与关节机械功率绝对值之和具有不同含义。本文拟根据UIKA能够测量和标定的物理量选择奖励表达，并区分训练中的能量代理指标与实机电源侧能量测量。[[5]](https://pmc.ncbi.nlm.nih.gov/articles/PMC10366154/) [[2]](https://arxiv.org/abs/2509.06342)

### 2.3 参数辨识与鲁棒性训练

PACE采用实机激励响应进行执行器参数辨识，其论文同时包含能量奖励和实机评价。因此，本文不把“能量奖励与参数辨识结合”作为首次提出的思想，研究重点是该思路与HIMLoco及UIKA平台的结合方式，以及具体改动的实验效果。[[2]](https://arxiv.org/abs/2509.06342)

辨识也不是获得鲁棒性的唯一途径。Campanaro等研究了随机力注入支持迁移的方法；PACE在其报告的设置中减少了对动力学参数随机化的依赖。UIKA现有配置包含辨识参数相关随机化，因此本课题应区分名义参数准确性与参数扰动训练的作用，避免同时改变二者后把全部收益归因于辨识。[[10]](https://proceedings.mlr.press/v242/campanaro24a.html) [[2]](https://arxiv.org/abs/2509.06342)

近期LoComposition预印本将任务、运行约束、能量偏好与地形感知分别处理，可作为讨论能量与地形关系的补充线索。其外感知条件与本文基础设置不同，暂不列为必须复现的直接基线。[[15]](https://arxiv.org/abs/2606.15896)

## 三、研究目标与现有基础

本课题的总体目标是建立UIKA平台上可复现的能量奖励设计、执行器辨识和复杂地形控制验证流程。具体目标包括：建立可比较的HIMLoco基线；明确能量指标及其与速度跟踪的关系；验证PACE辨识模型对未参与拟合的关节响应的预测能力；通过仿真和实机对照评价完整控制方案。

当前仓库具备UIKA模型、正常运动与多地形任务、训练及导出入口，以及能量相关惩罚和执行器随机化配置。历史记录中已有十二关节PACE辨识结果。根据平台使用者反馈，机器人已具备多类地形通行能力；各项能力的定量范围、重复成功率及与具体策略版本的对应关系仍需汇总。

现有代码中的能量项并非空白：energy和joint_power均计算关节机械功率绝对值之和，速度任务还包含力矩平方等惩罚。因此，后续需要先固定具体基线版本，再列出拟修改项及其物理含义。奖励的新形式、权重或调度方式在本稿中均为拟研究内容，不预设为已完成贡献。

## 四、研究方法与技术路线

技术流程为：**实机激励与响应记录 → PACE辨识 → 独立轨迹验证 → 更新训练执行器模型 → 在HIMLoco下开展能量奖励研究与地形训练 → 实机对照评价。**

### 4.1 控制问题定义

将给定速度指令下的四足运动表述为部分可观测决策问题。策略以关节位置、关节速度、机身角速度、重力方向及历史动作等本体信息为输入，通过HIMLoco估计模块获得辅助表示，输出关节位置目标的偏移量。底层控制器根据目标与实际关节状态计算控制指令。确切观测维度、历史窗口、控制周期、动作缩放和PD增益由冻结后的UIKA配置给出，训练与部署保持一致。

各实验组采用相同的指令定义、网络架构和观测条件。机械结构、接触模型、非专题奖励与地形课程原则上保持不变，使组间差异能够对应到奖励设计和辨识模型。

### 4.2 能量相关奖励设计

现有机械功率代理定义为

\[
P_{\mathrm{abs}}(t)=\sum_{j=1}^{n}|\tau_j(t)\dot q_j(t)|,
\]

其中，\(\tau_j\)为实际施加于关节的力矩，\(\dot q_j\)为关节角速度，\(n\)为驱动关节数。时间积分

\[
E_{\mathrm{abs}}=\int_0^T P_{\mathrm{abs}}(t)\,dt
\]

表示绝对机械功指标，不等同于电池消耗的电能，也不表示关节净功。

本课题拟首先比较固定权重功率惩罚与经过归一化的能量惩罚，考察同一权重在不同速度条件下的行为。候选总奖励写为

\[
r_t=r_{\mathrm{task},t}
-\lambda_E\widetilde P_t
-\sum_k\lambda_k c_{k,t},
\]

其中，\(r_{\mathrm{task},t}\)表示速度跟踪等任务奖励，\(\widetilde P_t\)为明确归一化后的能量相关项，\(c_{k,t}\)表示需保留的碰撞、关节越限或动作变化代价。该式是本课题的组织形式，不是对某篇文献公式的直接复现。

第一阶段保持已有功率定义，比较权重扫描及指令相关归一化，避免同时引入不可区分的变化。第二阶段仅在电机电阻、力矩常数、传动比和电流定义可以核实时，研究包含焦耳损耗等物理项的表达。若这些参数不足，则以机械功代理开展研究，不将其表述成完整电能模型。借鉴物理损耗项时，应核对负功、能量回馈及损耗是否重复计入。[[2]](https://arxiv.org/abs/2509.06342) [[5]](https://pmc.ncbi.nlm.nih.gov/articles/PMC10366154/)

归一化方案将在开发集选定。原地转向和静止指令需要独立处理，不能直接除以接近零的平移速度。奖励经理是否已按时间步长缩放也应与代码核对，防止重复积分。最终方法章节应给出完整公式、单位、权重与修改前后的对应表。

### 4.3 基于PACE的执行器参数辨识

采用关节激励指令及对应的实机位置响应构建辨识数据，记录采样时间、控制周期、关节顺序、零位定义和测试工况。根据UIKA执行器模型辨识等效惯量、黏性阻尼、摩擦和命令延迟等参数。采用PACE实现中的优化流程，具体边界与拟合设置保存为可复现实验配置。[[2]](https://arxiv.org/abs/2509.06342)

模型拟合可表示为

\[
\theta^\ast
=\arg\min_{\theta}
\frac{1}{N}\sum_{k=1}^{N}
\left\|q_k^{\mathrm{real}}
-q_k^{\mathrm{sim}}(\theta)\right\|_2^2,
\]

其中，\(\theta\)为待辨识参数，实机与仿真轨迹在指令、初始条件和时间戳定义上对齐。该表达描述关节响应拟合目标，不意味着每个物理参数都能由一段轨迹唯一确定。

以独立采集的轨迹作为验证集，改变激励频率、幅值或测试批次，比较默认模型和辨识模型的预测误差。数据按轨迹或采集批次划分，避免把同一连续轨迹的相邻采样点随机分入拟合与验证集。保留有效延迟造成的响应差异，不通过事后任意平移验证曲线掩盖延迟误差。

将验证后的参数用于训练执行器模型，核对力矩—转速边界、PD语义及延迟注入位置。现有UIKA配置未使用编码器偏置随机化，不直接把报告中的偏置加入策略观测，除非同时完成零位与动作参考的一致性校验。

### 4.4 地形训练与实机部署

训练采用平地、坡道、台阶和不平整地面等任务，逐步增加地形难度，并保留基本速度跟踪训练。地形尺寸根据UIKA实机能力和参考巡检路线确定。训练与测试地形按参数组合或实例划分，测试集在方法选择前固定。

策略部署前核对观测归一化、关节顺序、动作定义、历史缓冲区和控制频率。各组先完成可执行性检查，再进入统一实机协议。对无法进入正式测试的策略记录原因，避免只统计成功部署的模型。

## 五、实验设计与评价指标

### 5.1 主对照实验

采用奖励与执行器模型两个因素构成四组对照：

| 组别 | 奖励 | 执行器名义模型 | 目的 |
| --- | --- | --- | --- |
| A | 冻结的UIKA适配HIMLoco基线奖励 | 默认模型 | 建立基线 |
| B | 能量相关奖励修改 | 默认模型 | 评价奖励作用 |
| C | 与A相同 | PACE辨识模型 | 评价模型作用 |
| D | 与B相同 | PACE辨识模型 | 评价组合方案 |

A组保留基线原有功率和力矩惩罚，不能通过删去已有能量项人为降低基线。开发阶段调参数据与最终测试数据分离，各组调参预算保持可比。

主实验固定动力学参数随机化方案，可先关闭专题相关参数随机化，集中比较默认参数与辨识参数；地形、接触摩擦及其他扰动设置保持一致。若保留相对名义值的扰动，应明确采样规则。辨识范围随机化的作用作为第二阶段附加实验。

计划每组训练至少三个独立随机种子。仿真测试使用相同任务集合，实机按预先规定的规则选择策略，避免只选择某组最好的权重。各场景重复次数根据预实验方差与可用条件确定，在正式测试前固定。

### 5.2 三层验证

第一层为执行器响应验证：比较默认和辨识模型在保留数据上的关节位置均方根误差、响应滞后及不同工况下的误差变化。

第二层为运动控制验证：在多个固定速度指令下测量速度跟踪误差、姿态波动和能量指标，观察奖励权重变化形成的性能权衡。

第三层为复杂地形验证：分别测试台阶、坡道、不平整地面及其连续组合。记录路线长度、障碍尺寸、指令、载荷、通过时间和失败类型。连续路线评价完整通行能力，单地形测试定位性能变化来源。

### 5.3 指标定义

| 指标 | 定义与记录方式 |
| --- | --- |
| 速度跟踪误差 | 指令与独立测量或经过校验的参考速度之间的误差，注明参考测量方法 |
| 通行成功率 | 成功次数/总尝试次数；提前固定终点、超时、跌倒及人工介入判据 |
| 通行时间 | 起点到终点的耗时；失败另行统计 |
| 机身姿态波动 | 指定路段内横滚、俯仰角的统计量，结合坡道期望姿态解释 |
| 绝对机械功 | 对关节机械功率绝对值之和积分，注明力矩来自测量还是估计 |
| 电源侧能量 | 有可靠电压、电流记录时计算\(\int U(t)I(t)dt\)，注明测量边界 |
| 运输成本 | 计算\(E/(mgd)\)，区分机械代理与电源侧能量 |
| 执行器负担 | 峰值力矩、速度或饱和占比，用于解释动作差异 |

其中，\(m\)包括约定载荷，\(d\)采用统一的参考路线长度。静止、原地转向及失败轨迹不强行套用单位距离运输成本。成功试验的能量统计与全体试验的成功率并列报告，失败试验耗能和失败距离单独保存。

如果只有电池总线测量，结果应称为整机电源侧能耗，其中可能包含计算机、传感器与驱动器消耗，不能等同于关节机械功。相同指令不保证相同实际速度，因此能效比较还需报告实际速度或按可比速度区间分析。

### 5.4 结果分析方式

A与B比较用于评价奖励修改，A与C比较用于评价辨识模型；D与B、C比较用于判断组合效果。若声称两部分存在交互作用，应进一步分析奖励在两种模型下的效果差异，例如对同一指标比较\((D-C)-(B-A)\)，并结合训练种子及重复测试的不确定性解释。

仿真多回合不能替代独立训练种子。论文分别报告训练种子间差异与同一策略重复运行的差异。实机结果按批次记录电池状态、载荷和地面条件，尽量平衡各组测试顺序。失败分析区分速度不足、足端碰撞、打滑、执行器饱和及模型失配等可观察现象。

## 六、预期工作成果与贡献定位

本课题预期形成三类成果。第一，完成UIKA上的HIMLoco基线与能量奖励设计，给出物理定义、代码修改和权重选择依据。第二，完成PACE在该平台上的参数辨识与独立轨迹验证，说明模型的适用工况。第三，建立覆盖仿真与实机的复杂地形评测，量化奖励和模型改进各自的作用以及组合后的性能权衡。

贡献由本人完成的实现与数据支撑。HIMLoco结构、PACE辨识方法以及借鉴的能量公式均明确引用。若最终工作主要是已有方法的适配与验证，应据此表述；只有确实提出并验证了新的奖励形式或训练处理，才将相应部分作为方法改进。

可能得到的结果包括能耗改善但极限通行能力下降、模型预测改善而控制收益有限，或组合方案仅在部分地形和速度下有效。这些结果同样可以确定UIKA的使用范围，论文不预设所有指标同时改善。

## 七、论文结构与实施安排

### 7.1 拟定章节

1. 绪论：应用背景、研究现状、问题与本文工作。
2. UIKA平台与HIMLoco控制基础：平台参数、任务定义、观测动作和训练流程。
3. 执行器建模与PACE辨识：数据、辨识方法、模型集成与独立验证。
4. 能量相关奖励设计与地形训练：能量定义、奖励改动、训练设置与消融设计。
5. 仿真与实机实验：四组对照、能效与通行权衡、失败与适用边界。
6. 总结与展望。

### 7.2 按交付成果推进

| 阶段 | 主要工作 | 阶段产出 |
| --- | --- | --- |
| 基线整理 | 冻结代码、模型、奖励与接口，整理场景需求 | 基线说明、参数表与可复现脚本 |
| 辨识验证 | 汇总数据，划分验证集，核对执行器语义 | 参数表、默认/辨识响应对比图 |
| 奖励研究 | 明确能量定义，在开发集比较形式与权重 | 奖励公式、变更表、权衡曲线 |
| 对照训练 | 四组独立训练与固定仿真测试 | 分地形与分种子的结果 |
| 实机评测 | 重复试验、连续路线及测量验证 | 日志、视频、指标和失败记录 |
| 论文定稿 | 按结果修改贡献、摘要与结论 | 毕业论文、图表和答辩材料 |

## 八、术语与证据对应

| 术语 | 本文约定 |
| --- | --- |
| HIMLoco | 基于Hybrid Internal Model的运动控制框架 |
| PACE | Precise Adaptation through Continuous Evolution；本课题重点使用其执行器辨识流程 |
| 能量奖励 | 训练中能量相关目标的统称，使用何种功率或能量定义须单列 |
| 绝对机械功 | \(E_{\mathrm{abs}}\)，关节机械功率绝对值积分 |
| 电源侧能耗 | 指定电源测量边界上的电压与电流乘积积分 |
| CoT | Cost of Transport，运输成本；注明能量分子与距离定义 |
| Sim-to-Real | 仿真到实机迁移 |

| 拟支持的论点 | 证据要求 | 当前状态 |
| --- | --- | --- |
| UIKA具备研究工程基础 | 模型、训练配置、控制接口与运行记录 | 已有代码和历史报告，运行条件待汇总 |
| 能量奖励改善可比任务的能量代价 | A/B与C/D比较，同时报告速度和成功率 | 待实验 |
| PACE改善执行器模型响应 | 独立轨迹的默认/辨识误差对比 | 已有辨识报告，独立验证待完成 |
| 辨识模型改善实机表现 | A/C与B/D实机对照 | 待实验 |
| 完整方案适用于所测地形 | 指定尺寸与路线下的重复测试 | 用户报告已有能力，量化验证待汇总 |

**定稿前需补齐的输入：**本人实际修改的reward清单；基线及权重版本；电机物理参数和可测信号；PACE原始与验证数据；实机速度参考测量方案；场景尺寸、载荷及学校格式要求。这些缺项影响最终方法复现与结果表述，后续应逐项落实。

## 参考文献

编号沿用项目文献库。正式排版时由参考文献管理器按学校要求生成。

[1] Long, Junfeng; Wang, ZiRui; Li, Quanyi; Cao, Liu; Gao, Jiawei; Pang, Jiangmiao. [Hybrid Internal Model: Learning Agile Legged Locomotion with Simulated Robot Response](https://proceedings.iclr.cc/paper_files/paper/2024/hash/3c6bd2021c10462c5164638d22f3d5d8-Abstract-Conference.html). The Twelfth International Conference on Learning Representations, 2024.

[2] Bjelonic, Filip; Tischhauser, Fabian; Hutter, Marco. [Towards bridging the gap: Systematic sim-to-real transfer for diverse legged robots](https://arxiv.org/abs/2509.06342). The International Journal of Robotics Research, 2026. DOI: 10.1177/02783649261459628.

[3] Fu, Zipeng; Kumar, Ashish; Malik, Jitendra; Pathak, Deepak. [Minimizing Energy Consumption Leads to the Emergence of Gaits in Legged Robots](https://proceedings.mlr.press/v164/fu22a.html). Proceedings of the 5th Conference on Robot Learning, 2022, 164: 928–937.

[4] Liang, Boyuan; Sun, Lingfeng; Zhu, Xinghao; Zhang, Bike; Xiong, Ziyin; Wang, Yixiao; Li, Chenran; Sreenath, Koushil; Tomizuka, Masayoshi. [Adaptive Energy Regularization for Autonomous Gait Transition and Energy-Efficient Quadruped Locomotion](https://arxiv.org/abs/2403.20001). 2025 IEEE International Conference on Robotics and Automation (ICRA), 2025.

[5] Aractingi, Michel; Léziart, Pierre-Alexandre; Flayols, Thomas; Perez, Julien; Silander, Tomi; Souères, Philippe. [Controlling the Solo12 quadruped robot with deep reinforcement learning](https://pmc.ncbi.nlm.nih.gov/articles/PMC10366154/). Scientific Reports, 2023, 13: 11945. DOI: 10.1038/s41598-023-38259-7.

[6] Shafiee, Milad; Bellegarda, Guillaume; Ijspeert, Auke. [Viability leads to the emergence of gait transitions in learning agile quadrupedal locomotion on challenging terrains](https://www.nature.com/articles/s41467-024-47443-w). Nature Communications, 2024, 15: 3073. DOI: 10.1038/s41467-024-47443-w.

[7] Tan, Jie; Zhang, Tingnan; Coumans, Erwin; Iscen, Atil; Bai, Yunfei; Hafner, Danijar; Bohez, Steven; Vanhoucke, Vincent. [Sim-to-Real: Learning Agile Locomotion For Quadruped Robots](https://roboticsproceedings.org/rss14/p10.html). Proceedings of Robotics: Science and Systems, 2018. DOI: 10.15607/RSS.2018.XIV.010.

[8] Hwangbo, Jemin; Lee, Joonho; Dosovitskiy, Alexey; Bellicoso, Dario; Tsounis, Vassilios; Koltun, Vladlen; Hutter, Marco. [Learning agile and dynamic motor skills for legged robots](https://arxiv.org/abs/1901.08652). Science Robotics, 2019, 4(26): eaau5872. DOI: 10.1126/scirobotics.aau5872.

[9] Kumar, Ashish; Fu, Zipeng; Pathak, Deepak; Malik, Jitendra. [RMA: Rapid Motor Adaptation for Legged Robots](https://roboticsproceedings.org/rss17/p011.html). Proceedings of Robotics: Science and Systems, 2021. DOI: 10.15607/RSS.2021.XVII.011.

[10] Campanaro, Luigi; Gangapurwala, Siddhant; Merkt, Wolfgang; Havoutis, Ioannis. [Learning and deploying robust locomotion policies with minimal dynamics randomization](https://proceedings.mlr.press/v242/campanaro24a.html). Proceedings of the 6th Annual Learning for Dynamics & Control Conference, 2024, 242: 578–590.

[11] Lee, Joonho; Hwangbo, Jemin; Wellhausen, Lorenz; Koltun, Vladlen; Hutter, Marco. [Learning quadrupedal locomotion over challenging terrain](https://arxiv.org/abs/2010.11251). Science Robotics, 2020, 5(47): eabc5986. DOI: 10.1126/scirobotics.abc5986.

[12] Miki, Takahiro; Lee, Joonho; Hwangbo, Jemin; Wellhausen, Lorenz; Koltun, Vladlen; Hutter, Marco. [Learning robust perceptive locomotion for quadrupedal robots in the wild](https://arxiv.org/abs/2201.08117). Science Robotics, 2022, 7(62): eabk2822. DOI: 10.1126/scirobotics.abk2822.

[13] Rudin, Nikita; Hoeller, David; Reist, Philipp; Hutter, Marco. [Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning](https://proceedings.mlr.press/v164/rudin22a.html). Proceedings of the 5th Conference on Robot Learning, 2022, 164: 91–100.

[14] Schulman, John; Wolski, Filip; Dhariwal, Prafulla; Radford, Alec; Klimov, Oleg. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). arXiv preprint, 2017. arXiv:1707.06347.

[15] Kordos, Loukas; Franz, Leonard T.; Rappenecker, Simon; Hausdoerfer, Oliver; Schoellig, Angela P.; Kolev, Pavel; Martius, Georg. [LoComposition: Terrain-Adaptive Energy-Efficient Quadruped Locomotion without Gait Priors](https://arxiv.org/abs/2606.15896). arXiv preprint, 2026. arXiv:2606.15896.

