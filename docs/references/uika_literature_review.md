# UIKA：HIMLoco、能量奖励与 PACE 参考文献初版

检索与核实日期：2026-09-24。范围为当前毕业论文路线的 15 篇精选起步文献，不是领域穷尽检索或最终参考文献数量要求。使用 nature-academic-search 技能；本次学术 MCP 不可用，通过 arXiv、正式论文集、出版商及作者页面核实。未限定 Nature 系列刊物，以主题相关性为准。

对应导入文件：[BibTeX 文献库](uika_references.bib)。可导入 Zotero 或用于 LaTeX；最终按学校格式输出引用。

## 先定位你记忆中的能量论文

- 若记得“只从能量目标出发，自己出现 walk/trot/bounce”，优先看 [3] Fu 等。
- 若记得“随速度变化的能量奖励、按距离归一化、ANYmal-C/Go1”，优先看 [4] Liang 等。
- 若记得“电损耗、机械功、势能、四项奖励、参数辨识”，优先看 [2] PACE 对应论文。PACE 本身就包含能量奖励，不能仅作为参数辨识工具介绍。
- 若记得“关节摩擦、焦耳损耗、Solo12”，看 [5]。

尚不能确认用户记忆中的唯一论文。建议阅读顺序：[1] HIMLoco → [2] PACE → [3] Fu → [4] Liang → [5] Solo12 → [6] viability。

## 文献地图

| 编号 | 优先级 | 文献简称 | 类别 | 年份 |
| --- | --- | --- | --- | --- |
| 1 | 必读 | [long2024him](https://proceedings.iclr.cc/paper_files/paper/2024/hash/3c6bd2021c10462c5164638d22f3d5d8-Abstract-Conference.html) | 核心方法 | 2024 |
| 2 | 必读；能量论文候选 | [bjelonic2026pace](https://arxiv.org/abs/2509.06342) | 核心方法 | 2026 |
| 3 | 必读；能量论文候选 | [fu2022energy](https://proceedings.mlr.press/v164/fu22a.html) | 能量奖励 | 2022 |
| 4 | 必读；能量论文候选 | [liang2025adaptiveenergy](https://arxiv.org/abs/2403.20001) | 能量奖励 | 2025 |
| 5 | 重点 | [aractingi2023solo12](https://pmc.ncbi.nlm.nih.gov/articles/PMC10366154/) | 能量奖励 | 2023 |
| 6 | 重点 | [shafiee2024viability](https://www.nature.com/articles/s41467-024-47443-w) | 能量奖励 | 2024 |
| 7 | 重点 | [tan2018simtoreal](https://roboticsproceedings.org/rss14/p10.html) | 辨识与迁移 | 2018 |
| 8 | 重点 | [hwangbo2019agile](https://arxiv.org/abs/1901.08652) | 辨识与迁移 | 2019 |
| 9 | 重点 | [kumar2021rma](https://roboticsproceedings.org/rss17/p011.html) | 辨识与迁移 | 2021 |
| 10 | 补充 | [campanaro2024minimal](https://proceedings.mlr.press/v242/campanaro24a.html) | 辨识与迁移 | 2024 |
| 11 | 重点 | [lee2020terrain](https://arxiv.org/abs/2010.11251) | 复杂地形 | 2020 |
| 12 | 补充 | [miki2022perceptive](https://arxiv.org/abs/2201.08117) | 复杂地形 | 2022 |
| 13 | 重点 | [rudin2022minutes](https://proceedings.mlr.press/v164/rudin22a.html) | 训练基础 | 2022 |
| 14 | 基础 | [schulman2017ppo](https://arxiv.org/abs/1707.06347) | 训练基础 | 2017 |
| 15 | 跟进 | [kordos2026locomposition](https://arxiv.org/abs/2606.15896) | 近期相关工作 | 2026 |

## 逐篇书目信息与用途

### [1] Hybrid Internal Model: Learning Agile Legged Locomotion with Simulated Robot Response

- 作者：Long, Junfeng; Wang, ZiRui; Li, Quanyi; Cao, Liu; Gao, Jiawei; Pang, Jiangmiao。
- 出版：The Twelfth International Conference on Learning Representations，2024。
- 未补填未经核实的 DOI。 [核实来源/原文入口](https://proceedings.iclr.cc/paper_files/paper/2024/hash/3c6bd2021c10462c5164638d22f3d5d8-Abstract-Conference.html)；[补充入口](https://arxiv.org/abs/2312.11460)。
- 用于论文：HIMLoco 算法基础：本体感知、速度估计、隐式状态表示与策略学习。用于方法基础及基线定义。
- 阅读边界：采用 ICLR 正式版本作者顺序（Cao 在 Gao 前），与 arXiv 摘要页顺序不同。你的奖励和执行器修改应与原方法分开描述。
- 核实深度：正式会议元数据、摘要已核实。
- BibTeX key：`long2024him`。

### [2] Towards bridging the gap: Systematic sim-to-real transfer for diverse legged robots

- 作者：Bjelonic, Filip; Tischhauser, Fabian; Hutter, Marco。
- 出版：The International Journal of Robotics Research，2026。
- DOI：10.1177/02783649261459628。 [核实来源/原文入口](https://arxiv.org/abs/2509.06342)；[补充入口](https://arxiv.org/html/2509.06342v2)。
- 用于论文：PACE 同时涉及执行器参数辨识、物理能量损耗模型及简化奖励。重点阅读参数辨识、2.3.3 Rewards、模型验证与实机能量评估。
- 阅读边界：不应把 PACE 仅写成参数辨识工具。其能量目标涉及电损耗、机械功及重力势能项，不能等同于 sum(abs(tau*qdot))。使用时核对公式符号、量纲、奖励权重和代码实现。
- 核实深度：arXiv v2 正文相关部分已查阅；期刊名、年份及 DOI 由作者 arXiv 记录核实；出版商页访问失败，卷期页码留空。
- BibTeX key：`bjelonic2026pace`。

### [3] Minimizing Energy Consumption Leads to the Emergence of Gaits in Legged Robots

- 作者：Fu, Zipeng; Kumar, Ashish; Malik, Jitendra; Pathak, Deepak。
- 出版：Proceedings of the 5th Conference on Robot Learning，2022，164：928–937。
- 未补填未经核实的 DOI。 [核实来源/原文入口](https://proceedings.mlr.press/v164/fu22a.html)；[补充入口](https://energy-locomotion.github.io/)。
- 用于论文：研究机械能最小化与自然步态形成，包含平地和粗糙地形。用于说明能量目标可以影响步态组织，而非只作为小权重惩罚。
- 阅读边界：会议是 CoRL 2021，正式 PMLR 论文集年份为 2022。本库按正式论文集引用；不是证明任意能量惩罚都能改善越障。
- 核实深度：正式论文集元数据、摘要及部分原文已核实。
- BibTeX key：`fu2022energy`。

### [4] Adaptive Energy Regularization for Autonomous Gait Transition and Energy-Efficient Quadruped Locomotion

- 作者：Liang, Boyuan; Sun, Lingfeng; Zhu, Xinghao; Zhang, Bike; Xiong, Ziyin; Wang, Yixiao; Li, Chenran; Sreenath, Koushil; Tomizuka, Masayoshi。
- 出版：2025 IEEE International Conference on Robotics and Automation (ICRA)，2025。
- 未补填未经核实的 DOI。 [核实来源/原文入口](https://arxiv.org/abs/2403.20001)；[补充入口](https://arxiv.org/html/2403.20001v2)。
- 用于论文：基于距离归一化与速度相关能量正则化，分析能量目标、速度跟踪和自主步态变化。重点阅读能量奖励定义和权重实验。
- 阅读边界：2024 首发预印本，v2 标注 ICRA 2025 并新增作者，按 v2 记录。保留辅助正则项，并非只用能量一个奖励。IEEE 元数据未成功读取，正式 DOI/页码不填。
- 核实深度：arXiv v2 元数据及正文奖励章节已查阅。
- BibTeX key：`liang2025adaptiveenergy`。

### [5] Controlling the Solo12 quadruped robot with deep reinforcement learning

- 作者：Aractingi, Michel; Léziart, Pierre-Alexandre; Flayols, Thomas; Perez, Julien; Silander, Tomi; Souères, Philippe。
- 出版：Scientific Reports，2023，13：11945。
- DOI：10.1038/s41598-023-38259-7。 [核实来源/原文入口](https://pmc.ncbi.nlm.nih.gov/articles/PMC10366154/)。
- 用于论文：Solo12 强化学习部署，能量代价涉及关节摩擦和焦耳损耗。用于联系物理损耗、奖励和开源平台部署。
- 阅读边界：应先核对 UIKA 电机参数与可测信号，再决定是否采用同类损耗模型。
- 核实深度：原文及书目信息已查阅。
- BibTeX key：`aractingi2023solo12`。

### [6] Viability leads to the emergence of gait transitions in learning agile quadrupedal locomotion on challenging terrains

- 作者：Shafiee, Milad; Bellegarda, Guillaume; Ijspeert, Auke。
- 出版：Nature Communications，2024，15：3073。
- DOI：10.1038/s41467-024-47443-w。 [核实来源/原文入口](https://www.nature.com/articles/s41467-024-47443-w)。
- 用于论文：讨论步态变化中能量效率与可持续稳定运动条件的关系，覆盖平地与跨沟场景。用于讨论复杂地形下为什么必须同时评价成功率和能耗。
- 阅读边界：作为机制与评价视角参考，不视为 HIMLoco 的直接替代或只依赖能量最小化的证据。
- 核实深度：出版商原文与书目信息已查阅。
- BibTeX key：`shafiee2024viability`。

### [7] Sim-to-Real: Learning Agile Locomotion For Quadruped Robots

- 作者：Tan, Jie; Zhang, Tingnan; Coumans, Erwin; Iscen, Atil; Bai, Yunfei; Hafner, Danijar; Bohez, Steven; Vanhoucke, Vincent。
- 出版：Proceedings of Robotics: Science and Systems，2018。
- DOI：10.15607/RSS.2018.XIV.010。 [核实来源/原文入口](https://roboticsproceedings.org/rss14/p10.html)。
- 用于论文：系统辨识、执行器模型、延迟与随机化结合的经典仿真到实机工作。用于解释迁移误差来源。
- 阅读边界：与 PACE 比较方法思路，不将早期平台上的结果直接移用于 UIKA。
- 核实深度：正式论文集及原文摘要已核实。
- BibTeX key：`tan2018simtoreal`。

### [8] Learning agile and dynamic motor skills for legged robots

- 作者：Hwangbo, Jemin; Lee, Joonho; Dosovitskiy, Alexey; Bellicoso, Dario; Tsounis, Vassilios; Koltun, Vladlen; Hutter, Marco。
- 出版：Science Robotics，2019，4(26)：eaau5872。
- DOI：10.1126/scirobotics.aau5872。 [核实来源/原文入口](https://arxiv.org/abs/1901.08652)。
- 用于论文：学习执行器动力学并支持四足强化学习实机部署。用于对比数据驱动执行器模型与 PACE 参数化模型的路线。
- 阅读边界：引用为相关方法；若不实现 actuator network，不列为已完成实验基线。
- 核实深度：作者预印本与 ETH 机构书目信息已核实。
- BibTeX key：`hwangbo2019agile`。

### [9] RMA: Rapid Motor Adaptation for Legged Robots

- 作者：Kumar, Ashish; Fu, Zipeng; Pathak, Deepak; Malik, Jitendra。
- 出版：Proceedings of Robotics: Science and Systems，2021。
- DOI：10.15607/RSS.2021.XVII.011。 [核实来源/原文入口](https://roboticsproceedings.org/rss17/p011.html)。
- 用于论文：基于历史信息的在线适应，为 HIMLoco 的状态表示与适应路线提供相关工作背景。
- 阅读边界：在线适应与离线 PACE 参数辨识解决问题的方式不同，综述中需区分。
- 核实深度：正式论文集元数据与摘要已核实。
- BibTeX key：`kumar2021rma`。

### [10] Learning and deploying robust locomotion policies with minimal dynamics randomization

- 作者：Campanaro, Luigi; Gangapurwala, Siddhant; Merkt, Wolfgang; Havoutis, Ioannis。
- 出版：Proceedings of the 6th Annual Learning for Dynamics & Control Conference，2024，242：578–590。
- 未补填未经核实的 DOI。 [核实来源/原文入口](https://proceedings.mlr.press/v242/campanaro24a.html)。
- 用于论文：通过随机力注入研究少量动力学随机化下的迁移。用于讨论辨识与鲁棒性训练的替代和互补关系。
- 阅读边界：不能据此宣称系统辨识普遍必要，或动力学随机化越多越好。
- 核实深度：正式论文集元数据与摘要已核实。
- BibTeX key：`campanaro2024minimal`。

### [11] Learning quadrupedal locomotion over challenging terrain

- 作者：Lee, Joonho; Hwangbo, Jemin; Wellhausen, Lorenz; Koltun, Vladlen; Hutter, Marco。
- 出版：Science Robotics，2020，5(47)：eabc5986。
- DOI：10.1126/scirobotics.abc5986。 [核实来源/原文入口](https://arxiv.org/abs/2010.11251)。
- 用于论文：本体感知驱动的复杂自然地形运动，适合支撑 UIKA 盲走路线的背景与地形评测设计。
- 阅读边界：仅能引用其测试条件下的结果，不沿用宣传性全地形表述。
- 核实深度：作者预印本、原文首页及期刊书目信息已核实。
- BibTeX key：`lee2020terrain`。

### [12] Learning robust perceptive locomotion for quadrupedal robots in the wild

- 作者：Miki, Takahiro; Lee, Joonho; Hwangbo, Jemin; Wellhausen, Lorenz; Koltun, Vladlen; Hutter, Marco。
- 出版：Science Robotics，2022，7(62)：eabk2822。
- DOI：10.1126/scirobotics.abk2822。 [核实来源/原文入口](https://arxiv.org/abs/2201.08117)。
- 用于论文：融合外感知和本体感知的地形运动，用于说明感知控制路线及复杂地形应用背景。
- 阅读边界：若 UIKA 没有地形感知，这篇属于相关工作，不能直接按同等输入条件比较。
- 核实深度：作者预印本元数据与摘要已核实。
- BibTeX key：`miki2022perceptive`。

### [13] Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning

- 作者：Rudin, Nikita; Hoeller, David; Reist, Philipp; Hutter, Marco。
- 出版：Proceedings of the 5th Conference on Robot Learning，2022，164：91–100。
- 未补填未经核实的 DOI。 [核实来源/原文入口](https://proceedings.mlr.press/v164/rudin22a.html)。
- 用于论文：大规模并行训练与地形课程，用于训练流程和课程学习章节。
- 阅读边界：CoRL 2021、PMLR 2022；不要把该论文当成 Isaac Lab 本身的正式引用。
- 核实深度：正式论文集元数据与摘要已核实。
- BibTeX key：`rudin2022minutes`。

### [14] Proximal Policy Optimization Algorithms

- 作者：Schulman, John; Wolski, Filip; Dhariwal, Prafulla; Radford, Alec; Klimov, Oleg。
- 出版：arXiv 预印本，2017。
- arXiv：1707.06347。 [核实来源/原文入口](https://arxiv.org/abs/1707.06347)。
- 用于论文：PPO 算法引用，用于策略优化目标和训练基础。
- 阅读边界：为预印本，不虚构期刊或会议。
- 核实深度：作者预印本元数据与摘要已核实。
- BibTeX key：`schulman2017ppo`。

### [15] LoComposition: Terrain-Adaptive Energy-Efficient Quadruped Locomotion without Gait Priors

- 作者：Kordos, Loukas; Franz, Leonard T.; Rappenecker, Simon; Hausdoerfer, Oliver; Schoellig, Angela P.; Kolev, Pavel; Martius, Georg。
- 出版：arXiv 预印本，2026。
- arXiv：2606.15896。 [核实来源/原文入口](https://arxiv.org/abs/2606.15896)。
- 用于论文：将任务奖励、运行约束、能量目标和地形感知分开处理，与复杂地形下的能量控制主题直接相关。
- 阅读边界：2026 年预印本；涉及外感知，不能直接等同于仅本体感知方案。当前仅核实元数据和摘要，需进一步精读。
- 核实深度：预印本元数据与摘要已核实。
- BibTeX key：`kordos2026locomposition`。

## 与毕业论文的对应关系

| 论文内容 | 优先参考 | 应提取的内容 |
| --- | --- | --- |
| 强化学习运动控制与基线 | 1、9、13、14 | 观测、状态表示、动作、PPO 与训练设置 |
| 能量奖励设计 | 2、3、4、5 | 物理量、符号、归一化、权重与辅助奖励 |
| 执行器辨识与仿真到实机 | 2、7、8、10 | 激励数据、辨识参数、验证集、延迟与随机化 |
| 复杂地形评测 | 1、6、11、12、15 | 地形尺寸、成功定义、速度误差、稳定性与能耗 |

## 对现有 UIKA 路线的直接影响

1. 当前 `energy`/`joint_power` 实现是关节机械功率绝对值之和；这与电池耗电、净机械功和 PACE 的物理损耗模型不同。选定能量论文后逐项核对定义再修改。
2. PACE 原论文已将能量模型与辨识结合。你的工作应准确表述为在 HIMLoco 与 UIKA 上的适配、实际奖励改动与实验验证；不能把“能量奖励＋辨识”组合本身称为首次提出。
3. PACE v2 在其测试设置中不使用动力学参数随机化，但仍随机化地面摩擦、推力及地形。现有 UIKA 配置包含辨识参数随机化，这是与参考方法不同的设计，应单独记录与评估。
4. 用“原始 UIKA 适配基线 / 仅改奖励 / 仅辨识 / 两者结合”区分贡献；具体基线不能把原方法已有的能量正则项删除后声称是原始方法。
5. 同路线与相近实际速度下报告能量或电耗，同时报告成功率与失败情况。不能用原地站立、提前失败或速度降低带来的低能耗证明控制更好。

## 版本与访问记录

- HIMLoco 正式 ICLR 作者顺序与 arXiv 摘要页不同，库内采用正式会议顺序。
- Fu 与 Rudin 两篇属于 CoRL 2021，正式 PMLR 书目年份为 2022。
- Adaptive Energy Regularization 首发于 2024，v2 标注 ICRA 2025；库内采用 v2 作者列表及会议年份。IEEE 页面未提供可读元数据，因此未填写未独立核实的正式 DOI/页码。
- PACE 文档仍给出 2025 预印本引用；作者 arXiv v2 标注 IJRR 2026 和期刊 DOI。库内采用该期刊信息，不虚构卷期页码。
- OpenReview 有浏览器校验，HIMLoco 改用正式 ICLR 论文集核实；部分 PMC 页面不可读时改用出版商原文。
- [15] 为预印本，不与已发表论文混淆。此表以书目信息及摘要核实为基础，仅重点论文查阅了方法部分，尚不等同于 15 篇全文精读。

