# 发现

- master 与 GitHub uika/master 均为 de99bdb。
- 远程只有 master、takeoff、teacherstudent；本地另有 lower、parkour。
- 论文正文、Word、参考文献、报题材料、AGENTS.md 以及历史规划和问题记录均未跟踪。
- .gitignore 忽略 logs、outputs、部分 tests；.gitattributes 已对 pt 等使用 LFS。
- 2026-11-09 材料索引引用仓库外原始扫频目录和 Walking_Eagle-Play PACE 工程，需实际备份而非只保存绝对路径。
- GitHub SSH 首次受沙箱阻止，使用要求的提权重试后成功。

- 用户确认实机视频在手机，仿真视频后续录制；本次追加实际训练/Play 检查。
- 原始 CSV 已找到新路径 /home/esd/project/uika_sweep_logs(2)/uika_sweep_logs，另有旧批次 (1)。
- PACE 工程 main@4e6c37d 已与远程一致，但 data 和 logs 未跟踪。
- 日志约 46 GB，6654 个 pt；每次训练最后一个 checkpoint 共 277 份（另有当前检查），约 1.85 GB；命名目录 lower/wen 和成果 zip 需要保留。
- 已验证正常速度任务 2 环境、1 迭代训练 exit 0。
- 实际 Isaac Lab d94504b、0.54.3，存在三个本地修改；需归档补丁。Python 3.11.15、Isaac Sim 5.0.0.0、torch 2.7.0。
