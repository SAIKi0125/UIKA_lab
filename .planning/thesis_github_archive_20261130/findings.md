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

- 归档最终为15包、6,339,608,833字节（以archives.json合计为准）、5065文件；包含805个model checkpoint和独有成果ZIP。15包本地SHA256检查均通过。
- GitHub master已到a1a7a22；takeoff更新到317b97b，lower和parkour标签以独立分支保留。
- 全部5个master训练/Play接口小规模验证成功，GUI+视频成功；--follow_robot使录制画面可见机器人。
- 正从全新GitHub克隆中回下载3个样本包作恢复验证，不复用本地LFS缓存。

- 最终恢复核验成功，3个远程下载包共560724493字节，清单一致，恢复后train/play均exit0。原环境未重装；此限制已写入验证记录。

## 最新筛选要求（覆盖上述大范围归档口径）

用户明确仅在GitHub当前版本保留列出的7次最近训练各自最后一个checkpoint，且不删除任何本地训练文件。现将7个权重及对应配置放在 artifacts/checkpoints/，总权重46.1MB。之前12份训练包和Hydra历史包已取消跟踪并忽略，原文件仍在本机。原完整索引保存在本机 artifacts/thesis-20261130/local-full-index/；PACE与运行依赖两个包继续跟踪。历史提交未改写。
