# 训练与 Play 检查

日期：2026-11-30。实际环境见[恢复说明](README.md)。检查使用独立 `migration_check_20261130` 日志目录；播放使用既有 checkpoint 的副本，保留原导出文件。

## 已完成

| master 任务 | 训练：2 环境、1 迭代 | Play：1 环境、100 步、录制视频 | 播放权重 |
| --- | --- | --- | --- |
| UIKA-Velocity | 成功，exit 0 | 成功，exit 0 | uika/wen/model_42200.pt |
| UIKA-Flat-Velocity | 成功，exit 0 | 成功，exit 0 | uika_flat/2026-07-13_18-40-33/model_4600.pt |
| UIKA-Lower-Velocity | 成功，exit 0 | 成功，exit 0 | uika_lower/2026-07-10_20-30-51/model_0.pt |
| UIKA-Parkour-Velocity | 成功，exit 0 | 成功，exit 0 | uika/wen/model_42200.pt |
| UIKA-Rough-Normal-Gait | 成功，exit 0 | 成功，exit 0 | uika_rough_normal_gait/2026-07-15_02-45-26/model_49999.pt |

表内 Play 均为 headless + --video，实际经过渲染、模型推理与视频写出；JIT/ONNX 导出成功。低姿态此处使用 model_0 只检查接口，不能当成训练完成的低姿态性能。Parkour 使用普通策略检查该环境的加载和推理，不构成越障成功率。

[逐项命令与退出码](validation/results.json)，[正常速度训练日志](validation/train_velocity.txt)，其余原始输出位于同目录 validation。

## 本次发现并修复

1. Gymnasium RecordVideo 预期五返回值，HIMLoco 环境返回六值，导致 --video 首步报错。新增局部录像包装器，保留重置前观测；两个实际生成/读取 MP4 的回归测试通过。修复提交 `11a7725`。
2. GUI + --video 在 Sim 5.0 上回退至上游 Sim 5.1 rendering experience，导入器版本依赖无法解析。GUI 录像/相机改用仓库已有的 5.0 experience，并保留 cameras_enabled 标记；36 项兼容性测试通过。可见窗口也完成粗糙地形策略的 100 步播放与录制，exit 0，用时 30.4 秒，见 [GUI 结果](validation/gui-result.json) 和 [GUI 日志](validation/play_gui.txt)。

3. 默认相机对准世界原点，实际视频中机器人不在画面。新增可选 `--follow_robot`，仅改变查看视角；跟随视角 GUI 录像 100 步、exit 0，实际检查视频帧可见机器人。见 [命令与结果](validation/gui-follow-result.json)、[运行日志](validation/play_gui_follow.txt) 和 [录像帧](validation/rough-play.png)。

以上是有限时长的启动、训练迭代、模型加载与录像检查。正式运动性能、独立实机迁移效果和论文对照实验需要另行评测。
