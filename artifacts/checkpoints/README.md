# 保留的 7 个最新训练 checkpoint

2026-11-30 按用户要求精简：每次训练只保存最后一个 checkpoint 和当时的 `params/` 配置。7 个权重共 46,092,151 字节（约 46.1 MB）。本机原始 `logs/` 和之前的归档包全部保留。

| 训练目录（相对 `himloco_rsl_rl/`） | 训练任务 | 最后 checkpoint | 当时场景 |
| --- | --- | --- | --- |
| [uika_rough_normal_gait/2026-07-15_02-45-26](himloco_rsl_rl/uika_rough_normal_gait/2026-07-15_02-45-26) | `UIKA-Rough-Normal-Gait` | `model_49999.pt` | 正常姿态、混合粗糙地形 |
| [uika_rough_normal_gait/2026-07-14_23-21-39](himloco_rsl_rl/uika_rough_normal_gait/2026-07-14_23-21-39) | `UIKA-Rough-Normal-Gait` | `model_5000.pt` | 正常姿态、混合粗糙地形 |
| [uika/2026-07-14_16-58-29](himloco_rsl_rl/uika/2026-07-14_16-58-29) | `UIKA-Velocity` | `model_10600.pt` | 混合粗糙地形；从当天 14:36 的训练续训 |
| [uika/2026-07-14_14-36-26](himloco_rsl_rl/uika/2026-07-14_14-36-26) | `UIKA-Velocity` | `model_3000.pt` | 混合粗糙地形 |
| [uika/2026-07-13_21-25-21](himloco_rsl_rl/uika/2026-07-13_21-25-21) | `UIKA-Velocity` | `model_22100.pt` | 混合粗糙地形 |
| [uika_flat/2026-07-13_18-40-33](himloco_rsl_rl/uika_flat/2026-07-13_18-40-33) | `UIKA-Flat-Velocity` | `model_4600.pt` | 平地 |
| [uika/2026-07-11_08-59-12](himloco_rsl_rl/uika/2026-07-11_08-59-12) | `UIKA-Parkour-Velocity` | `model_49999.pt` | BridgeA 地形、航点指令 |

任务名依据对应时间的 Hydra 记录核对，场景依据保存的 `params/env.yaml`。历史配置与当前 Play 默认配置可能不同；最后保存的权重不自动代表性能最佳。

## 下载和恢复

在仓库根目录执行：

```bash
git lfs pull --include="artifacts/checkpoints/**/*.pt"
cd artifacts/checkpoints
sha256sum -c SHA256SUMS
cd ../..
mkdir -p logs/himloco_rsl_rl
cp -an artifacts/checkpoints/himloco_rsl_rl/. logs/himloco_rsl_rl/
```

`cp -an` 保留目标目录中已有文件。每个权重附带 `env.yaml`、`agent.yaml`、`deploy.yaml` 和环境配置源码快照。当前快照不再包含其他训练权重、TensorBoard 曲线、历史导出模型、训练 ZIP 或全部 Hydra 记录。

- [机器可读清单](checkpoints.json)
- [校验值](SHA256SUMS)
- [环境与 Play 启动说明](../../docs/reproducibility/2026-11-30/README.md)
- [PACE 与依赖资料](../thesis-20261130/README.md)

旧的大范围训练归档已移出当前版本，但仍存在于历史提交及本机；此次精简没有重写 Git 历史。
