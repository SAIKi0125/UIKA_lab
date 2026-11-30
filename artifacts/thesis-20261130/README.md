# 2026-11-30 毕业论文实验资料归档

恢复步骤见[环境与资料恢复](../../docs/reproducibility/2026-11-30/README.md)。压缩包由 Git LFS 保存，下载后用 `sha256sum -c SHA256SUMS` 检查。

| 包 | 内容 | 解压位置 |
| --- | --- | --- |
| `training-*.tar.gz` | 选定权重、全部导出策略、配置、源码差异、训练曲线、已有短片及独有的命名成果 ZIP | 新克隆仓库根目录，生成 `logs/` |
| `pace-data-and-results.tar.gz` | 两批原始 CSV/PDF、四套转换数据、PACE 历史运行及参数结果 | 独立资料目录 |
| `hydra-configs.tar.gz` | 历史 `outputs/` 中的 Hydra 配置 | 新克隆仓库根目录或独立资料目录 |
| `supporting-files.tar.gz` | 本机 rsl_rl editable 源码、UIKA USD 预览、被忽略的历史测试 | 独立支持文件目录 |

- [archives.json](archives.json)：包大小、文件数量和 SHA-256。
- [files.json](files.json)：归档包内的相对路径、原始大小、保留原因。
- [selection-summary.json](selection-summary.json)：训练日志筛选数量。
- [excluded-files.json](excluded-files.json)：仍在原电脑但未收入本次精简归档的文件。
- [SHA256SUMS](SHA256SUMS)：下载校验。

各个 training 包都是可独立解压的 tar.gz，按文件边界拆分，不需要先拼接。它们共用同一 `logs/` 路径结构。不要把仅含元数据的小型 LFS 指针当作压缩包。
