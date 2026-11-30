# PACE 与运行依赖资料

2026-11-30 按用户要求精简后，本目录只跟踪 PACE 数据和运行依赖包。训练权重改为单独保存的[7个最新checkpoint](../checkpoints/README.md)。本机原始日志和旧压缩包全部保留。

| 包 | 内容 | 解压位置 |
| --- | --- | --- |
| `pace-data-and-results.tar.gz` | 两批原始CSV/PDF、四套转换数据、PACE历史辨识运行及参数结果 | 独立资料目录 |
| `supporting-files.tar.gz` | 本机rsl_rl editable源码、UIKA USD预览、历史测试 | 独立支持文件目录 |

恢复步骤见[环境与资料恢复](../../docs/reproducibility/2026-11-30/README.md)。压缩包使用Git LFS，下载后运行 `sha256sum -c SHA256SUMS`。

- [archives.json](archives.json)：当前两个包的大小、文件数量与SHA-256。
- [files.json](files.json)：当前两个包的内部路径及来源。
- [SHA256SUMS](SHA256SUMS)：当前包的下载校验。

此前的 `training-*.tar.gz`、`hydra-configs.tar.gz` 及旧筛选清单已从当前Git版本移出，仍留在本机原目录；原始完整索引另存本机 `local-full-index/`。这些本地文件已加入忽略规则。旧归档仍可在历史提交中找到，本次没有重写历史。
