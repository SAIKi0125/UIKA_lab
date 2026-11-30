# UIKA 资料恢复与运行环境

日期：2026-11-30。目标是在换电脑后继续写论文、打开已有策略并开展训练。此次仅归档资料和检查现有入口，未修改控制逻辑。

## GitHub 中的资料

- 主仓库：<https://github.com/SAIKi0125/UIKA_lab>。当前控制代码基准为 `de99bdb8e2b474e6f16b9d6ed84098b85714e519`；归档提交在其后。
- 论文入口：[docs/thesis](../../thesis/README.md)。包含正文 Markdown/Word、实验图片清单、文献库、报题材料与上下文。
- 原始记录：[归档目录](../../../artifacts/thesis-20261130/README.md)。Git LFS 保存压缩包；文件清单和校验值是普通 Git 文件。
- PACE 代码：<https://github.com/SAIKi0125/Walking_Eagle-Play>，本次核对提交 `4e6c37dbda624fbd111846bc842192c0adb77a70` 与远程 main 一致。数据与运行结果另存于本仓库归档。
- `takeoff`、`lower`、`parkour`、`teacherstudent` 保持独立分支；不要为恢复资料把实验分支合并到 master。

历史代码基准：master `de99bdb`，takeoff `317b97b`，lower `2d4ac63`，parkour `5241ed2`，teacherstudent `f30f132`。旧分支的训练入口与模型架构可能不同；本次运行检查覆盖 master 注册的任务。

## 下载资料

先安装 Git 和 Git LFS。仅写论文时可以跳过大文件下载：

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/SAIKi0125/UIKA_lab.git
cd UIKA_lab
git lfs install --local
```

恢复实验资料时：

```bash
git lfs pull --include="artifacts/thesis-20261130/*.tar.gz"
cd artifacts/thesis-20261130
sha256sum -c SHA256SUMS
cd ../..
```

如果压缩包只有几行 `version https://git-lfs.github.com/spec/v1` 文本，说明只取到了指针，需要先完成 `git lfs pull`。

## 恢复权重和训练配置

在新克隆的仓库根目录执行。`--keep-old-files` 遇到已有文件会报错，便于发现目标目录不是空的：

```bash
for bundle in artifacts/thesis-20261130/training-*.tar.gz; do
  tar --keep-old-files -xzf "$bundle"
done
```

归档恢复到原相对路径 `logs/himloco_rsl_rl/` 和 `logs/rsl_rl/`，每个 run 的 `params/`、导出模型和 TensorBoard 文件随权重保存。`logs/` 仍被 Git 忽略，归档包是远程保存的载体。

选择规则：每个训练 run 保留数字编号最大的 `model_*.pt`；`uika/wen`、`uika/lower` 保留全部权重；仅剩压缩包的“过限高杆”结果完整保留。所有导出策略、配置快照、源码差异、训练曲线和已有仿真短片保留。其余中间权重和两个重复来源 ZIP 在 [excluded-files.json](../../../artifacts/thesis-20261130/excluded-files.json) 中列出，仍留在原电脑，未包含在本次精简归档中。

最后一个权重是恢复入口，不代表最优权重。命名目录的完整历史便于后续按真实表现选择。不要使用不带 `--checkpoint` 的自动选择结果作为论文基线；检查用的 `model_0.pt` 也不是训练完成的策略。

TensorBoard 示例：

```bash
tensorboard --logdir logs/himloco_rsl_rl
```

## 恢复 PACE 原始数据

```bash
mkdir -p ../uika-thesis-data
tar --keep-old-files -xzf artifacts/thesis-20261130/pace-data-and-results.tar.gz -C ../uika-thesis-data
git clone https://github.com/SAIKi0125/Walking_Eagle-Play.git ../Walking_Eagle-Play
git -C ../Walking_Eagle-Play checkout 4e6c37dbda624fbd111846bc842192c0adb77a70
cp -an ../uika-thesis-data/Walking_Eagle-Play/. ../Walking_Eagle-Play/
```

原始 CSV/PDF 位于 `../uika-thesis-data/raw-sweeps/uika_sweep_logs_2`（200 Hz、2026-05-21 批次），另存旧批次 `uika_sweep_logs_1`。转换数据含四个数据集，结果含 `logs/pace/uika_sim` 下全部历史参数及运行文件。十二关节完整报告和关键 JSON 也以可浏览文件保存在[证据目录](../../evidence/pace/README.md)。

原 CSV 已从报告中的 `/home/esd/uika_sweep_logs(2)` 移到 `/home/esd/project/uika_sweep_logs(2)`；归档保留报告原文。重跑时显式传入恢复后的 `--logs_dir`，并设置新的 `--output_root`；不要覆盖归档结果。分组脚本中旧绝对路径、默认 `data/uika_sim` 与本报告采用的 `data/uika_sim_200hz_20260521` 不相同，必须依据所选批次设置。每份 JSON 只有 `_meta.target_joint` 指定的关节是该次辨识目标；5 ms 训练步长与 2 ms 辨识步长之间按物理时间换算延迟。

## 本次实际使用的环境

| 组件 | 实测版本 |
| --- | --- |
| 操作系统 | Ubuntu 22.04.5，Linux x86_64 |
| GPU / 驱动 | RTX 3090 24 GB / 580.178.04 |
| Python | 3.11.15 |
| Isaac Sim | 5.0.0.0 |
| Isaac Lab | 0.54.3，提交 `d94504bcf91cb7ab7ff956a2d48ecd1bca82797a`，加本地补丁 |
| PyTorch | 2.7.0，CUDA 构建 12.6 |
| NumPy / Gymnasium | 1.26.0 / 1.2.1 |
| rsl-rl-lib | 5.0.1，本地源码快照 |

完整包清单：[pip-versions.txt](pip-versions.txt)；导入来源与版本：[environment.json](environment.json)；Isaac Lab 未提交改动：[isaaclab-local.patch](isaaclab-local.patch)。该补丁包含 URDF 导入兼容修改及既有其他训练扩展，本次原样保存。当前 UIKA 的 HIMLoco 算法实现位于本仓库 `himloco_lab/rsl_rl/`。

仓库旧教程介绍 Isaac Sim 5.1，不能当成本次 5.0 环境的版本清单。新机器需有支持该软件栈的 NVIDIA GPU 和驱动。

### 新环境安装顺序

下面按本次版本固定恢复；这些命令是恢复步骤，本次未在另一台全新电脑上重新安装整个软件栈。安装后必须执行后文的小规模检查。

```bash
conda create -n uika_thesis python=3.11.15
conda activate uika_thesis
python -m pip install "isaacsim[all,extscache]==5.0.0" --extra-index-url https://pypi.nvidia.com
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126

# 从 UIKA_lab 仓库根目录执行
UIKA_REPO="$PWD"
git clone https://github.com/isaac-sim/IsaacLab.git ../IsaacLab-uika
git -C ../IsaacLab-uika checkout d94504bcf91cb7ab7ff956a2d48ecd1bca82797a
git -C ../IsaacLab-uika apply "$UIKA_REPO/docs/reproducibility/2026-11-30/isaaclab-local.patch"

mkdir -p ../uika-thesis-support
tar --keep-old-files -xzf artifacts/thesis-20261130/supporting-files.tar.gz -C ../uika-thesis-support
python -m pip install -c docs/reproducibility/2026-11-30/pip-versions.txt \
  -e ../IsaacLab-uika/source/isaaclab \
  -e ../IsaacLab-uika/source/isaaclab_assets \
  -e ../IsaacLab-uika/source/isaaclab_rl \
  -e ../IsaacLab-uika/source/isaaclab_tasks \
  -e ../uika-thesis-support/rsl_rl \
  -e source/himloco_lab \
  tensorboard hydra-core onnx onnxruntime moviepy imageio-ffmpeg
```

`pip-versions.txt` 是此机完整非 editable 包版本记录，用作版本约束；不是要求把其中所有其他项目的包都装一遍。PACE 工作另安装 `../Walking_Eagle-Play/source/pace_sim2real`。UIKA 运行不依赖本机其他 editable 工程。

确认 Python 解析到新克隆的位置：

```bash
python -c "import importlib.util as u; print(u.find_spec('himloco_lab').origin); print(u.find_spec('isaaclab').origin)"
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

## 训练与 Play 入口

从仓库根目录运行。恢复后先做小规模训练，使用独立实验名：

```bash
python scripts/himloco_rsl_rl/train.py --task UIKA-Velocity --headless \
  --num_envs 2 --max_iterations 1 --experiment_name restore_check --run_name velocity
```

GUI 播放明确指定归档中的权重：

```bash
python scripts/himloco_rsl_rl/play.py --task UIKA-Velocity-Play --num_envs 1 \
  --checkpoint logs/himloco_rsl_rl/uika/wen/model_42200.pt --real-time \
  env.viewer.origin_type=asset_root env.viewer.asset_name=robot \
  'env.viewer.eye=[3.0,3.0,2.0]' 'env.viewer.lookat=[0.0,0.0,0.0]'

python scripts/himloco_rsl_rl/play.py --task UIKA-Rough-Normal-Gait-Play --num_envs 1 \
  --checkpoint logs/himloco_rsl_rl/uika_rough_normal_gait/2026-07-15_02-45-26/model_49999.pt --real-time \
  env.viewer.origin_type=asset_root env.viewer.asset_name=robot \
  'env.viewer.eye=[3.0,3.0,2.0]' 'env.viewer.lookat=[0.0,0.0,0.0]'
```

上述命令让视角跟随第一个机器人。原默认相机朝向世界原点，在多块地形中可能只拍到地面；只改取景参数，不改变运动任务。

后续录制仿真视频，在相同命令后添加 `--video --video_length 1000`；1000 是仿真步数。视频保存到权重同目录的 `videos/play/`，录制结束自动退出。无显示器时再加 `--headless`。Play 会重导出同目录的 `exported/`，如需保持旧导出文件原样，先复制 checkpoint 到新目录后播放。

完整检查结果及证据见 [运行检查](validation.md)。入口和模型加载检查不等于正式评估运动质量，也不保证另一种 GPU/驱动无需调整。

## 原电脑停用前仍需保留

- 手机里的实机视频，以及对应平台照片、场地尺寸和试验记录。
- 清单中未归档的历史中间 checkpoint，如果以后可能要比较训练中途策略，用外置盘保留原 `logs/`。精简归档没有删除本地任何权重。
- 正式四组实验、独立辨识验证与电源侧测量目前仍是后续论文工作，不是本次备份能补出的数据。
