# 进度日志

## 会话：2026-07-14

### 阶段 1：探索项目上下文
- **状态：** complete
- 执行的操作：
  - 读取 brainstorming、planning-with-files、RL 迁移审计、TDD 与代码审查技能。
  - 检查分支、远端、提交与 dirty worktree。
  - 执行 `git fetch --all --prune` 更新 GitHub 远端引用。
  - 确认 `uika/master@c1af265` 是包含 UIKA lower 的目标远端。
  - 对比远端/本地 lower rewards，并识别 lower joint target 与 base-height 的姿态耦合。
  - 用户确认新任务使用正常站姿和 `0.33 m` base-height target。
  - 审计本地 rough 拆分提交与 PPO experiment 命名，发现需独立日志目录。
- 创建/修改的文件：
  - `.planning/uika_master_lower_rough/task_plan.md`
  - `.planning/uika_master_lower_rough/findings.md`
  - `.planning/uika_master_lower_rough/progress.md`

### 阶段 2：澄清与方案设计
- **状态：** complete
- 执行的操作：
  - 提出独立配置、继承 lower、通用模板三种方案。
  - 用户批准方案 A：独立 rough normal-gait 配置。

### 阶段 3：设计文档与用户复核
- **状态：** complete
- 执行的操作：
  - 写入 `docs/superpowers/specs/2026-07-14-uika-rough-normal-gait-design.md`。
  - 完成占位符、内部一致性、范围和歧义自检。
  - 仅提交设计文档，commit `8192732`。
  - 用户回复“继续”，批准书面规格。
- 创建/修改的文件：
  - `docs/superpowers/specs/2026-07-14-uika-rough-normal-gait-design.md`

### 阶段 4：测试驱动实现
- **状态：** complete
- 执行的操作：
  - 将获批规格拆为 RED/GREEN/REFACTOR、语义审计、smoke test 和代码审查步骤。
  - 读取迁移 audit checklist、SOP 与 common failure modes。
  - 新增 focused test，覆盖独立注册、runner、normal rough 继承、正常姿态适配和 lower reward 配方。
  - RED：`python3 -m pytest -q tests/test_uika_rough_normal_gait.py` 得到 4 个预期失败；任务/文件/runner 尚不存在。
  - GREEN：新增独立 reward/env/play 配置、两个 task IDs 和独立 PPO runner。
  - `python3 -m pytest -q -p no:cacheprovider tests/test_uika_rough_normal_gait.py`：4 passed。
- 创建/修改的文件：
  - `tests/test_uika_rough_normal_gait.py`
  - `source/himloco_lab/himloco_lab/tasks/locomotion/robots/uika/rough_normal_gait_env_cfg.py`
  - `source/himloco_lab/himloco_lab/tasks/locomotion/robots/uika/__init__.py`
  - `source/himloco_lab/himloco_lab/tasks/locomotion/agents/himloco_rsl_rl_cfg.py`

### 阶段 5：语义审计与运行验证
- **状态：** complete
- 执行的操作：
  - AST 对照远端 lower 与新 reward：28/28项，只有3项获批姿态适配。
  - `check_import_source.py` 确认 Conda Python 使用当前仓库。
  - compileall 与 `git diff --check` 通过。
  - 相关 UIKA suite：24 passed、1个任务外既存失败。
  - 真实 Isaac Sim smoke train：2 env、1 iteration 成功，产出独立 model/log。
  - 重构长行后 focused test 仍为4 passed；全量 suite 为73 passed/15个既存失败。
  - 第二次真实 smoke：21 active rewards，含 `contact_forces=-0.01` 与 `feet_slide=-0.1`。
  - 最终 AST 审计：28/28项、无缺失/额外；7项已知差异（3项姿态、2项追加惩罚、2项用户调权）。
  - 最终相关 suite：20 passed；compileall 与 `git diff --check` 通过。

## 测试结果
| 测试 | 输入 | 预期结果 | 实际结果 | 状态 |
|------|------|---------|---------|------|
| 远端更新 | `git fetch --all --prune` | 获取最新引用且不改工作树 | 成功 | PASS |
| lower 来源审计 | `git show uika/master:.../lower_env_cfg.py` | 找到最新 master lower reward | `c1af265`，与本地 lower 一致 | PASS |
| TDD RED | focused rough normal-gait test | 因功能不存在失败 | 4 failed，原因符合预期 | RED PASS |
| TDD GREEN | focused rough normal-gait test | 全部通过 | 4 passed | PASS |
| Reward AST audit | remote lower vs new reward | 仅3项 intentional diff | 28/28项；无 unexpected diff | PASS |
| Import source | Conda `himloco_lab` | 当前仓库 | 当前仓库路径 | PASS |
| Related UIKA suite | 25 tests | 新任务无回归 | 24 passed；1个既存 flat 速度断言失败 | PARTIAL |
| Isaac Sim smoke train | 新 task，2 env，1 iteration | 完成构建与一次训练 | 成功，20 active rewards，生成 `model_0.pt` | PASS |
| Contact-tuned smoke train | 新 task，2 env，1 iteration | 新惩罚进入 manager | 成功，21 active rewards | PASS |
| Final related suite | 新任务 + lower/pace 相关测试 | 无相关回归 | 20 passed | PASS |
| Full repository suite | 全部 tests | 记录基线 | 73 passed，15个既存失败 | BASELINE FAIL |

## 错误日志
| 时间戳 | 错误 | 尝试次数 | 解决方案 |
|--------|------|---------|---------|
| 2026-07-14 | `pytest: command not found` | 1 | `python3 -m pytest` 可用（pytest 6.2.5） |
| 2026-07-14 | pytest cache 无法写 `/home/esd/project/.pytest_cache` | 1 | 后续加 `-p no:cacheprovider` |
| 2026-07-14 | flat test 期望 `+1.0`，用户 play 配置为 `-0.3` | 1 | 与本任务无关，保留用户改动并报告 |
| 2026-07-14 | 全量 suite 15 failures | 1 | 分类为既存/任务外；focused 与 runtime 验证通过 |

### 阶段 2B：追加足端惩罚设计
- **状态：** complete
- 执行的操作：
  - 收到追加足端惩罚需求，随后用户纠正为 `contact_forces` / `feet_slide`。
  - 暂停代码 reviewer，避免审查过时版本。
  - 核对公式：`contact_forces` 累加超过阈值的足端冲击力；`feet_slide` 统计接触脚水平滑动速度。
  - 当前 normal velocity 基线为 `contact_forces=-1e-2`、threshold `100 N`、`feet_slide=-0.1`。
  - 用户选择方案 A；已更新设计规格中的 reward 差异、测试要求和 non-goal。
  - 自检并提交追加规格，commit `2affdd2`。
  - 用户回复“继续”，批准更新后的书面规格。

### 阶段 4B：contact forces/feet slide TDD
- **状态：** complete
- 执行的操作：
  - 更新测试；首次运行被用户并行 `upward=0.25` 改动截断。
  - 保留用户改动并同步测试后，取得正确 RED：`contact_forces = None`。
  - 最小实现 `contact_forces=-1e-2/100 N` 与 `feet_slide=-0.1`。
  - focused GREEN：4 passed。
  - AST audit：28/28项，无缺失/额外；6项已知差异。
  - 第二次真实 smoke：2 env/1 iteration 成功，21 active rewards。
  - 用户随后将 `undesired_contacts` 调为 `-1.0`；已保留并加入显式断言。
  - 最终 audit 更新为7项已知差异；相关测试20 passed。

### 阶段 6：代码审查与交付
- **状态：** complete
- 执行的操作：
  - 独立 reviewer 确认配置隔离、28项覆盖、姿态适配、足端惩罚、注册和 runtime 行为正确，无 Critical 问题。
  - 修复 Important：用锁定 `c1af265` 的28项 normalized-AST 指纹清单取代松散字符串断言，显式白名单7项差异，并校验6项继承 reward。
  - 修复 Minor：设计文档记录用户保留的 `upward=0.25` 与 `undesired_contacts=-1.0`。
  - 修复后相关 suite 20 passed，compileall 与 `git diff --check` 通过。
  - 复审结论：无剩余 Critical/Important，ready to merge。
  - 追加 inherited-name 集合断言，防止将来新增 base reward 被静默继承。

## 五问重启检查
| 问题 | 答案 |
|------|------|
| 我在哪里？ | 阶段 1：探索上下文 |
| 我要去哪里？ | 设计、TDD 实现、语义审计、交付 |
| 目标是什么？ | 新建独立 rough 环境，采用最新 master lower reward，保留本地默认关节角 |
| 我学到了什么？ | 见 findings.md |
| 我做了什么？ | 已安全 fetch 远端并建立独立计划 |
