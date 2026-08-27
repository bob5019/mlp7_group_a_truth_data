# Adam + LBFGS Training-Strategy Ablation

独立消融实验模块，用于回答两个问题：

1. **Adam 预训练 + LBFGS 微调的两阶段策略是否真的比单独 Adam 更有效？**
2. **LBFGS 的贡献来自优化器切换，还是仅仅来自额外的训练机会？**

本模块**只新增文件**，不修改、删除、重命名任何现有项目文件，也不覆盖
`results/`、`models/`、`figures/` 中已有的实验结果。

---

## Scope / important caveats

- **PyTorch LBFGS ≠ MATLAB trainlm。** 本实验验证的是**当前 PyTorch 复现框架中
  Adam + LBFGS 两阶段优化策略**的作用，而不是论文 MATLAB `trainlm` 的两阶段训练
  —— 原论文并不存在 Adam + LBFGS 两阶段训练。不要把本实验写成“论文两阶段训练消融”。
- **数据说明。** 默认输入 `data/synthetic_group_a.csv` 是本项目基于论文 Table 2
  Response Surface（RS）模型生成的 **RS-based synthetic dataset**，不是论文原始的
  NovelAire 32,975 条数据。本实验不声称复现了原始 NovelAire 数据集。

---

## Purpose

当前原始训练流程是：

```
随机初始化 → Adam 预训练 → Adam 最佳权重 → LBFGS 微调 → 根据验证集选择最终模型
```

要回答的核心问题是：**这个两阶段策略是否比单独 Adam 更有效**，以及
**LBFGS 的收益到底来自优化器切换，还是只是“多训练了一会儿”**。

为此设置四组实验（命名见下）：

| 方法 | 流程 | 回答的问题 |
|------|------|-----------|
| `Adam` | 随机初始化 → Adam → 测试 | 基线 |
| `LBFGS` | 相同初始化 → LBFGS → 测试 | LBFGS 单独训练 MLP-7 的能力 |
| `Adam_then_Adam` | 相同初始化 → Adam → **额外 Adam** → 测试 | “额外训练机会”控制组 |
| `Adam_then_LBFGS` | 相同初始化 → Adam → LBFGS → 测试 | 两阶段策略是否优于 Adam |

> 其中 `Adam_then_Adam` 是“额外训练机会”控制组：它给模型与 LBFGS 类似的
> “继续训练”机会，从而判断 LBFGS 的收益是否主要来自优化器切换。

---

## Controlled Variables

四组实验共享**完全相同**的：

- 数据集；
- train / validation / test 划分（**固定读取 `results/split_indices.npz`，绝不重新划分**）；
- scaler（**只在固定训练集上拟合一次**）；
- 网络结构（`MLP7`）；
- **每个 seed 内的初始权重 W0**（`copy.deepcopy` 后 `load_state_dict` 到四组）；
- 输入/输出特征顺序；
- 数据类型（`float64`）；
- 测试集。

---

## Commands

单 seed（第一轮调试 / 可复现性检查）：

```bash
python ablation/run_ablation.py \
    --data data/synthetic_group_a.csv \
    --device auto \
    --seeds 42
```

多 seed（正式实验，10 个随机种子）：

```bash
python ablation/run_ablation.py \
    --data data/synthetic_group_a.csv \
    --device auto \
    --seeds 42 43 44 45 46 47 48 49 50 51
```

### 参数说明

| 参数 | 说明 | 默认 |
|------|------|------|
| `--data` | 输入数据文件（CSV / XLSX） | 必需 |
| `--device` | 计算设备 `auto`/`cpu`/`cuda` | `auto` |
| `--seeds` | 一个或多个随机种子 | 必需 |
| `--split-indices` | 固定划分索引文件路径 | `results/split_indices.npz` |
| `--adam-continue-epochs` | Experiment C 第二阶段 Adam 的最大轮数 | `500` |
| `--results-dir` | 结果输出目录 | `ablation/results` |
| `--skip-checkpoints` | 不保存模型 checkpoint | 关 |
| `--skip-plots` | 不生成图表 | 关 |

---

## Interpretation

令 `ΔRMSE = Adam 的 RMSE − 目标方法的 RMSE`（针对 `Tpo` 与 `omega_po` 分别计算）：

| ΔRMSE | 含义 |
|-------|------|
| `ΔRMSE > 0` | 目标方法优于 Adam-only |
| `ΔRMSE ≈ 0` | 目标方法几乎没有作用 |
| `ΔRMSE < 0` | 目标方法更差（性能下降） |

- `Adam → LBFGS` 相对 `Adam` 的 ΔRMSE：判断 **LBFGS 第二阶段是否带来提升**。
- `Adam → Adam` 相对 `Adam` 的 ΔRMSE：判断 **额外训练机会本身能带来多少提升**。
- 两者对比：判断 **LBFGS 的收益是否主要来自优化器切换，而非额外训练**。

### 关于“额外训练机会”的公平性

`Adam → Adam` 是“额外训练机会”控制组，**并不保证与 LBFGS 严格计算量匹配**：

- LBFGS 第二阶段是全批量拟牛顿优化（最多 `max_iter` 步，由梯度/目标变化容差早停）；
- Adam continuation 是小批量一阶优化（最多 `--adam-continue-epochs` 轮，由早停提前停止）。

因此二者计算量不可直接等同。为诚实起见，程序同时记录 **wall-clock training time**
（`stage1_time_seconds` / `stage2_time_seconds` / `total_time_seconds`），供“精度提升 vs
计算成本”联合分析。

### Adam continuation 的已知简化

Experiment C 的第二阶段 `Adam continuation`：

- 使用**全新的** Adam 优化器与 `ReduceLROnPlateau`，从标准 `ADAM_LEARNING_RATE` 开始，
  **不恢复**第一阶段结束时的学习率；
- `--adam-continue-epochs` 是最大轮数，早停（`EARLY_STOPPING_PATIENCE`）仍会生效。

这些是文档化的简化，不视为“完全公平的计算预算”。

---

## Reproducibility guarantees

- **fixed_split**：四组实验都从 `results/split_indices.npz` 读取完全相同的
  `idx_train / idx_val / idx_test`，程序不会（也不允许）重新划分数据。
- **shared_scaler**：`fit_scalers` 只在固定 `idx_train` 上执行一次，四组共用。
- **shared_initialization_within_seed**：每个 seed 先 `set_seed(seed)` 构造 `W0` 并
  `deepcopy` 其 `state_dict`；每个方法开始前都重新 `set_seed(seed)` 后
  `load_state_dict(W0)`。因此 `Adam-only` 与 `Adam→LBFGS` 的第一阶段 Adam 理论上完全一致。
- **test 不参与训练/选择**：所有方法的 checkpoint 都由 **validation loss** 选择，测试集
  只在最终评估阶段使用一次；test 不参与 early stopping、lr scheduling、checkpoint 选择
  或方法间模型选择。
- 程序会**自动检查** `Adam-only` 与 `Adam→LBFGS`（以及 `Adam→Adam`）第一阶段的 Adam
  best validation loss 是否一致（`np.isclose(..., rtol=1e-10, atol=1e-12)`），不一致时
  输出 warning 并在 `raw_results.csv` 中记录 `adam_stage_consistent = False`。

---

## Output files（`ablation/results/`）

| 文件 | 说明 |
|------|------|
| `raw_results.csv` | 每个 `seed × method × target` 一行，含全部指标、时间、`adam_val_loss`、`lbfgs_val_loss`、`lbfgs_improved`、`adam_stage_consistent` 等 |
| `summary.csv` | 按 `method × target` 聚合的 `mean ± std`（RMSE / R² / MAE / 时间等） |
| `seed_summary.csv` | 每个 `seed × method` 一行的紧凑汇总（Tpo / omega_po 的 RMSE 与 R²、时间、`lbfgs_improved`） |
| `delta_rmse.csv` | 每个 `seed × target` 的 `adam_rmse`、`adam_then_lbfgs_rmse`、`delta_rmse_lbfgs`、`adam_then_adam_rmse`、`delta_rmse_extra_adam` 及布尔比较字段 |
| `delta_rmse_summary.csv` | ΔRMSE 的聚合统计（改善 seed 数 / 未改善 seed 数 / 均值 / 标准差） |
| `run_manifest.json` | 完整实验环境与配置（数据、划分、seed、网络、优化器参数、设备、时间戳、安全标志等） |
| `histories/` | 每个 `seed × method` 的训练历史 CSV |
| `checkpoints/` | 每个 `seed × method` 的模型权重 `.pt`，以及 `seed_*_initial_state.pt`（共享 W0） |
| `figures/` | `rmse_comparison.png`（mean ± std RMSE）、`delta_rmse_across_seeds.png`（每 seed 的 ΔRMSE） |

所有结果只写入 `ablation/results/`，不覆盖原始 `results/`、`models/`、`figures/`。

---

## 统计注意事项

- 正式报告使用 **`mean ± standard deviation`**（每个 seed 都保留在 `raw_results.csv`），
  **不从 10 个 seed 中挑选 test RMSE 最好的那一个**。
- 代码不预设 `Adam + LBFGS` 一定最好；最优方法由实际结果决定。若结果显示 `Adam` 更好，
  就如实输出 `Adam` 更好；若 LBFGS 没改善，就输出没改善。