# Group A MLP-7 复现代码手册

> 适用目录：`mlp7_group_a/`  
> 手册依据：当前仓库源码、配置文件和已生成的运行产物  
> 最后核对：2026-08-20

## 1. 项目概述

本项目复现论文 *Predicting process and regeneration air conditions in LT3 molecular sieve desiccant wheels using machine learning and regression methods* 中 Group A 的 MLP-7 网络结构，用 7 个运行参数预测处理空气出口温度 `Tpo` 和出口含湿量 `omega_po`。

项目覆盖数据检查、数据划分、归一化、两阶段训练、模型选择、测试评估、结果落盘、绘图和批量推理。网络结构与论文对齐，但部分未公开细节采用了工程假设，因此本项目属于“网络结构与训练管线复现”，不是原 MATLAB `trainlm` 算法的逐项等价复现。

当前仓库还包含一份物理关系启发的合成数据。它只适合验证代码管线，不能代替论文原始 Novelaire 数据，也不能据此宣称复现了论文实验结论。

## 2. 关键边界与复现假设

| 项目 | 当前实现 | 性质 |
|---|---|---|
| 网络结构 | 7-30-30-2，全连接 | 论文 Group A MLP-7 结构 |
| 隐藏层激活 | Tanh | 对应 MATLAB `tansig` |
| 输出层 | 线性层，无激活 | 网络实现 |
| 权重初始化 | Xavier Uniform | 论文未公开，复现假设 |
| 偏置初始化 | 0 | 论文未公开，复现假设 |
| 数据划分 | 70% / 15% / 15% | 论文未公开，复现假设 |
| 归一化 | MinMaxScaler，范围 `[-1, 1]` | 论文未公开，复现假设 |
| 训练算法 | Adam 预训练 + PyTorch LBFGS 微调 | 工程替代方案 |
| 原论文算法 | MATLAB `trainlm` | Levenberg-Marquardt |
| 默认随机种子 | 42 | 复现假设 |
| 默认数值精度 | float64 | 为 LBFGS 数值稳定性设置 |

注意：PyTorch LBFGS 是有限内存拟牛顿法，`trainlm` 是 Levenberg-Marquardt 算法，两者不等价。

## 3. 目录与职责

```text
mlp7_group_a/
├─ config.py                    # 路径、数据、网络、训练和绘图配置
├─ train.py                     # 完整训练与评估入口
├─ predict.py                   # 已训练模型的批量推理入口
├─ generate_synthetic_data.py   # 合成数据生成器，仅用于管线验证
├─ requirements.txt             # Python 依赖约束
├─ src/
│  ├─ model.py                  # MLP7 网络定义与参数初始化
│  ├─ data_loader.py            # CSV/XLSX 读取与数据质量检查
│  ├─ preprocessing.py          # 划分、缩放器拟合/转换/持久化
│  ├─ trainer.py                # Adam、LBFGS 和最终模型选择
│  ├─ metrics.py                # 指标、相对误差和逐样本预测表
│  ├─ visualization.py          # 散点图、误差图和损失曲线
│  ├─ reproducibility.py        # Python/NumPy/PyTorch 随机性控制
│  └─ utils.py                  # 设备选择、环境信息和 JSON 工具
├─ ablation/                    # 训练策略消融实验（只新增文件，不修改现有文件）
│  ├─ run_ablation.py           # 消融实验入口，四组训练策略对比
│  ├─ utils.py                  # 消融辅助函数（Adam 续训、验证 MSE、测试评估）
│  ├─ plots.py                  # 消融对比图（RMSE 与 ΔRMSE）
│  ├─ README.md                 # 消融实验说明
│  └─ results/                  # 消融产物（指标、历史、权重、图、manifest）
├─ data/                        # 数据与输入模板
├─ models/                      # 权重、缩放器、模型配置和字段顺序
├─ results/                     # 指标、预测、索引、环境和摘要
└─ figures/                     # 训练和评估图表
```

## 4. 输入与输出定义

### 4.1 输入特征

训练和推理都严格使用下列顺序。推理文件可以包含额外列，但程序只保留这 7 列并按保存的 `feature_names.json` 重排。

| 顺序 | 字段 | 含义 | 单位 | 论文范围 |
|---:|---|---|---|---|
| 1 | `Tpi` | 处理空气入口温度 | °C | 24–40 |
| 2 | `omega_pi` | 处理空气入口含湿量 | g/kg | 6–18 |
| 3 | `Tri` | 再生空气入口温度 | °C | 66–90 |
| 4 | `omega_ri` | 再生空气入口含湿量 | g/kg | 6–18 |
| 5 | `NDW` | 转轮转速 | rph | 6–42 |
| 6 | `vpi` | 处理空气迎面风速 | m/s | 1.57–3.88 |
| 7 | `vri` | 再生空气迎面风速 | m/s | 0.39–5.88 |

### 4.2 训练目标

| 顺序 | 字段 | 含义 | 单位 |
|---:|---|---|---|
| 1 | `Tpo` | 处理空气出口温度 | °C |
| 2 | `omega_po` | 处理空气出口含湿量 | g/kg |

训练文件必须同时包含上述 9 列，支持 `.csv`、`.xlsx` 和 `.xls`。训练读取后会丢弃其他列。

推理文件只需包含 7 个输入字段。输出会保留这些输入，并新增 `Tpo_pred` 和 `omega_po_pred`。

## 5. 环境安装

建议在项目目录创建独立环境：

```powershell
cd mlp7_group_a
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

依赖包括 PyTorch、NumPy、Pandas、scikit-learn、SciPy、Matplotlib、Joblib 和 OpenPyXL。

仓库保存的最近一次成功运行环境为 Python 3.8.20、PyTorch 1.10.1+cpu、NumPy 1.24.3、Pandas 2.0.3、scikit-learn 1.3.0、Windows CPU。该历史环境与当前 `requirements.txt` 中 `torch>=2.0.0` 的约束不一致；重新部署时应以依赖文件为准，并重新训练或至少执行推理兼容性测试。

快速检查：

```powershell
python -c "import torch, numpy, pandas, sklearn; print(torch.__version__)"
python -m compileall -q .
```

## 6. 快速使用

### 6.1 使用真实数据训练

```powershell
python train.py --data data\group_a_data.csv --device auto --seed 42
```

参数说明：

| 参数 | 必需 | 默认值 | 说明 |
|---|---|---|---|
| `--data` | 是 | 无 | 训练数据路径 |
| `--device` | 否 | `auto` | `auto`、`cpu` 或 `cuda` |
| `--seed` | 否 | 42 | 数据划分和训练随机种子 |
| `--config` | 否 | `config.py` | 当前版本仅解析该参数，并不会动态加载指定文件；见第 15 节 |

`auto` 会在 CUDA 可用时选择 GPU，否则使用 CPU。显式指定 `cuda` 而 CUDA 不可用时会抛出错误。

### 6.2 生成管线测试数据

```powershell
python generate_synthetic_data.py `
  --n-samples 32975 `
  --output data\synthetic_group_a.csv `
  --seed 42
```

再执行：

```powershell
python train.py --data data\synthetic_group_a.csv --device cpu --seed 42
```

合成器在论文变量范围内均匀采样输入，用人工构造的物理关系代理函数计算输出，并加入异方差噪声。它不是论文响应面模型，也不使用论文原始数据。

### 6.3 批量推理

先复制 `data/new_samples_template.csv` 并填入样本，然后运行：

```powershell
python predict.py `
  --model-dir models `
  --input data\new_samples.csv `
  --output results\new_predictions.csv `
  --device auto
```

推理依赖以下文件共同存在：

```text
models/final_model.pt
models/model_config.json
models/input_scaler.joblib
models/output_scaler.joblib
models/feature_names.json
models/target_names.json
```

不要只复制 `.pt` 权重文件；缺少缩放器或字段顺序文件时无法得到正确的物理量预测。

## 7. 完整训练流程

```text
训练数据
  → 必需列/数值/NaN/Inf/重复/范围检查
  → 70%训练 + 15%验证 + 15%测试
  → 仅在训练集上拟合 X/Y MinMaxScaler
  → 构建 7-30-30-2 MLP
  → Adam 小批量预训练
  → 从 Adam 最佳权重开始 LBFGS 全批量微调
  → 比较两阶段最佳验证 MSE
  → 固定最终模型
  → 训练/验证/测试集反归一化评估
  → 保存模型、指标、逐样本结果和图表
```

### 7.1 数据检查

`load_data()` 根据扩展名读取 CSV 或 Excel。`check_data_quality()` 执行以下操作：

- 验证 9 个必需字段；
- 尝试把对象列转换为数值；
- 统计 NaN、正负无穷、重复行和范围越界；
- 按配置决定是否删除缺失、重复或越界行；
- 始终把 `±Inf` 转为 NaN 后删除所在行；
- 保存 `results/data_quality_report.json`。

默认 `DROP_MISSING=False`。这意味着普通 NaN 只报告、不删除，后续缩放或训练可能失败；正式训练前应先清洗数据，或将该开关改为 `True`。

### 7.2 数据划分

`split_data()` 先抽取 70% 训练集，再把剩余 30% 等分为验证集与测试集。两次 `train_test_split` 都使用同一个随机种子并启用打乱。原始行索引保存到 `results/split_indices.npz`，可用于追溯测试样本。

### 7.3 归一化

输入和输出分别使用一个 `MinMaxScaler`，都只在训练集上拟合，再用于训练、验证和测试集，避免验证/测试数据泄漏。缩放器持久化到 `models/`，推理阶段复用同一对象。

### 7.4 网络结构与参数量

```text
Linear(7, 30) → Tanh → Linear(30, 30) → Tanh → Linear(30, 2)
```

参数量计算：

- 第一层：`7×30 + 30 = 240`
- 第二层：`30×30 + 30 = 930`
- 输出层：`30×2 + 2 = 62`
- 合计：`240 + 930 + 62 = 1,232`

`MLP7` 还支持 ReLU、Sigmoid 以及其他 Xavier/Kaiming 初始化方式，但默认配置使用 Tanh 和 Xavier Uniform。

### 7.5 Adam 阶段

默认配置：学习率 `1e-3`、最多 2,000 epochs、批量大小 256、权重衰减 0。损失函数为归一化输出空间中的 MSE。

每个 epoch 完成后计算完整验证集 MSE。`ReduceLROnPlateau` 在验证损失停滞时把学习率乘以 0.5，最低降到 `1e-7`；早停耐心值为 150，改善阈值为 `1e-8`。阶段结束后恢复验证损失最低时的模型权重。

### 7.6 LBFGS 阶段

LBFGS 从 Adam 最佳权重继续训练，使用完整训练集进行全批量优化。默认学习率 0.5、最大迭代 500、历史大小 100，线搜索为 `strong_wolfe`。closure 每次执行时记录训练 MSE 和验证 MSE，并保存该阶段验证损失最低的权重。

### 7.7 最终模型选择

程序比较 Adam 和 LBFGS 的最佳验证 MSE：

- LBFGS 更低：最终阶段记为 `adam+lbfgs`；
- 否则：恢复 Adam 最佳权重，最终阶段记为 `adam`。

模型选定前不使用测试集；测试集只在最终评估阶段使用一次。

## 8. 评价指标

所有指标均在输出反归一化后、按真实物理单位计算。

| 指标 | 含义 |
|---|---|
| MSE | 均方误差 |
| RMSE | 均方根误差 |
| R² | 决定系数 |
| MAE | 平均绝对误差 |
| MaxAE | 最大绝对误差 |
| MBE | 平均偏差，定义为 `mean(y_true - y_pred)` |
| RE_mean | 相对误差均值 |
| RE_std | 相对误差标准差 |

残差定义为 `y_true - y_pred`，相对误差定义为 `(y_true - y_pred) / max(abs(y_true), 1e-12)`。`relative_error_ranges.csv` 统计绝对相对误差处于 1%、3%、5%、10% 和 15% 以内的样本比例。

## 9. 模块 API

### `src/model.py`

- `MLP7(...)`：创建网络、初始化线性层并切换 float32/float64。
- `forward(x)`：执行前向传播。
- `dtype_str`：返回模型精度字符串。

### `src/data_loader.py`

- `load_data(filepath)`：读取 CSV/XLS/XLSX。
- `check_data_quality(df, ...)`：校验、可选清洗并返回 `(df, report)`。
- `save_data_quality_report(report, filepath)`：保存 JSON 报告。

### `src/preprocessing.py`

- `split_data(...)`：随机划分并保留原始索引。
- `fit_scalers(X_train, y_train, feature_range)`：拟合输入/输出缩放器。
- `transform_data(...)`：转换输入或目标。
- `save_scalers()` / `load_scalers()`：持久化缩放器。
- `save_feature_names()` / `load_feature_names()`：持久化字段顺序。
- `save_split_indices()`：保存数据集划分索引。

### `src/trainer.py`

- `train_adam(...)`：Adam 预训练、调度、早停与最佳权重恢复。
- `train_lbfgs(...)`：全批量 LBFGS 微调。
- `train_full_pipeline(...)`：串联两阶段并按验证损失选模型。
- `TrainingHistory`：保存阶段、epoch/迭代、训练损失、验证损失和学习率。

### `src/metrics.py`

- `compute_metrics()`：计算单输出指标。
- `compute_metrics_dataframe()`：计算多输出指标表。
- `compute_relative_error_ranges()`：统计相对误差阈值覆盖率。
- `compute_test_predictions_df()`：生成逐样本真实值、预测值、残差和相对误差。

### `src/visualization.py`

- `generate_all_figures()`：为训练、验证、测试集的两个输出生成散点图、相对误差直方图、绝对残差直方图和残差关系图，并生成 Adam、LBFGS 及联合损失曲线。
- 使用 Matplotlib `Agg` 后端，可在无图形界面的服务器运行。

### `predict.py`

- `check_input_columns()`：验证字段并按训练顺序重排。
- `check_input_ranges()`：越界时警告，但不会拒绝外推。
- `load_model()`：读取配置和最终权重并重建模型。
- `predict()`：缩放输入、执行前向传播、反缩放输出。

## 10. 配置修改指南

通常只需编辑 `config.py`：

| 配置区域 | 关键变量 |
|---|---|
| 路径 | `DATA_DIR`、`MODELS_DIR`、`RESULTS_DIR`、`FIGURES_DIR` |
| 清洗 | `DROP_MISSING`、`DROP_DUPLICATES`、`DROP_OUT_OF_RANGE` |
| 划分 | `TRAIN_RATIO`、`VALIDATION_RATIO`、`TEST_RATIO` |
| 精度/设备 | `DTYPE`、`DEVICE` |
| 网络 | `HIDDEN_LAYERS`、`HIDDEN_ACTIVATION`、`WEIGHT_INIT` |
| Adam | `ADAM_LEARNING_RATE`、`ADAM_EPOCHS`、`BATCH_SIZE` |
| 早停/调度 | `EARLY_STOPPING_PATIENCE`、`LR_SCHEDULER_*` |
| LBFGS | `LBFGS_LEARNING_RATE`、`LBFGS_MAX_ITER`、容差和线搜索 |

若更改输入/输出字段，应同步修改 `INPUT_FEATURES`、`TARGET_FEATURES`、维度和范围定义，并重新训练。不要拿旧缩放器或旧权重与新字段定义混用。

## 11. 消融实验

`ablation/` 是一个**只新增文件**的独立实验模块，用于回答两个问题：

1. Adam 预训练 + LBFGS 微调的两阶段策略是否真的比单独 Adam 更有效？
2. LBFGS 的贡献来自优化器切换，还是仅仅来自额外的训练机会？

该模块不修改、删除或重命名任何现有项目文件，也不覆盖 `results/`、`models/`、`figures/` 中的已有产物。

### 11.1 范围与注意事项

- **PyTorch LBFGS ≠ MATLAB `trainlm`。** 本实验验证的是**当前 PyTorch 复现框架中 Adam + LBFGS 两阶段优化策略**的作用，不是论文 MATLAB `trainlm` 的两阶段训练——原论文并不存在 Adam + LBFGS 两阶段训练。
- **数据说明。** 默认输入 `data/synthetic_group_a.csv` 是本项目基于论文 Table 2 Response Surface（RS）模型生成的合成数据，不是论文原始 NovelAire 32,975 条数据。

### 11.2 实验设计

四组实验共享完全相同的初始化与数据，仅训练策略不同：

| 方法 | 流程 | 回答的问题 |
|------|------|-----------|
| `Adam` | 随机初始化 → Adam → 测试 | 基线 |
| `LBFGS` | 相同初始化 → LBFGS → 测试 | LBFGS 单独训练 MLP-7 的能力 |
| `Adam_then_Adam` | 相同初始化 → Adam → 额外 Adam → 测试 | “额外训练机会”控制组 |
| `Adam_then_LBFGS` | 相同初始化 → Adam → LBFGS → 测试 | 两阶段策略是否优于 Adam |

`Adam_then_Adam` 是控制组：它给模型与 LBFGS 类似的“继续训练”机会，从而判断 LBFGS 的收益是否主要来自优化器切换而非额外训练。

注意：Experiment D（`Adam_then_LBFGS`）**不调用** `train_full_pipeline()`，因为该函数会根据验证损失自动退回 Adam，无法判断第二阶段是否真正产生贡献。这里分别保留 Adam 与 LBFGS 阶段结果，并记录 `adam_best_val_loss` / `lbfgs_initial_val_loss` / `lbfgs_best_val_loss`。

### 11.3 受控变量

四组实验共享完全相同的：数据集；train/val/test 划分（固定读取 `results/split_indices.npz`，绝不重新划分）；scaler（只在固定训练集上拟合一次）；网络结构（`MLP7`）；每个 seed 内的初始权重 W0；输入/输出特征顺序；数据类型（`float64`）；测试集。

### 11.4 命令与参数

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

脚本要求 `results/split_indices.npz` 已存在，且与当前清洗后的 DataFrame 完全一致（索引有效、无重叠、恰好覆盖全部样本），否则报错退出。请先运行 `train.py` 生成该文件。

### 11.5 结果解读

令 `ΔRMSE = Adam 的 RMSE − 目标方法的 RMSE`（针对 `Tpo` 与 `omega_po` 分别计算）：

| ΔRMSE | 含义 |
|-------|------|
| `> 0` | 目标方法优于 Adam-only |
| `≈ 0` | 目标方法几乎没有作用 |
| `< 0` | 目标方法更差（性能下降） |

- `Adam → LBFGS` 相对 `Adam` 的 ΔRMSE：判断 LBFGS 第二阶段是否带来提升。
- `Adam → Adam` 相对 `Adam` 的 ΔRMSE：判断额外训练机会本身能带来多少提升。
- 两者对比：判断 LBFGS 的收益是否主要来自优化器切换，而非额外训练。

关于“额外训练机会”的公平性：`Adam → Adam` 并不保证与 LBFGS 严格计算量匹配（LBFGS 是全批量拟牛顿，Adam continuation 是小批量一阶），因此程序同时记录 wall-clock 时间（`stage1_time_seconds` / `stage2_time_seconds` / `total_time_seconds`）供联合分析。Experiment C 的 Adam continuation 使用全新的 Adam 优化器与调度器、不恢复第一阶段学习率，`--adam-continue-epochs` 是最大轮数，早停仍生效——这些是文档化的简化，不视为“完全公平的计算预算”。

### 11.6 可复现性保证

- `fixed_split`：四组从 `results/split_indices.npz` 读取完全相同的 `idx_train / idx_val / idx_test`，程序不会（也不允许）重新划分数据。
- `shared_scaler`：`fit_scalers` 只在固定 `idx_train` 上执行一次，四组共用。
- `shared_initialization_within_seed`：每个 seed 先 `set_seed(seed)` 构造 W0 并 `deepcopy` 其 `state_dict`；每个方法开始前重新 `set_seed(seed)` 后 `load_state_dict(W0)`，因此 `Adam-only` 与 `Adam→LBFGS` 的第一阶段 Adam 理论上完全一致。
- 测试集不参与训练/选择：所有方法的 checkpoint 均由 validation loss 选择，test 只在最终评估使用一次；test 不参与 early stopping、lr scheduling、checkpoint 选择或方法间模型选择。
- 程序自动检查 `Adam-only` 与 `Adam→LBFGS`（以及 `Adam→Adam`）第一阶段的 Adam best validation loss 是否一致（`np.isclose(..., rtol=1e-10, atol=1e-12)`），不一致时输出 warning 并在 `raw_results.csv` 记录 `adam_stage_consistent = False`。

### 11.7 输出产物（`ablation/results/`）

| 文件 | 说明 |
|------|------|
| `raw_results.csv` | 每个 `seed × method × target` 一行，含全部指标、时间、`adam_val_loss`、`lbfgs_val_loss`、`lbfgs_improved`、`adam_stage_consistent` 等 |
| `summary.csv` | 按 `method × target` 聚合的 `mean ± std` |
| `seed_summary.csv` | 每个 `seed × method` 一行的紧凑汇总（Tpo / omega_po 的 RMSE 与 R²、时间、`lbfgs_improved`） |
| `delta_rmse.csv` | 每个 `seed × target` 的 `delta_rmse_lbfgs`、`delta_rmse_extra_adam` 及布尔比较字段 |
| `delta_rmse_summary.csv` | ΔRMSE 聚合统计（改善/未改善 seed 数、均值、标准差） |
| `run_manifest.json` | 完整实验环境与配置（数据、划分、seed、网络、优化器参数、设备、时间戳等） |
| `histories/` | 每个 `seed × method` 的训练历史 CSV |
| `checkpoints/` | 每个 `seed × method` 的模型权重 `.pt`，以及 `seed_*_initial_state.pt`（共享 W0） |
| `figures/` | `rmse_comparison.png`（mean ± std RMSE）、`delta_rmse_across_seeds.png`（每 seed 的 ΔRMSE） |

所有结果只写入 `ablation/results/`，不覆盖原始 `results/`、`models/`、`figures/`。

### 11.8 统计注意事项

正式报告使用 `mean ± std`（每个 seed 都保留在 `raw_results.csv`），不从多个 seed 中挑选 test RMSE 最好的那一个。代码不预设 `Adam + LBFGS` 一定最好；最优方法由实际结果决定，若 LBFGS 没改善就如实输出。

### 11.9 当前仓库的消融结果（seed 42）

单 seed 实测（CPU，float64，总耗时约 38.4 分钟）：

| 方法 | Tpo RMSE | omega_po RMSE |
|------|----------|---------------|
| 仅 Adam | 0.022524 | 0.006591 |
| 仅 LBFGS | 0.046936 | 0.014632 |
| Adam → Adam | 0.023109 | 0.006817 |
| Adam → LBFGS | 0.022242 | 0.006515 |

- 两阶段策略优于单独 Adam：`ΔRMSE = Adam − Adam→LBFGS` 为 +0.000283（Tpo）、+0.000076（omega_po），均为正。
- 仅 LBFGS（从 W0 直接训练）明显更差，说明 LBFGS 依赖 Adam 预训练，不能单独使用。
- 控制组 `Adam → Adam` 反而变差（ΔRMSE 为 −0.000585 / −0.000226），说明提升来自优化器切换而非额外训练机会。

所有可复现性检查（固定划分、共享 scaler、共享初始化、Adam 阶段一致性、测试集索引一致）均 PASS。

由于只有 1 个 seed，ΔRMSE 量级仅 ~1e-4，尚不足以判断统计稳健性；建议按上文多 seed 命令补跑 10 个种子。

## 12. 产物说明

### `models/`

| 文件 | 用途 |
|---|---|
| `adam_best_model.pt` | Adam 阶段最佳权重 |
| `lbfgs_best_model.pt` | 名称表示 LBFGS 权重，但当前保存逻辑写入的是最终选定模型；见第 15 节 |
| `final_model.pt` | 推理使用的最终权重 |
| `input_scaler.joblib` | 输入缩放器 |
| `output_scaler.joblib` | 输出缩放器 |
| `model_config.json` | 网络、精度、最终阶段、损失和划分信息 |
| `feature_names.json` | 输入字段顺序 |
| `target_names.json` | 输出字段顺序 |

### `results/`

| 文件 | 用途 |
|---|---|
| `data_quality_report.json` | 数据检查和清洗统计 |
| `split_indices.npz` | 训练/验证/测试原始行索引 |
| `training_history.csv` | 两阶段损失与学习率 |
| `metrics_*.csv` | 各数据集评价指标 |
| `test_predictions.csv` | 测试集逐样本结果 |
| `relative_error_ranges.csv` | 相对误差覆盖率 |
| `paper_comparison.csv` | 当前测试结果与论文指标的数值对照 |
| `run_summary.json` | 一次运行的关键摘要 |
| `environment.txt` | 软件、硬件、种子和耗时 |

`paper_comparison.csv` 只是数值并列。原始数据、划分和优化算法并不相同，不能把差异解读为严格同条件优劣比较。

## 13. 仓库现有运行结果

现有产物来自 `data/synthetic_group_a.csv`，共 32,975 行；划分为训练 23,082、验证 4,946、测试 4,947。运行设备为 CPU，总耗时约 811.38 秒。最终选择 Adam，因为：

```text
Adam 最佳验证 MSE  = 0.00011847257307780105
LBFGS 最佳验证 MSE = 0.00011847355778348309
```

现有测试集结果：

| 目标 | RMSE | R² | MAE | MaxAE |
|---|---:|---:|---:|---:|
| `Tpo` | 0.163364 °C | 0.998698 | 0.130283 | 0.611935 |
| `omega_po` | 0.055304 g/kg | 0.999635 | 0.043863 | 0.243115 |

这些指标反映模型拟合当前合成代理函数的能力，不是对真实转轮数据的独立验证。

## 14. 二次开发建议

### 替换真实数据

将数据整理为 9 个必需字段，先核对单位，再运行训练。单位错误通常不会触发类型异常，却会让范围检查报警并造成无意义预测。

### 改网络结构

优先改 `config.py` 的 `HIDDEN_LAYERS`。`MLP7` 会按列表自动构建任意数量的隐藏层；修改后必须重新训练，并保留新生成的 `model_config.json`。

### 在 Python 中集成推理

可复用 `predict.py` 中的 `load_model()` 和 `predict()`：

```python
from pathlib import Path
import pandas as pd
from predict import check_input_columns, load_model, predict
from src.utils import select_device

model_dir = Path("models")
device = select_device("cpu")
raw = pd.read_csv("data/new_samples.csv")
inputs = check_input_columns(raw, model_dir)
model, _ = load_model(model_dir, device)
result = predict(model, inputs, model_dir, device)
```

调用方仍应自行完成数值类型、NaN 和范围检查，或直接复用命令行入口中的同类逻辑。

## 15. 已知问题与注意事项

1. `train.py --config` 当前没有动态加载功能。脚本始终导入项目根目录的 `config.py`，传入其他路径不会改变训练配置。
2. `lbfgs_best_model.pt` 的保存对象是 `final_model`。当最终选择 Adam 时，该文件实际上与最终 Adam 模型相同，不能据此恢复未被选中的 LBFGS 最佳权重。
3. 普通 NaN 在 `DROP_MISSING=False` 时只被报告，不会自动终止或清除；建议训练前主动清洗。
4. 推理对范围外输入只告警并继续预测。神经网络外推风险较高，生产系统应把告警升级为业务校验或人工复核。
5. `config.py` 的 `DEVICE` 变量未直接控制命令行入口；实际设备由 `--device` 决定。
6. 已保存运行环境使用 PyTorch 1.10.1，但当前依赖文件要求 PyTorch 2.x。迁移环境后需要做权重加载和推理测试。
7. 固定随机种子可以提高可重复性，但不同 PyTorch、CUDA、操作系统和硬件仍可能产生轻微数值差异。
8. 合成数据中的高指标不能用于证明论文结果被严格复现。

## 16. 常见故障排查

### `ModuleNotFoundError: No module named 'torch'`

当前 Python 环境没有安装项目依赖，或虚拟环境未激活。执行：

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 缺少必需列

严格核对大小写和下划线。`omega_pi`、`omega_ri`、`omega_po` 不能写成空格分隔名称。

### 输入包含 NaN 或文本

推理入口会拒绝 NaN 和不可转换文本。先用 Pandas/Excel 清洗，并确保小数点、单位和编码一致。

### 指定 CUDA 但不可用

改用 `--device cpu`，或安装与显卡驱动匹配的 PyTorch CUDA 版本。

### 结果明显异常

依次检查：字段顺序、物理单位、范围越界、是否使用训练时缩放器、权重与 `model_config.json` 是否来自同一次训练。

### 中文日志乱码

PowerShell 可先执行：

```powershell
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
```

## 17. 复现检查清单

- [ ] 已记录数据来源，且明确区分真实数据与合成数据
- [ ] 训练文件包含全部 9 个字段，单位正确
- [ ] 数据质量报告中无未处理的 NaN/Inf/异常范围
- [ ] 已记录随机种子、Python/PyTorch 版本和计算设备
- [ ] 归一化器只在训练集上拟合
- [ ] 模型选择只使用验证集，不使用测试集调参
- [ ] 已保留 `models/` 全套文件和 `split_indices.npz`
- [ ] 报告结果注明训练数据类型、划分方式和算法差异
- [ ] 在目标部署环境完成至少一次推理冒烟测试

