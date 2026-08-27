# 工业送风温湿度双 MLP 回归项目

本项目使用两个相互独立的多层感知机（MLP）回归模型，分别预测空调机组的送风温度与送风湿度：

- 温度模型：`6 → 30 → 30 → 1`
- 湿度模型：`8 → 30 → 30 → 1`
- 隐藏层激活函数：`Tanh`
- 输出层：线性输出
- 训练流程：Adam 预训练 + PyTorch LBFGS 微调

两个模型拥有独立的输入特征、网络实例、归一化器、权重文件、训练历史和评估结果。它们只共享一次生成的训练集/测试集行索引。

> 当前代码已经由原来的论文 Group A `7-30-30-2` 双输出模型改造成工业数据上的双独立模型。仓库中的论文、旧合成数据和旧模型文件仅作为历史资料，不能视为当前模型的输入规范或论文指标复现结果。

## 1. 核心设计

| 项目 | 当前实现 |
|---|---|
| 模型数量 | 2 个独立 MLP |
| 温度网络 | `Linear(6,30) → Tanh → Linear(30,30) → Tanh → Linear(30,1)` |
| 湿度网络 | `Linear(8,30) → Tanh → Linear(30,30) → Tanh → Linear(30,1)` |
| 数据划分 | 约 80% 训练 / 20% 最终测试 |
| 内部验证集 | 不使用 |
| 归一化 | 每个模型独立的 `MinMaxScaler((-1, 1))` |
| 权重初始化 | Xavier Uniform，偏置初始化为 0 |
| 默认数值类型 | `float64` |
| 默认随机种子 | 42 |
| 评价指标 | MAE、RMSE、R² 等 |

网络由通用的 `src.model.MLPRegressor` 按参数构造，输入维度没有写死在模型类内部。

## 2. 输入特征与预测目标

原始工业数据使用完整设备前缀：

```text
SDHU阴极搅拌L1-01-
```

完整列名在 `config.py` 中集中配置。下面表格为去掉公共前缀后的可读名称，实际 CSV/XLSX 文件仍须包含完整列名。

### 2.1 送风温度模型

预测目标：`SDHU阴极搅拌L1-01-送风温度`

| 顺序 | 输入特征 |
|---:|---|
| 1 | 二次回风阀开度 |
| 2 | 三级后水阀开度 |
| 3 | 一次回风阀开度 |
| 4 | 热水再热开度 |
| 5 | 初效压差值 |
| 6 | 中效压差值 |

### 2.2 送风湿度模型

预测目标：`SDHU阴极搅拌L1-01-送风湿度`

| 顺序 | 输入特征 |
|---:|---|
| 1 | 再生排风温度 |
| 2 | 再生热水开度 |
| 3 | 再生蒸汽开度 |
| 4 | 再生风温度 |
| 5 | 中效压差值 |
| 6 | 新风阀开度 |
| 7 | 新风温度 |
| 8 | 热水再热开度 |

使用 `predict.py --model both` 时，输入文件需要包含两套模型所需列的并集；只预测一个目标时，只需提供对应模型的输入列。

## 3. 数据划分与泄漏防护

训练脚本只生成一次共享的外部 train/test 索引，并将其同时用于温度模型和湿度模型。

1. 使用固定随机种子生成约 80%/20% 的训练集和最终测试集。
2. 完全相同的重复样本被视为一个分组，不允许跨越训练集和测试集。
3. 两个模型使用完全相同的 train/test 行索引。
4. 温度和湿度的 X/y 数组分别构造，不合并输入特征。
5. 四个 scaler 均只在对应模型的 80% 训练数据上拟合。
6. `src.trainer` 的训练接口不接收任何测试数组。
7. 最终 20% 测试集仅用于训练完成后的指标、预测明细和测试图表。

共享索引保存在：

```text
results/split_indices.npz
```

当前不使用内部验证集。Early Stopping、ReduceLROnPlateau 以及 Adam/LBFGS 阶段选择均监控训练 MSE。这保证最终测试集不参与模型选择，但也意味着训练损失可能低估泛化误差，模型质量应以最终测试指标为准。

## 4. 环境安装

建议使用独立 Conda 环境，不要混用系统 Python、Conda `base` 和用户目录下的 Python 包。

```powershell
conda create -n mlp7 python=3.12 -y
conda activate mlp7
python -m pip install -r requirements.txt
```

安装后先验证 PyTorch：

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

主要依赖见 `requirements.txt`：PyTorch、NumPy、Pandas、scikit-learn、Matplotlib、Joblib 和 OpenPyXL。

### Windows `c10.dll` 错误

如果出现：

```text
OSError: [WinError 1114] ... Error loading ... torch/lib/c10.dll
```

说明当前 Python 环境中的 PyTorch 或其 DLL 依赖不可用，并非模型代码错误。请切换到能够成功执行 `import torch` 的 Conda 环境，再运行训练。不要在同一环境中混用 `%APPDATA%\Python\Python312\site-packages` 与 Conda 包。

当前工作站已验证 `aaclip` 环境可以正常加载 PyTorch：

```powershell
conda activate aaclip
python -c "import torch; print(torch.__version__)"
```

## 5. 训练

推荐使用筛选后的稳态工业数据：

```powershell
python train.py `
  --data results/steady_state_threshold_v1/industrial_data_steady_train.csv `
  --device auto
```

单行形式：

```powershell
python train.py --data results/steady_state_threshold_v1/industrial_data_steady_train.csv --device auto
```

### 训练参数

| 参数 | 必需 | 说明 | 默认值 |
|---|---:|---|---|
| `--data` | 是 | CSV、XLSX 或 XLS 训练数据 | 无 |
| `--device` | 否 | `auto`、`cpu` 或 `cuda` | `auto` |
| `--seed` | 否 | 数据划分和模型初始化随机种子 | 42 |
| `--config` | 否 | 为旧命令保留的兼容参数 | `config.py` |

实际配置由项目根目录下的 `config.py` 导入。如需调整特征、训练轮数或优化器参数，请直接修改该文件；当前 `--config` 不会动态加载另一个 Python 配置文件。

### 训练顺序

1. 读取数据并验证必需列、数值类型、NaN 和 Inf。
2. 生成共享的分组式 80%/20% 索引。
3. 分别构造温度和湿度的训练/测试数组。
4. 分别拟合 X scaler 和 y scaler。
5. 训练温度模型：Adam → LBFGS → 按训练 MSE 选择最终阶段。
6. 保存温度模型、指标、训练历史和图表。
7. 独立训练并保存湿度模型。
8. 写入总体运行摘要与环境信息。

训练过程中 Adam 阶段不会逐 epoch 打印日志。进入某个模型后终端暂时没有新输出通常表示训练仍在进行，不代表程序卡死。

## 6. 预测

### 同时预测温度和湿度

```powershell
python predict.py `
  --model-dir models `
  --model both `
  --input path/to/new_samples.csv `
  --output results/new_predictions.csv `
  --device auto
```

### 只预测一个目标

```powershell
python predict.py --model-dir models --model temperature --input path/to/new_samples.csv --output results/temperature_predictions.csv
python predict.py --model-dir models --model humidity --input path/to/new_samples.csv --output results/humidity_predictions.csv
```

预测输出列名为：

```text
Predicted Supply Air Temperature
Predicted Supply Air Humidity
```

预测脚本会从每个子目录读取自己的 `feature_names.json`、模型权重和 scaler，并按训练时的特征顺序重排输入列。缺列、非数值、NaN 或 Inf 会直接报错。

## 7. 输出文件

训练后的主要目录如下：

```text
models/
├── temperature/
│   ├── final_model.pt
│   ├── adam_best_model.pt
│   ├── lbfgs_best_model.pt
│   ├── x_scaler.pkl
│   ├── y_scaler.pkl
│   ├── feature_names.json
│   ├── target_names.json
│   └── model_config.json
└── humidity/
    └── ...（同上）

results/
├── split_indices.npz
├── data_quality_report.json
├── run_summary.json
├── environment.txt
├── temperature/
│   ├── training_history.csv
│   ├── metrics_train.csv
│   ├── metrics_test.csv
│   ├── relative_error_ranges.csv
│   └── test_predictions.csv
└── humidity/
    └── ...（同上）

figures/
├── temperature_train_scatter.png
├── temperature_test_scatter.png
├── temperature_*_relative_error.png
├── temperature_*_residual_hist.png
├── temperature_*_residual_vs_pred.png
├── temperature_loss_curve.png
├── humidity_train_scatter.png
├── humidity_test_scatter.png
└── humidity_*.png
```

`metrics_train.csv` 和 `metrics_test.csv` 至少包含：

- MAE：平均绝对误差
- RMSE：均方根误差
- R²：决定系数
- MSE、MaxAE、MBE 和相对误差统计

仓库根目录 `models/` 和 `results/` 中可能仍存在旧单模型产物。当前训练和预测流程只使用 `models/temperature/` 与 `models/humidity/` 子目录中的新产物。

## 8. 图表中文字体警告

如果终端出现：

```text
UserWarning: Glyph ... missing from font(s) DejaVu Sans
```

模型训练和指标计算不受影响，但图片中的中文可能显示为方框。可在 `src/visualization.py` 中为 Matplotlib 配置本机已安装的中文字体，例如 Microsoft YaHei 或 SimHei。

## 9. 测试

项目内置了模型结构、共享划分、重复样本隔离、独立 scaler 和工业数据清洗测试。

不额外安装 pytest 时，可以运行 unittest 测试：

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

如已安装 pytest，可运行全部测试文件：

```powershell
python -m pytest -q
```

## 10. 训练策略消融

`ablation/` 用于分别比较两个模型上的四种优化流程：

- Adam
- LBFGS
- Adam → Adam
- Adam → LBFGS

应先运行主训练以生成固定的 `results/split_indices.npz`，再执行：

```powershell
python ablation/run_ablation.py `
  --data results/steady_state_threshold_v1/industrial_data_steady_train.csv `
  --seeds 42
```

消融实验同样只使用训练数据执行优化，最终测试数据仅用于比较各方法的泛化指标。

## 11. 项目结构

```text
mlp7_group_a/
├── config.py                    # 双模型、特征、划分和训练参数
├── train.py                     # 双模型训练入口
├── predict.py                   # 单模型/双模型预测入口
├── requirements.txt
├── src/
│   ├── model.py                 # 通用 MLPRegressor
│   ├── data_loader.py           # 数据加载与质量检查
│   ├── preprocessing.py         # 共享划分与独立 scaler
│   ├── trainer.py               # Adam + LBFGS
│   ├── metrics.py               # 回归指标
│   ├── visualization.py         # 分模型图表
│   ├── industrial_cleaner.py    # 原始工业数据清洗
│   ├── lag_analysis.py          # 滞后分析
│   ├── reproducibility.py       # 随机种子
│   └── utils.py                 # 通用工具
├── steady_state_identifier.py   # 稳态区间识别
├── ablation/                    # 训练策略消融
├── tests/                       # 回归测试
├── data/                        # 原始、清洗及模板数据
├── models/                      # 模型与 scaler
├── results/                     # 指标、索引及运行摘要
├── figures/                     # 训练与测试图表
└── logs/                        # 数据清洗日志
```

## 12. 重要限制

- 当前没有内部验证集，超参数和训练轮数不应根据最终测试集反复人工调整。
- PyTorch LBFGS 不是 MATLAB `trainlm` 的等价实现。
- 当前工业模型的指标不能与仓库论文中的 Group A 指标直接比较。
- `data/synthetic_group_a*.csv`、`data/group_a_template.csv`、`data/new_samples_template.csv` 和 `generate_synthetic_data.py` 属于旧论文复现链路，不满足当前工业双模型的中文列名规范。
- 新数据必须沿用训练时的工程含义、单位和测量口径；仅列名相同并不保证可直接泛化。
#   m l p 7 _ g r o u p _ a _ t r u t h _ d a t a  
 