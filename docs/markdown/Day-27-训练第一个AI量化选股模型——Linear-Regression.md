# Day 27：训练第一个 AI 量化选股模型——Linear Regression

## 第二阶段：AI Quant Model（Day21～Day35）

今日主题：从真实 A 股因子到未来收益率预测

预计学习时间：60～90 分钟。

今天，我们终于进入机器学习模型训练阶段。

从 Day21 开始，我们已经连续完成了六天的工程开发。前面所做的数据采集、因子工程、标签工程、数据清洗、标准化和时间切分，都是为今天服务的。

今天要完成一个真正的监督学习闭环：

```text
股票因子 → 模型训练 → 未来收益预测 → 样本外评价
```

我们先使用最基础的机器学习模型：

**Linear Regression（线性回归）。**

你可能会问：既然已经学习了 PyTorch、MLP 和 Transformer，为什么不直接使用神经网络？

因为在量化研究中，我们需要先建立一个可靠的基准模型（Baseline）。

如果一个复杂的神经网络连简单线性回归都无法稳定超越，那么复杂度本身就没有价值。

今天我们不仅训练模型，还要理解如何判断模型是否真的具有预测能力。

---

## 一、今天的学习目标

| 模块 | 学习内容 | 目标 |
|------|----------|------|
| 理论1 | 线性回归数学原理 | 理解模型如何预测收益 |
| 理论2 | 最小二乘法 | 理解模型如何学习参数 |
| 理论3 | Ridge 正则化 | 理解如何限制过拟合 |
| 理论4 | MSE、MAE、R² | 理解回归评价指标 |
| 理论5 | IC、RankIC | 理解量化预测能力 |
| 实践1 | 读取真实训练数据 | 使用 Day26 产出 |
| 实践2 | 训练 Linear Regression | 建立 Baseline |
| 实践3 | 验证集评价 | 观察样本外表现 |
| 实践4 | 测试集评价 | 最终独立评价 |
| 实践5 | 保存模型和预测结果 | 为 Day28～35 复用 |
| 实验 | 分析模型系数 | 理解因子与预测收益的关系 |

### 今日工程交付

新增正式工程文件：

```text
src/models/linear_model.py
src/evaluation.py
scripts/train_linear_model.py
tests/test_linear_model.py
```

生成：

```text
models/linear_regression.joblib

data/predictions/
├── linear_validation.parquet
└── linear_test.parquet

reports/
├── linear_metrics.csv
└── linear_coefficients.csv
```

今天所有代码都属于已有 `quant_ml` 工程。

不重新下载数据，不重新创建项目。

---

## 二、回顾：我们现在拥有什么？

Day26 已经生成：

```text
data/processed/splits/
├── train.parquet
├── validation.parquet
├── test.parquet
└── split_report.csv
```

每一行代表：

某只股票在某个交易日的一条历史样本。

例如：

| 日期 | 股票 | PE_Z | PB_Z | ROE_Z | Momentum_Z | Label |
|------|------|------|------|-------|------------|-------|
| 2024-03-01 | A | -1.2 | -0.8 | 0.5 | 0.6 | 0.08 |
| 2024-03-01 | B | 0.5 | 0.3 | 1.1 | -0.4 | -0.03 |
| 2024-03-01 | C | -0.6 | -0.2 | 0.8 | 1.2 | 0.12 |

这里的数值仅用于说明数据结构。

我们的输入：

```text
X_{i,t} = [PE_{i,t}, PB_{i,t}, ROE_{i,t}, Momentum_{i,t}, Volatility_{i,t}]^T
```

监督学习目标：

```text
Y_{i,t} = R_{i, t → t+20}
```

这里继续使用 Day23 定义的未来 20 条行情记录收益率标签。它是研究基线，不应直接解释为可执行交易收益。

---

# 第一部分：线性回归的数学原理

## 三、什么是 Linear Regression？

假设我们只使用两个因子：

- PE
- ROE

预测未来 20 日收益率。

最简单的模型：

```text
Ŷ = w1 * PE + w2 * ROE + b
```

其中：

- `w1`：PE 的模型系数。
- `w2`：ROE 的模型系数。
- `b`：截距。
- `Ŷ`：预测的未来收益率。

例如，假设训练后得到：

```text
w1 = -0.008
w2 = 0.015
b = 0.02
```

这里假设 PE、ROE 都已经完成 Z-Score 标准化。

某只股票：

```text
PE_Z = -1
ROE_Z = 1.5
```

那么：

```text
Ŷ = (-0.008) * (-1) + (0.015) * (1.5) + 0.02
```

得到：

```text
Ŷ = 0.0505
```

即：

模型预测未来 20 日收益率为 5.05%。

注意，这只是演示计算，不代表真实模型能够达到这种预测精度。

---

## 四、线性回归究竟在学习什么？

你已经学习过神经网络，所以理解起来应该很容易。

线性回归本质上就是：

没有隐藏层的神经网络。

在 PyTorch 中：

```python
import torch.nn as nn

model = nn.Linear(
    in_features=5,
    out_features=1,
)
```

对应：

```text
Ŷ = WX + b
```

与普通线性回归的数学形式完全一致。

区别主要在于参数求解方式。

例如，`sklearn.linear_model.LinearRegression` 通常使用数值线性代数方法求解最小二乘问题，而我们之前的 PyTorch 模型主要使用梯度下降及其变体训练。

---

# 第二部分：模型如何学习参数？

## 五、最小二乘法

假设有三个训练样本：

| 股票 | 模型预测 | 实际收益 |
|------|----------|----------|
| A | 5% | 8% |
| B | -2% | -3% |
| C | 4% | 2% |

预测误差：

```text
e_i = Y_i - Ŷ_i
```

为了让预测尽可能接近真实值，线性回归通常最小化：

```text
MSE = (1 / N) * Σ (Y_i - Ŷ_i)^2
```

例如：

```text
MSE = ((0.08-0.05)^2 + (-0.03+0.02)^2 + (0.02-0.04)^2) / 3
```

得到：

```text
MSE ≈ 0.000467
```

模型不断调整参数：

```text
w1, w2, ..., wn, b
```

让损失函数尽可能小。

在线性代数中，我们可以写成：

```text
ŷ = Xw
```

最小二乘问题：

```text
min_w ||Xw - y||_2^2
```

在适当的满秩条件下，存在经典解：

```text
ŵ = (X^T X)^{-1} X^T y
```

但实际工程中通常不直接计算矩阵逆，因为可能存在数值稳定性问题。

Scikit-learn 会使用更合适的数值方法求解。

---

# 第三部分：为什么还要学习 Ridge Regression？

## 六、普通线性回归可能过拟合

假设我们使用：

```text
PE
PB
ROE
Momentum5
Momentum20
Volatility20
AmountRatio20
```

其中：

```text
Momentum5
Momentum20
```

可能存在较强相关性。

PE、PB 与其他估值因子之间也可能相关。

这叫：

**Multicollinearity（多重共线性）。**

它可能导致：

- 模型系数不稳定。
- 系数对样本变化非常敏感。
- 难以解释单个因子的独立作用。

因此，我们可以使用 Ridge Regression。

公式：

```text
L = Σ (Y_i - Ŷ_i)^2 + α * Σ w_j^2
```

相比普通线性回归，Ridge 增加了：

```text
α * Σ w_j^2
```

它会惩罚过大的模型系数。

其中：

```text
α
```

控制正则化强度。

- `α = 0`：接近普通最小二乘。
- `α` 较小：弱正则化。
- `α` 较大：更强的系数收缩。

但不是 `α` 越大越好。

过强的正则化也可能导致欠拟合。

### 今天的模型方案

我们训练两个模型：

**模型 A：Linear Regression**

作为最基础的 Baseline。

**模型 B：Ridge Regression**

作为带正则化的线性模型。

然后在验证集上比较。

这样我们就能开始建立真正的机器学习实验体系。

---

# 第四部分：量化预测模型应该如何评价？

## 七、为什么不能只看 MSE？

普通回归模型经常使用：

- MSE
- MAE
- R²

但量化选股还关心一个问题：

> 模型能否把未来表现更好的股票排在前面？

假设有三只股票：

| 股票 | 预测收益 | 实际收益 |
|------|----------|----------|
| A | 8% | 6% |
| B | 5% | 4% |
| C | 2% | -1% |

模型预测的具体数值并不完全准确。

但是排序：

```text
A > B > C
```

与实际排序一致。

对于 Top-K 选股，这可能很有价值。

因此，我们要引入两个重要指标：

IC 和 RankIC。

Day30～31 会系统学习它们，今天先实现基础评价。

---

## 八、MSE

Mean Squared Error：

```text
MSE = (1 / N) * Σ (Y_i - Ŷ_i)^2
```

特点：

- 对较大预测误差惩罚更重。
- 容易受到极端收益影响。
- 越小越好。

---

## 九、MAE

Mean Absolute Error：

```text
MAE = (1 / N) * Σ |Y_i - Ŷ_i|
```

特点：

- 更容易直观理解。
- 对极端误差没有平方放大。
- 越小越好。

例如：

```text
MAE = 0.05
```

表示平均绝对预测误差为 5 个百分点。

---

## 十、R²

决定系数：

```text
R² = 1 - Σ (Y_i - Ŷ_i)^2 / Σ (Y_i - Ȳ)^2
```

它衡量模型相对于使用样本均值预测的表现。

注意：

样本外 R² 可以为负数。

例如：

```text
R² = -0.03
```

不代表程序运行错误。

它表示模型在该数据集上的平方误差，比使用该数据集真实均值作为常数预测还大。

股票未来收益的噪声非常大，因此出现较低甚至负的样本外 R² 并不罕见。

---

# 第五部分：IC 与 RankIC

## 十一、什么是 IC？

IC：

**Information Coefficient（信息系数）**

通常表示：

预测值与未来实际收益之间的相关性。

常见的 Pearson IC：

```text
IC_t = Corr(Ŷ_{i,t}, Y_{i,t})
```

注意下标：

```text
t
```

我们通常在同一个交易日的股票截面上计算 IC。

例如，2025 年 3 月 3 日：

| 股票 | 预测收益 | 实际收益 |
|------|----------|----------|
| A | 0.08 | 0.10 |
| B | 0.05 | 0.06 |
| C | -0.02 | -0.01 |

计算当天所有股票预测值与真实收益之间的 Pearson 相关系数。

然后再对多个交易日的 IC 进行统计。

---

## 十二、什么是 RankIC？

RankIC 通常使用 Spearman 等级相关系数：

```text
RankIC_t = Spearman(Ŷ_{i,t}, Y_{i,t})
```

它更关注：

预测排名与实际收益排名是否一致。

例如：

模型预测：

```text
A > B > C
```

实际：

```text
A > B > C
```

那么 RankIC 为 1。

如果：

模型预测：

```text
A > B > C
```

实际：

```text
C > B > A
```

那么 RankIC 为 -1。

对于 Top-K 选股，RankIC 是非常值得关注的指标。

但不能只看 RankIC 就断定策略能够赚钱。

因为实际交易还受到：

- 股票池。
- 持仓权重。
- 换手率。
- 交易成本。
- 停牌与涨跌停。
- 市场风险暴露。

等因素影响。

这些内容将在后续课程中处理。

---

# 第六部分：正式工程开始

今天我们继续严格区分代码类型。

- **【正式工程代码】**：长期保留，后续模型复用。
- **【工程入口代码】**：调用正式模块，完成训练任务。
- **【自动化测试】**：验证模型与评价逻辑。
- **【教学实验】**：只用于理解，不进入正式运行流程。

---

## 七、工程目录

今天新增以下内容：

```text
quant_ml/
│
├── data/
│   ├── processed/
│   │   └── splits/
│   │       ├── train.parquet
│   │       ├── validation.parquet
│   │       └── test.parquet
│   │
│   └── predictions/
│       ├── linear_validation.parquet
│       └── linear_test.parquet
│
├── models/
│   └── linear_regression.joblib
│
├── reports/
│   ├── linear_metrics.csv
│   └── linear_coefficients.csv
│
├── src/
│   ├── __init__.py
│   ├── evaluation.py             # Day27 新增
│   │
│   └── models/
│       ├── __init__.py
│       └── linear_model.py       # Day27 新增
│
├── scripts/
│   └── train_linear_model.py     # Day27 新增
│
└── tests/
    └── test_linear_model.py      # Day27 新增
```

今天的训练脚本只读取 Day26 生成的三个数据集。

不会修改 Day21～26 的任何原始数据。

---

## 八、正式工程代码一：线性模型模块

### 8.1 src/models/linear_model.py

**【正式工程代码】**

```python
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
)


def create_linear_model():
    """
    创建普通线性回归模型。
    """

    return LinearRegression()


def create_ridge_model(
    alpha: float = 1.0,
):
    """
    创建 Ridge 回归模型。
    """

    if alpha <= 0:
        raise ValueError(
            "alpha 必须大于 0"
        )

    return Ridge(
        alpha=alpha,
    )


def get_model_coefficients(
    model,
    feature_columns: list[str],
):
    """
    提取线性模型系数。
    """

    if not hasattr(model, "coef_"):
        raise ValueError(
            "模型尚未训练"
        )

    coefficients = dict(
        zip(
            feature_columns,
            model.coef_,
        )
    )

    return coefficients
```

### 为什么要单独封装模型？

因为后面我们还会训练：

```text
LightGBM
CatBoost
MLP
```

我们希望：

模型创建

与：

数据读取
模型训练
模型评价
结果保存

相互分离。

这也是软件工程中非常重要的模块化设计。

---

## 九、正式工程代码二：评价模块

### 9.1 src/evaluation.py

**【正式工程代码】**

这个模块以后还会被 LightGBM、CatBoost 和 MLP 复用。

```python
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)


def calculate_regression_metrics(
    y_true,
    y_pred,
) -> dict:
    """
    计算回归指标。
    """

    y_true = np.asarray(
        y_true,
        dtype=float,
    )

    y_pred = np.asarray(
        y_pred,
        dtype=float,
    )

    if len(y_true) != len(y_pred):
        raise ValueError(
            "预测值与真实值长度不一致"
        )

    if len(y_true) == 0:
        raise ValueError(
            "评价数据不能为空"
        )

    if not (
        np.isfinite(y_true).all()
        and np.isfinite(y_pred).all()
    ):
        raise ValueError(
            "评价数据存在 NaN 或 Inf"
        )

    return {
        "mse": mean_squared_error(
            y_true,
            y_pred,
        ),
        "mae": mean_absolute_error(
            y_true,
            y_pred,
        ),
        "r2": r2_score(
            y_true,
            y_pred,
        ),
    }


def calculate_daily_ic(
    df: pd.DataFrame,
    prediction_col: str = "prediction",
    label_col: str = "label_return_20d",
    min_stocks: int = 5,
) -> pd.DataFrame:
    """
    按交易日期计算截面 IC 和 RankIC。

    IC：Pearson 相关系数
    RankIC：Spearman 相关系数
    """

    required = [
        "trade_date",
        prediction_col,
        label_col,
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"缺少字段：{missing}"
        )

    records = []

    for date, group in df.groupby(
        "trade_date"
    ):

        valid = group[
            [
                prediction_col,
                label_col,
            ]
        ].replace(
            [np.inf, -np.inf],
            np.nan,
        ).dropna()

        if len(valid) < min_stocks:
            continue

        # 常数序列的相关系数没有定义
        if (
            valid[prediction_col].nunique() < 2
            or valid[label_col].nunique() < 2
        ):
            continue

        ic = valid[
            prediction_col
        ].corr(
            valid[label_col],
            method="pearson",
        )

        rank_ic = valid[
            prediction_col
        ].corr(
            valid[label_col],
            method="spearman",
        )

        records.append({
            "trade_date": date,
            "ic": ic,
            "rank_ic": rank_ic,
            "stock_count": len(valid),
        })

    return pd.DataFrame(
        records,
        columns=[
            "trade_date",
            "ic",
            "rank_ic",
            "stock_count",
        ],
    )


def summarize_daily_ic(
    daily_ic: pd.DataFrame,
) -> dict:
    """
    汇总日度截面 IC。
    """

    if daily_ic.empty:
        return {
            "ic_mean": np.nan,
            "rank_ic_mean": np.nan,
            "ic_positive_ratio": np.nan,
            "rank_ic_positive_ratio": np.nan,
            "ic_days": 0,
        }

    return {
        "ic_mean": daily_ic["ic"].mean(),
        "rank_ic_mean": daily_ic[
            "rank_ic"
        ].mean(),
        "ic_positive_ratio": (
            daily_ic["ic"] > 0
        ).mean(),
        "rank_ic_positive_ratio": (
            daily_ic["rank_ic"] > 0
        ).mean(),
        "ic_days": len(daily_ic),
    }
```

### 这里需要理解两个细节

**第一：为什么按交易日计算 IC？**

因为我们的任务是：

同一天，对股票池中的股票进行排序

而不是简单比较不同年份、不同股票的所有预测值。

**第二：为什么要求至少 5 只股票？**

因为股票数量过少时，相关系数的统计意义很弱。

但 5 只是教学阶段的最低计算门槛，并不是严谨研究中推荐的股票池规模。

正式 A 股截面研究通常需要更多有效股票，并报告每日样本数量与覆盖率。

---

## 十、正式工程代码三：训练入口

### 10.1 今天使用哪些特征？

我们先使用 Day25 生成的截面 Z-Score 因子：

```python
FEATURE_COLUMNS = [
    "pe_zscore",
    "pb_zscore",
    "roe_zscore",
    "momentum_5_zscore",
    "momentum_20_zscore",
    "volatility_20_zscore",
    "amount_ratio_20_zscore",
]
```

此外，Day24 增加的缺失标记：

```text
pe_missing
pb_missing
roe_missing
```

也可以作为模型输入。

不过，今天为了便于解释线性模型系数，先只使用标准化后的数值因子。

之后我们可以做一个消融实验，比较加入缺失标记是否改善预测能力。

### 一个重要要求

不允许把 `label_return_20d` 或 `label_end_date` 加入特征列表。

另外，如果数据中缺少预期的财务因子，我们应该报错，而不是悄悄跳过。

因为这会改变实验定义。

### 10.2 scripts/train_linear_model.py

**【工程入口代码】**

完整代码：

```python
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.models.linear_model import (
    create_linear_model,
    create_ridge_model,
)

from src.evaluation import (
    calculate_regression_metrics,
    calculate_daily_ic,
    summarize_daily_ic,
)


SPLIT_DIR = Path(
    "data/processed/splits"
)

MODEL_DIR = Path("models")

PREDICTION_DIR = Path(
    "data/predictions"
)

REPORT_DIR = Path("reports")


LABEL_COLUMN = "label_return_20d"

FEATURE_COLUMNS = [
    "pe_zscore",
    "pb_zscore",
    "roe_zscore",
    "momentum_5_zscore",
    "momentum_20_zscore",
    "volatility_20_zscore",
    "amount_ratio_20_zscore",
]


def load_datasets():

    train = pd.read_parquet(
        SPLIT_DIR / "train.parquet"
    )

    validation = pd.read_parquet(
        SPLIT_DIR / "validation.parquet"
    )

    test = pd.read_parquet(
        SPLIT_DIR / "test.parquet"
    )

    return train, validation, test


def validate_features(
    datasets: dict,
):

    forbidden = [
        col
        for col in FEATURE_COLUMNS
        if col.startswith("label_")
    ]

    if forbidden:
        raise ValueError(
            f"标签字段不能作为特征：{forbidden}"
        )

    for name, df in datasets.items():

        required = (
            FEATURE_COLUMNS
            + [
                LABEL_COLUMN,
                "symbol",
                "trade_date",
            ]
        )

        missing = [
            col
            for col in required
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{name} 缺少字段：{missing}"
            )


def prepare_xy(
    df: pd.DataFrame,
):

    X = df[
        FEATURE_COLUMNS
    ].copy()

    y = df[
        LABEL_COLUMN
    ].copy()

    # 本课基线要求特征完整
    # 不在这里使用未来数据进行填充
    valid = (
        X.notna().all(axis=1)
        & np.isfinite(
            X.to_numpy(dtype=float)
        ).all(axis=1)
        & y.notna()
        & np.isfinite(
            y.to_numpy(dtype=float)
        )
    )

    X = X.loc[valid]

    y = y.loc[valid]

    metadata = df.loc[
        valid,
        [
            "symbol",
            "trade_date",
        ],
    ].copy()

    return X, y, metadata


def evaluate_model(
    model,
    X,
    y,
    metadata,
    dataset_name,
):

    prediction = model.predict(X)

    result = metadata.copy()

    result["prediction"] = prediction

    result[LABEL_COLUMN] = (
        y.to_numpy()
    )

    regression_metrics = (
        calculate_regression_metrics(
            y,
            prediction,
        )
    )

    daily_ic = calculate_daily_ic(
        result,
        prediction_col="prediction",
        label_col=LABEL_COLUMN,
    )

    ic_metrics = summarize_daily_ic(
        daily_ic
    )

    metrics = {
        "dataset": dataset_name,
        **regression_metrics,
        **ic_metrics,
    }

    return result, metrics


def main():

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PREDICTION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train, validation, test = (
        load_datasets()
    )

    datasets = {
        "train": train,
        "validation": validation,
        "test": test,
    }

    validate_features(datasets)

    X_train, y_train, meta_train = (
        prepare_xy(train)
    )

    X_val, y_val, meta_val = (
        prepare_xy(validation)
    )

    X_test, y_test, meta_test = (
        prepare_xy(test)
    )

    for name, X in [
        ("train", X_train),
        ("validation", X_val),
        ("test", X_test),
    ]:
        if X.empty:
            raise ValueError(
                f"{name} 没有有效训练或评价样本"
            )

    print("\n样本数量：")

    print(
        "Train:",
        len(X_train),
    )

    print(
        "Validation:",
        len(X_val),
    )

    print(
        "Test:",
        len(X_test),
    )

    # 模型候选
    candidates = {
        "linear": create_linear_model(),
        "ridge_0.1": create_ridge_model(
            alpha=0.1
        ),
        "ridge_1": create_ridge_model(
            alpha=1.0
        ),
        "ridge_10": create_ridge_model(
            alpha=10.0
        ),
    }

    validation_results = []

    fitted_models = {}

    # 只使用 Train 训练
    for name, model in candidates.items():

        print(
            f"\n训练模型：{name}"
        )

        model.fit(
            X_train,
            y_train,
        )

        fitted_models[name] = model

        _, metrics = evaluate_model(
            model,
            X_val,
            y_val,
            meta_val,
            dataset_name="validation",
        )

        metrics["model"] = name

        validation_results.append(
            metrics
        )

    validation_report = pd.DataFrame(
        validation_results
    )

    print("\n验证集模型比较：")

    print(
        validation_report[
            [
                "model",
                "mse",
                "mae",
                "r2",
                "rank_ic_mean",
            ]
        ].to_string(index=False)
    )

    # 根据验证集 RankIC 选择模型
    #
    # 不使用测试集参与模型选择
    valid_rank_ic = (
        validation_report.dropna(
            subset=["rank_ic_mean"]
        )
    )

    if valid_rank_ic.empty:
        raise ValueError(
            "验证集无法计算 RankIC，"
            "请检查每日有效股票数量"
        )

    best_row = (
        valid_rank_ic.sort_values(
            "rank_ic_mean",
            ascending=False,
        ).iloc[0]
    )

    best_name = best_row["model"]

    best_model = fitted_models[
        best_name
    ]

    print(
        "\n选择模型：",
        best_name,
    )

    # 评价验证集
    val_prediction, val_metrics = (
        evaluate_model(
            best_model,
            X_val,
            y_val,
            meta_val,
            dataset_name="validation",
        )
    )

    # 最终测试集只评价一次
    test_prediction, test_metrics = (
        evaluate_model(
            best_model,
            X_test,
            y_test,
            meta_test,
            dataset_name="test",
        )
    )

    val_metrics["model"] = best_name

    test_metrics["model"] = best_name

    # 保存模型
    model_path = (
        MODEL_DIR
        / "linear_regression.joblib"
    )

    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "feature_columns": FEATURE_COLUMNS,
            "label_column": LABEL_COLUMN,
        },
        model_path,
    )

    # 保存预测结果
    val_prediction.to_parquet(
        PREDICTION_DIR
        / "linear_validation.parquet",
        index=False,
    )

    test_prediction.to_parquet(
        PREDICTION_DIR
        / "linear_test.parquet",
        index=False,
    )

    # 保存指标
    metrics_report = pd.DataFrame([
        val_metrics,
        test_metrics,
    ])

    metrics_report.to_csv(
        REPORT_DIR / "linear_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 保存系数
    coefficients = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "coefficient": best_model.coef_,
    })

    coefficients.to_csv(
        REPORT_DIR / "linear_coefficients.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n最终评价：")

    print(
        metrics_report.to_string(
            index=False
        )
    )

    print("\n模型系数：")

    print(
        coefficients.to_string(
            index=False
        )
    )

    print("\n模型保存位置：")
    print(model_path)


if __name__ == "__main__":
    main()
```

---

# 第十一部分：逐步理解训练代码

## 十三、为什么必须显式指定特征？

我们使用：

```python
FEATURE_COLUMNS = [
    "pe_zscore",
    "pb_zscore",
    "roe_zscore",
    ...
]
```

而不是：

```python
df.select_dtypes(include="number")
```

原因是：

整个数据集中可能还存在：

```text
close
label_return_20d
pe_missing
amount
```

如果自动选择所有数值列，可能把不应该进入模型的数据加入训练。

尤其是：

```text
label_return_20d
```

一旦进入输入特征，模型就相当于提前看到了答案。

因此：

> 量化机器学习必须明确管理 Feature List。

---

## 十四、为什么只用训练集调用 fit()？

注意：

```python
model.fit(
    X_train,
    y_train,
)
```

这里没有：

```text
X_val
```

也没有：

```text
X_test
```

因为：

- Train：学习参数。
- Validation：选择模型。
- Test：最终评价。

这是 Day26 时间序列切分的直接应用。

---

## 十五、为什么选择验证集 RankIC 最高的模型？

因为我们的最终目标不是精确预测每只股票的收益率数值。

而是：

对股票进行排序，并选择预测表现较好的股票。

例如：

模型 A：

```text
MSE = 0.008
RankIC = 0.03
```

模型 B：

```text
MSE = 0.009
RankIC = 0.05
```

如果最终目标是 Top-K 排名，模型 B 可能更值得研究。

但也需要注意：

> RankIC 较高不一定意味着最终策略收益较高。

因此，今天我们用验证集 RankIC 作为模型选择指标，只是一个明确、可复现的实验约定。

Day30～34 会继续加入分层收益、换手率、交易成本和回测评价。

---

# 第十二部分：一个重要的工程细节：为什么暂时不重新训练？

你可能会想到：

既然已经在验证集选出了最好的模型，为什么不使用：

```text
Train + Validation
```

重新训练一次？

这个问题非常专业。

通常，最终模型确实可以在确定超参数后，使用更多历史数据重新训练。

但我们的项目目前还有两个限制。

**第一：我们正在建立第一版可审计 Baseline。**

今天先保持：

```text
Train 训练
Validation 选模型
Test 评价
```

便于明确区分三个数据集的作用。

**第二：如果使用 Train + Validation 重新训练，必须重新处理标签时间边界。**

因为验证集最后部分样本的标签可能直到测试期才实现。

不能直接把所有验证集样本无条件加入训练。

因此，今天不重新训练。

以后我们会在滚动训练和 Walk-Forward Backtest 中处理这一问题。

---

# 第十三部分：自动化测试

## 十六、【自动化测试】tests/test_linear_model.py

```python
import numpy as np
import pandas as pd

from src.models.linear_model import (
    create_linear_model,
    create_ridge_model,
)

from src.evaluation import (
    calculate_regression_metrics,
    calculate_daily_ic,
)


def test_linear_regression():

    X = np.array([
        [1.0],
        [2.0],
        [3.0],
        [4.0],
    ])

    y = np.array([
        2.0,
        4.0,
        6.0,
        8.0,
    ])

    model = create_linear_model()

    model.fit(X, y)

    prediction = model.predict(X)

    np.testing.assert_allclose(
        prediction,
        y,
        atol=1e-10,
    )


def test_ridge_regression():

    X = np.array([
        [1.0],
        [2.0],
        [3.0],
        [4.0],
    ])

    y = np.array([
        2.0,
        4.0,
        6.0,
        8.0,
    ])

    model = create_ridge_model(
        alpha=1.0
    )

    model.fit(X, y)

    prediction = model.predict(X)

    assert np.isfinite(
        prediction
    ).all()


def test_regression_metrics():

    y_true = np.array([
        0.1,
        0.2,
        0.3,
    ])

    y_pred = np.array([
        0.1,
        0.2,
        0.3,
    ])

    metrics = calculate_regression_metrics(
        y_true,
        y_pred,
    )

    assert np.isclose(
        metrics["mse"],
        0.0,
    )

    assert np.isclose(
        metrics["mae"],
        0.0,
    )

    assert np.isclose(
        metrics["r2"],
        1.0,
    )


def test_daily_ic():

    df = pd.DataFrame({
        "trade_date": [
            "2025-03-03"
        ] * 5,
        "prediction": [
            0.01,
            0.02,
            0.03,
            0.04,
            0.05,
        ],
        "label_return_20d": [
            0.01,
            0.02,
            0.03,
            0.04,
            0.05,
        ],
    })

    result = calculate_daily_ic(
        df
    )

    assert np.isclose(
        result["ic"].iloc[0],
        1.0,
    )

    assert np.isclose(
        result["rank_ic"].iloc[0],
        1.0,
    )
```

运行：

```bash
pytest -q
```

今天的测试重点是：

- 模型能够正常拟合。
- 模型预测结果是有限数值。
- 回归指标计算正确。
- IC、RankIC 计算正确。

---

# 第十四部分：运行第一个量化机器学习模型

在项目根目录执行：

```bash
python -m scripts.train_linear_model
```

如果运行成功，终端会输出类似：

```text
样本数量：

Train: 500000
Validation: 150000
Test: 150000
```

接着：

```text
训练模型：linear

训练模型：ridge_0.1

训练模型：ridge_1

训练模型：ridge_10
```

然后输出验证集模型比较结果。

例如：

| Model | MSE | MAE | R² | RankIC |
|-------|-----|-----|----|--------|
| Linear | 0.0092 | 0.071 | -0.012 | 0.025 |
| Ridge 0.1 | 0.0091 | 0.070 | -0.010 | 0.028 |
| Ridge 1 | 0.0090 | 0.070 | -0.009 | 0.032 |
| Ridge 10 | 0.0091 | 0.071 | -0.011 | 0.030 |

这些数字只是示例，不是实际运行结果，也不代表模型一定能够获得正 RankIC。

如果验证集所有模型的 RankIC 都为负，程序仍然可以选择其中最高的候选模型，但这不意味着模型已经具备有效选股能力。

这时应该保留实验结果，并在后续课程中分析原因。

---

# 第十五部分：如何理解模型系数？

今天还有一个非常有价值的实验。

我们已经保存：

```text
reports/linear_coefficients.csv
```

假设模型系数如下：

| Feature | Coefficient |
|---------|-------------|
| pe_zscore | -0.004 |
| pb_zscore | -0.003 |
| roe_zscore | 0.006 |
| momentum_20_zscore | 0.008 |
| volatility_20_zscore | -0.002 |

这些是假设数据。

我们可以初步理解：

**PE 系数为负**

```text
w_PE < 0
```

在控制模型中其他特征的情况下，PE 越高，模型预测收益越低。

这可能反映估值效应。

**ROE 系数为正**

```text
w_ROE > 0
```

在其他特征相同的条件下，ROE 越高，模型预测收益越高。

这可能反映盈利质量或盈利能力相关信息。

**Momentum 系数为正**

```text
w_Momentum > 0
```

说明模型学习到一定的动量方向关系。

但必须注意：

> 回归系数不是因果关系。

例如：

```text
ROE 系数为正
```

并不能证明：

提高 ROE 一定导致未来股价上涨

因为：

- 因子之间可能相关。
- 系数可能随市场环境变化。
- 不同行业的因子含义不同。
- 训练结果可能受到样本选择影响。

因此，我们后续还要分析系数稳定性、因子 IC 和样本外表现。

---

# 第十六部分：教学实验：可视化模型系数

**【教学实验】**

```python
import pandas as pd
import matplotlib.pyplot as plt


df = pd.read_csv(
    "reports/linear_coefficients.csv"
)

df = df.sort_values(
    "coefficient"
)

plt.figure(figsize=(10, 6))

plt.barh(
    df["feature"],
    df["coefficient"],
)

plt.title(
    "Linear Model Coefficients"
)

plt.xlabel(
    "Coefficient"
)

plt.grid(
    axis="x",
    alpha=0.3,
)

plt.tight_layout()

plt.show()
```

观察：

- 哪些因子的系数为正？
- 哪些因子的系数为负？
- 哪些因子的绝对系数较大？
- 这些结果是否符合你的经济直觉？

但不要仅凭系数绝对值大小就判断因子的重要性。

即使特征已经标准化，相关性和模型设定仍然会影响系数解释。

---

# 第十七部分：今天必须注意的三个问题

## 17.1 线性回归的预测值可能超出合理范围

例如：

```text
prediction = 0.35
```

表示预测未来 20 日收益率为 35%。

也可能：

```text
prediction = -0.50
```

表示预测下跌 50%。

线性回归没有对预测收益率施加上下界。

这并不一定是程序错误。

但对于股票收益预测，我们需要检查预测值分布，防止少数极端预测主导组合权重。

Day33 构建 Top-K 组合时，我们先使用排名，而不是直接把预测收益当作持仓权重。

## 17.2 样本数量大，不代表独立信息多

假设：

```text
3000 只股票
1000 个交易日
```

那么可能有：

```text
3000 × 1000 = 3000000
```

条样本。

看起来有 300 万条训练数据。

但这些样本并不是相互独立的。

因为：

- 同一天的股票受到共同市场因素影响。
- 同一股票相邻日期的特征高度相关。
- 未来 20 日收益标签存在大量重叠。
- 不同股票可能具有共同的行业和风格暴露。

所以不能简单认为：

300 万条股票样本

就等于：

300 万个独立样本

这也是为什么我们后续需要使用按日期统计的 IC，以及更严格的样本外验证。

## 17.3 今天的模型不是完整交易策略

我们现在得到的是：

```text
Ŷ_{i,t}
```

即：

股票未来收益率的预测值。

但完整量化策略还需要：

```text
Ŷ → Ranking → TopK → Portfolio → Orders
```

也就是：

```text
预测收益
   ↓
股票排名
   ↓
选出 Top-K
   ↓
确定持仓权重
   ↓
交易成本与风控
   ↓
实际执行
```

今天只是建立预测模型。

它是否能够转化为可交易的超额收益，还需要后续验证。

---

# 第十八部分：今日练习题

### 理论题

1. 为什么我们已经学习过神经网络，仍然要先训练 Linear Regression？
2. Linear Regression 和 Ridge Regression 的核心区别是什么？
3. 为什么股票收益预测中的 R² 可能为负数？
4. 为什么量化选股不能只看 MSE，还要看 RankIC？
5. 为什么不能根据测试集结果反复修改模型参数？

### 编程题

**题目1：增加 Ridge 参数**

将候选模型增加：

```python
ridge_100 = Ridge(alpha=100)
```

观察验证集 RankIC 是否改善。

**题目2：增加预测值分布统计**

分别计算：

```text
prediction_mean
prediction_std
prediction_min
prediction_max
```

并输出验证集与测试集的统计结果。

**题目3：检查预测排名**

读取：

```text
data/predictions/linear_test.parquet
```

选择某个交易日。

按：

```text
prediction
```

降序排列。

输出预测收益最高的 10 只股票。

---

# 第十九部分：练习参考答案

### 理论题答案

**第1题：**

因为 Linear Regression 结构简单、可解释、训练速度快，适合作为后续复杂模型的性能基准。

**第2题：**

Ridge 在最小二乘损失中增加 L2 正则化，限制模型系数过大，有助于改善多重共线性和部分过拟合问题。

**第3题：**

因为模型的平方误差可能比使用测试集均值进行常数预测更大。

**第4题：**

MSE 衡量预测数值误差，而 RankIC 衡量股票截面预测排名与实际收益排名之间的相关性。Top-K 选股尤其关注后者。

**第5题：**

因为反复根据测试集结果修改模型，相当于让测试集参与模型选择，会使最终评价产生选择偏差。

### 编程题答案

**题目1**

在训练脚本的候选模型中增加：

```python
"ridge_100": create_ridge_model(
    alpha=100.0
),
```

重新运行训练脚本即可。

需要注意，Ridge 的正则化强度还受到样本数量、特征尺度等因素影响，不能只根据 alpha 的数值大小直接判断正则化是否足够。

**题目2**

```python
import pandas as pd


for name in [
    "linear_validation",
    "linear_test",
]:

    df = pd.read_parquet(
        f"data/predictions/{name}.parquet"
    )

    print(f"\n{name}")

    print(
        df["prediction"].describe()
    )
```

**题目3**

```python
import pandas as pd


df = pd.read_parquet(
    "data/predictions/linear_test.parquet"
)

date = df["trade_date"].min()

daily = df[
    df["trade_date"] == date
]

top10 = daily.nlargest(
    10,
    "prediction",
)

print(
    top10[
        [
            "symbol",
            "trade_date",
            "prediction",
            "label_return_20d",
        ]
    ]
)
```

这里输出真实标签只是为了事后研究比较。

真实选股时，不能使用：

```text
label_return_20d
```

参与排序。

---

# 第二十部分：Day27 工程验收

今天结束前，我们检查以下内容。

| 验收项目 | 要求 |
|----------|------|
| `src/models/linear_model.py` | 可以创建 Linear 和 Ridge 模型 |
| `src/evaluation.py` | 能计算回归指标与 IC |
| `scripts/train_linear_model.py` | 能完成训练和评价 |
| `linear_regression.joblib` | 成功保存 |
| `linear_validation.parquet` | 成功保存 |
| `linear_test.parquet` | 成功保存 |
| `linear_metrics.csv` | 包含验证与测试指标 |
| `linear_coefficients.csv` | 包含模型系数 |
| 特征白名单 | 不包含 Label |
| 训练数据 | 仅使用 Train |
| 模型选择 | 仅使用 Validation |
| 测试集 | 不参与模型选择 |
| 自动化测试 | 全部通过 |

---

# 第二十一部分：Day27 总结

今天，我们第一次完成了真实 A 股机器学习模型的训练流程。

从 Day21 到今天：

```text
真实 A 股数据
     │
     ▼
Feature Engineering
     │
     ▼
Label Engineering
     │
     ▼
Data Cleaning
     │
     ▼
Feature Scaling
     │
     ▼
Time-Series Split
     │
     ▼
┌──────────────────────┐
│                      │
│  Linear Regression   │
│                      │
│  Ridge Regression    │
│                      │
└──────────────────────┘
     │
     ▼
预测未来 20 日收益
     │
     ▼
MSE / MAE / R²
     │
     ▼
IC / RankIC
     │
     ▼
模型保存与预测结果
```

到这里，我们已经不再只是准备数据，而是真正开始训练量化预测模型。

不过，今天的结果无论好坏，都应该视为第一版研究基线。

我们需要特别关注：

- 样本外 RankIC 是否稳定。
- 不同市场环境下模型是否有效。
- 模型是否存在明显过拟合。
- 预测结果能否形成有效的 Top-K 排名。
- 最终组合收益能否覆盖交易成本。

---

## 今天最重要的一句话

> 量化机器学习的目标，不是让模型在历史训练数据上预测得多么准确，而是让它在真正未知的未来，仍然具有稳定的预测能力。

---

## 下一课：Day28——LightGBM：从线性关系走向非线性量化选股

下一节我们将学习：

1. 为什么线性回归可能无法捕捉复杂的因子关系。
2. 决策树、梯度提升树和 GBDT 的基本原理。
3. LightGBM 如何处理非线性特征。
4. 如何复用 Day27 的训练与评价框架。
5. 如何使用验证集进行 Early Stopping。
6. 如何比较 LightGBM 与 Linear Regression 的样本外 RankIC。
7. 如何分析 Feature Importance。

从 Day28 开始，我们将逐步比较传统统计模型与更强大的机器学习模型，最终建立一个能够为 Top-K 选股提供预测信号的量化模型体系。

---

## Day27 小结

今天我们完成了第一个量化选股 Baseline：

1. 用 Linear Regression 建立可解释的收益预测基准
2. 同时比较 Ridge，用验证集 RankIC 选择模型
3. 理解 MSE、MAE、R² 与 IC、RankIC 的不同用途
4. 实现 `linear_model.py`、`evaluation.py` 与训练入口
5. 只在 Train 上 `fit`，只用 Validation 选模型，Test 只评价一次
6. 保存模型、预测结果、指标与系数
7. 明确：预测模型还不是完整交易策略

Day27 最重要的一句话：

**量化机器学习的目标，不是让模型在历史训练数据上预测得多么准确，而是让它在真正未知的未来，仍然具有稳定的预测能力。**

下一课：**Day28 — LightGBM：从线性关系走向非线性量化选股**
