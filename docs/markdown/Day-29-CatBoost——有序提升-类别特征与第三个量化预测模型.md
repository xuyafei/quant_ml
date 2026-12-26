# Day 29：CatBoost——有序提升、类别特征与第三个量化预测模型

## 第二阶段：AI Quant Model（Day21～Day35）

预计学习时间：60～90 分钟。

今天，我们继续完善自己的 A 股机器学习选股系统。

经过 Day21～Day28，我们已经完成了真实数据采集、财务因子、技术因子、未来收益标签、时间序列切分，以及 Linear Regression、Ridge、LightGBM 的训练。

今天引入第三类模型：CatBoost。

它与 LightGBM 同属于梯度提升决策树，但在树结构、类别特征处理和训练方法上有明显区别。

今天的核心问题是：

> 如果两个模型都使用 GBDT，为什么 CatBoost 和 LightGBM 可能产生不同的预测结果？我们又应该怎样公平地比较它们？

本节继续使用你已经修复的 `quant_ml` 工程，不重新下载行情，也不修改 Day21～Day28 已经完成的数据链路。

---

## 一、今日课程目标

| 模块 | 内容 | 目标 |
|------|------|------|
| 理论1 | CatBoost 与 GBDT | 理解模型基本结构 |
| 理论2 | Prediction Shift | 理解训练中的目标泄漏问题 |
| 理论3 | Ordered Boosting | 理解有序提升 |
| 理论4 | Ordered Target Statistics | 理解类别特征编码 |
| 理论5 | Oblivious Trees | 理解对称决策树 |
| 理论6 | CatBoost 超参数 | 学会控制复杂度 |
| 实践1 | 封装 CatBoost 模型 | 新增正式模型模块 |
| 实践2 | 训练与 Early Stopping | 复用 Day26 数据集 |
| 实践3 | 统一模型评价 | 比较三个模型 |
| 实践4 | 特征重要性 | 分析因子贡献 |
| 测试 | 自动化测试 | 验证工程正确性 |

今天新增：

```text
quant_ml/
├── src/
│   └── models/
│       └── catboost_model.py
├── scripts/
│   ├── train_catboost.py
│   └── compare_models.py
├── tests/
│   └── test_catboost_model.py
├── models/
│   └── catboost_model.cbm
├── data/
│   └── predictions/
│       ├── catboost_validation.parquet
│       └── catboost_test.parquet
└── reports/
    ├── catboost_metrics.csv
    ├── catboost_feature_importance.csv
    └── model_comparison.csv
```

---

## 二、为什么已经有 LightGBM，还要学习 CatBoost？

Day28，我们已经学习了 GBDT：

$$
F_M(x) = F_0(x) + \sum_{m=1}^{M} \eta h_m(x)
$$

其中每棵新树都尝试改善当前模型的预测。

CatBoost 同样采用梯度提升思想，但有两个非常值得学习的设计：

1. **Ordered Boosting**：有序提升。
2. **Oblivious Trees**：对称决策树。

另外，CatBoost 对类别特征提供了专门的处理机制。

对于 A 股量化，这意味着我们不仅可以输入：

```text
PE
PB
ROE
Momentum
Volatility
```

未来还可以研究：

```text
申万行业
交易所
股票板块
```

这些类别变量。

但必须强调：

> CatBoost 并不天然优于 LightGBM。

在纯数值因子、较少特征的任务上，LightGBM 可能更快，也可能表现更好。

我们需要用真实的样本外结果判断。

---

## 三、CatBoost 的第一个核心：Prediction Shift

这是今天最值得理解的理论知识。

### 3.1 什么是 Prediction Shift？

在传统 GBDT 中，每一轮模型都根据当前训练样本计算梯度，再利用这些梯度训练下一棵树。

在某些情况下，模型用于计算某个训练样本梯度的预测值，已经受到该样本自身标签的影响。

这样会导致训练阶段和真正预测未知样本时的统计行为存在差异。

这种现象称为 **Prediction Shift（预测偏移）**。

注意，这里讨论的不是 Day26 的时间序列泄漏，而是提升算法内部的训练偏差。

两者不能混为一谈。

### 3.2 用一个简单例子理解

假设只有四条样本：

| 样本 | ROE | 未来收益 |
|------|-----|----------|
| A | 8% | -2% |
| B | 12% | 1% |
| C | 18% | 5% |
| D | 25% | 8% |

我们希望预测 D 的收益。

一种更严格的思想是：

在构建用于 D 的训练统计量时，不直接利用 D 自己的标签。

CatBoost 的有序机制正是围绕减少这种自我依赖展开的。

不过，它不是简单地把数据集划分为前后两半，而是使用排列及相应的历史前缀统计来构建训练过程。

---

## 四、Ordered Boosting：有序提升

### 4.1 基本思想

假设我们有训练样本：

$$
D = \left\{ (x_1, y_1), \ldots, (x_n, y_n) \right\}
$$

首先构建一个样本排列：

$$
\pi = (\pi_1, \pi_2, \ldots, \pi_n)
$$

对于排列中第 `k` 个样本，理想化地理解，有序方法会利用排列中较早样本的信息，构建对当前样本的预测或梯度估计。

**有序训练的概念示意**

有序提升的目标，是减少传统提升方法中由训练样本自身标签参与预测构造而引起的偏差。

但请注意一个对我们尤其重要的问题：

> CatBoost 内部使用的样本排列，不等于真实交易时间顺序。

因此，即使使用 Ordered Boosting，我们仍然必须坚持 Day26 的规则：

```text
Train < Validation < Test
```

并且继续执行 Purging。

CatBoost 不会自动修复未来财务数据、错误标签、幸存者偏差或测试集泄漏。

---

## 五、Ordered Target Statistics：类别特征如何处理？

### 5.1 为什么类别特征比较特殊？

假设我们加入一个行业因子：

| 股票 | 行业 | ROE | 未来收益 |
|------|------|-----|----------|
| A | 银行 | 12% | 3% |
| B | 银行 | 11% | 2% |
| C | 电子 | 18% | 8% |
| D | 电子 | 16% | -1% |
| E | 医药 | 14% | 5% |

行业是字符串：

```python
industry = "银行"
```

传统线性模型不能直接对字符串进行数学运算。

常见做法是 One-Hot Encoding：

```text
industry_bank
industry_electronics
industry_medicine
```

但是，如果类别很多，One-Hot 可能产生大量稀疏特征。

CatBoost 提供了专门的类别特征处理机制。

### 5.2 什么是 Target Statistics？

一种直观思路是计算某个类别的历史平均标签。

例如：

$$
TS(\text{银行}) = \frac{\sum_{i:\,\text{industry}_i=\text{银行}} y_i}{N_{\text{银行}}}
$$

但如果我们直接使用全部训练标签来计算每个训练样本的编码，当前样本的标签也可能参与自身编码。

这会造成目标泄漏。

CatBoost 的有序目标统计通过排列前缀构造类别统计量，减少这种自我依赖。

一种简化表达为：

$$
TS_{i,k} = \frac{\sum_{j < k} \mathbf{1}(c_{\pi_j} = c_{\pi_k})\, y_{\pi_j} + a P}{\sum_{j < k} \mathbf{1}(c_{\pi_j} = c_{\pi_k}) + a}
$$

其中：

- `c_i`：类别。
- `y_i`：目标标签。
- `P`：先验值。
- `a`：平滑参数。
- `π`：样本排列。

这只是帮助理解的简化公式，CatBoost 的实际类别特征处理还包含多种机制。

### 5.3 量化研究中要特别警惕什么？

假设我们在 2023 年预测股票。

不能把 2024 年才实现的收益标签用于构造 2023 年的行业统计。

所以：

> Ordered Target Statistics 不等于金融时间意义上的 PIT 安全。

如果以后加入行业类别，我们必须确保：

- 行业分类在预测日期已经可获得。
- 训练集不包含验证期和测试期的未来标签。
- 不使用当前行业分类回填全部历史。
- 类别特征编码只在合法的训练边界内学习。

今天先使用现有的七个数值因子，不新增行业字段。

等后续真正构建历史行业分类数据时，再把类别特征接入 CatBoost。

---

## 六、CatBoost 的第二个核心：对称决策树

CatBoost 默认使用一种称为 Oblivious Tree 的对称树结构。

与 LightGBM 的 Leaf-wise 生长不同，对称树通常在同一深度的所有节点使用相同的分裂条件。

```text
LightGBM：非对称树
不同分支可以具有不同深度

CatBoost：对称树
同一深度使用相同分裂条件
```

对称树的优点包括：

- 结构规则。
- 预测过程通常较高效。
- 在一些任务上有助于限制模型复杂度。

但它也可能不如非对称树灵活。

对于我们的量化研究，最终仍然要比较样本外表现。

---

## 七、CatBoost 的关键超参数

| 参数 | 作用 | 今天的初始值 |
|------|------|--------------|
| `iterations` | 最大迭代次数 | 500 |
| `learning_rate` | 学习率 | 0.03 |
| `depth` | 树深度 | 5 |
| `l2_leaf_reg` | 叶子权重的 L2 正则化 | 3.0 |
| `loss_function` | 训练损失 | RMSE |
| `eval_metric` | 验证指标 | RMSE |
| `early_stopping_rounds` | 提前停止耐心轮数 | 30 |
| `random_seed` | 随机种子 | 42 |
| `thread_count` | CPU 线程数 | -1 |

### 为什么选择 depth=5？

因为今天只是建立一个中等复杂度的基线。

深度为 5 的对称树最多具有：

$$
2^{5} = 32
$$

个叶子。

如果把深度增加到 10：

$$
2^{10} = 1024
$$

模型容量就会显著增加。

这可能改善训练集表现，但也可能导致过拟合。

---

## 八、正式工程实践

### 8.1 安装 CatBoost

在现有 `quant_ml` 虚拟环境中执行：

```bash
python -m pip install catboost
```

验证：

```bash
python -c "import catboost; print(catboost.__version__)"
```

今天使用 CPU 训练即可，不需要额外配置 GPU。

---

## 九、【正式工程代码】模型模块

创建文件：

`src/models/catboost_model.py`

```python
from __future__ import annotations

from catboost import CatBoostRegressor


def create_catboost_model(
    iterations: int = 500,
    learning_rate: float = 0.03,
    depth: int = 5,
    l2_leaf_reg: float = 3.0,
    random_seed: int = 42,
) -> CatBoostRegressor:
    """
    创建 CatBoost 回归模型。

    目标：
        预测未来 20 期股票收益率。
    """

    if iterations <= 0:
        raise ValueError(
            "iterations 必须大于 0"
        )

    if not 0 < learning_rate <= 1:
        raise ValueError(
            "learning_rate 必须在 (0, 1] 之间"
        )

    if not 1 <= depth <= 16:
        raise ValueError(
            "depth 必须在 1～16 之间"
        )

    if l2_leaf_reg < 0:
        raise ValueError(
            "l2_leaf_reg 不能为负"
        )

    return CatBoostRegressor(
        iterations=iterations,
        learning_rate=learning_rate,
        depth=depth,
        l2_leaf_reg=l2_leaf_reg,
        loss_function="RMSE",
        eval_metric="RMSE",
        random_seed=random_seed,
        thread_count=-1,
        verbose=False,
        allow_writing_files=False,
    )


def train_catboost_model(
    model: CatBoostRegressor,
    X_train,
    y_train,
    X_validation,
    y_validation,
    early_stopping_rounds: int = 30,
) -> CatBoostRegressor:
    """
    使用训练集训练模型。

    Validation 仅用于 Early Stopping。
    """

    if early_stopping_rounds <= 0:
        raise ValueError(
            "early_stopping_rounds 必须大于 0"
        )

    model.fit(
        X_train,
        y_train,
        eval_set=(
            X_validation,
            y_validation,
        ),
        early_stopping_rounds=(
            early_stopping_rounds
        ),
        use_best_model=True,
        verbose=False,
    )

    return model
```

### 这里为什么使用 use_best_model=True？

假设模型训练 500 轮，但验证集 RMSE 在第 120 轮达到最低值。

那么我们希望最终保存的是验证表现最佳的模型，而不是最后一轮的模型。

`use_best_model=True` 可以让 CatBoost 保留验证集表现最佳的迭代结果。

需要注意：最佳轮数是根据验证集选出来的，因此验证集属于模型选择过程，不能再把它当作完全独立的最终测试结果。

---

## 十、正式工程训练入口

创建：

`scripts/train_catboost.py`

这里我们采用一个比 Day27、Day28 更稳妥的工程设计：

> 特征列表尽量从 Day27 已保存的模型元数据读取，避免三个训练脚本各自维护不同的字段列表。

如果你的 Day27 模型文件仍然采用我们课程中定义的结构：

```python
{
    "model": ...,
    "model_name": ...,
    "feature_columns": ...,
    "label_column": ...
}
```

下面的代码就可以直接读取它。

如果你已经调整过模型保存结构，只需要修改配置读取部分。

### 【工程入口代码】完整实现

```python
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.models.catboost_model import (
    create_catboost_model,
    train_catboost_model,
)

from src.evaluation import (
    calculate_regression_metrics,
    calculate_daily_ic,
    summarize_daily_ic,
)


SPLIT_DIR = Path("data/processed/splits")
MODEL_DIR = Path("models")
PREDICTION_DIR = Path("data/predictions")
REPORT_DIR = Path("reports")

LINEAR_MODEL_PATH = (
    MODEL_DIR / "linear_regression.joblib"
)


def load_feature_config():
    """
    复用 Day27 的特征定义。
    """

    if not LINEAR_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"缺少 Day27 模型：{LINEAR_MODEL_PATH}"
        )

    artifact = joblib.load(
        LINEAR_MODEL_PATH
    )

    if not isinstance(artifact, dict):
        raise ValueError(
            "Day27 模型文件不是预期的字典结构"
        )

    features = artifact.get(
        "feature_columns"
    )

    label = artifact.get(
        "label_column"
    )

    if not features or not label:
        raise ValueError(
            "Day27 模型缺少特征或标签元数据"
        )

    if len(set(features)) != len(features):
        raise ValueError(
            "特征列表存在重复字段"
        )

    if label in features:
        raise ValueError(
            "标签不能作为输入特征"
        )

    return list(features), label


def load_datasets():

    datasets = {}

    for name in [
        "train",
        "validation",
        "test",
    ]:

        path = SPLIT_DIR / f"{name}.parquet"

        if not path.exists():
            raise FileNotFoundError(path)

        datasets[name] = pd.read_parquet(
            path
        )

    return datasets


def validate_dataset(
    df,
    name,
    features,
    label,
):

    required = [
        "symbol",
        "trade_date",
        label,
        *features,
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name} 缺少字段：{missing}"
        )

    if df.duplicated(
        ["symbol", "trade_date"]
    ).any():
        raise ValueError(
            f"{name} 存在重复股票日期"
        )


def prepare_xy(
    df,
    features,
    label,
):
    """
    与 Day27 保持一致：
    只使用特征完整且标签有效的样本。

    不进行全历史均值填充。
    """

    X = df[features].copy()

    for col in features:
        X[col] = pd.to_numeric(
            X[col],
            errors="raise",
        )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    y = pd.to_numeric(
        df[label],
        errors="raise",
    )

    valid = (
        X.notna().all(axis=1)
        & y.notna()
        & np.isfinite(
            y.to_numpy(dtype=float)
        )
    )

    X = X.loc[valid].reset_index(
        drop=True
    )

    y = y.loc[valid].reset_index(
        drop=True
    )

    metadata = df.loc[
        valid,
        ["symbol", "trade_date"],
    ].reset_index(drop=True)

    return X, y, metadata


def evaluate_model(
    model,
    X,
    y,
    metadata,
    label,
    dataset_name,
    min_stocks,
):

    prediction = model.predict(X)

    result = metadata.copy()

    result["prediction"] = prediction
    result[label] = y.to_numpy()

    regression_metrics = (
        calculate_regression_metrics(
            y,
            prediction,
        )
    )

    daily_ic = calculate_daily_ic(
        result,
        prediction_col="prediction",
        label_col=label,
        min_stocks=min_stocks,
    )

    ic_metrics = summarize_daily_ic(
        daily_ic
    )

    metrics = {
        "model": "catboost",
        "dataset": dataset_name,
        "samples": len(result),
        **regression_metrics,
        **ic_metrics,
    }

    return result, metrics


def main():

    for path in [
        MODEL_DIR,
        PREDICTION_DIR,
        REPORT_DIR,
    ]:
        path.mkdir(
            parents=True,
            exist_ok=True,
        )

    features, label = load_feature_config()

    datasets = load_datasets()

    for name, df in datasets.items():
        validate_dataset(
            df,
            name,
            features,
            label,
        )

    X_train, y_train, _ = prepare_xy(
        datasets["train"],
        features,
        label,
    )

    X_val, y_val, meta_val = prepare_xy(
        datasets["validation"],
        features,
        label,
    )

    X_test, y_test, meta_test = prepare_xy(
        datasets["test"],
        features,
        label,
    )

    for name, X in [
        ("train", X_train),
        ("validation", X_val),
        ("test", X_test),
    ]:
        if X.empty:
            raise ValueError(
                f"{name} 没有有效样本"
            )

    print("\n模型特征：")
    print(features)

    print("\n数据规模：")
    print("Train:", len(X_train))
    print("Validation:", len(X_val))
    print("Test:", len(X_test))

    model = create_catboost_model()

    print("\n开始训练 CatBoost...")

    model = train_catboost_model(
        model,
        X_train,
        y_train,
        X_val,
        y_val,
        early_stopping_rounds=30,
    )

    print(
        "最佳迭代：",
        model.get_best_iteration(),
    )

    # 与 Day27、Day28 使用相同的 IC 门槛。
    # 这里不根据数据规模偷偷修改。
    MIN_STOCKS = 2

    val_prediction, val_metrics = (
        evaluate_model(
            model,
            X_val,
            y_val,
            meta_val,
            label,
            "validation",
            MIN_STOCKS,
        )
    )

    test_prediction, test_metrics = (
        evaluate_model(
            model,
            X_test,
            y_test,
            meta_test,
            label,
            "test",
            MIN_STOCKS,
        )
    )

    metrics = pd.DataFrame([
        val_metrics,
        test_metrics,
    ])

    print("\n评价结果：")
    print(
        metrics.to_string(index=False)
    )

    # CatBoost 原生模型
    model.save_model(
        str(
            MODEL_DIR / "catboost_model.cbm"
        )
    )

    # 保存推理元数据
    joblib.dump(
        {
            "model_name": "catboost",
            "feature_columns": features,
            "label_column": label,
            "best_iteration": (
                model.get_best_iteration()
            ),
            "min_stocks": MIN_STOCKS,
        },
        MODEL_DIR / "catboost_metadata.joblib",
    )

    # 预测结果
    val_prediction.to_parquet(
        PREDICTION_DIR
        / "catboost_validation.parquet",
        index=False,
    )

    test_prediction.to_parquet(
        PREDICTION_DIR
        / "catboost_test.parquet",
        index=False,
    )

    # 评价指标
    metrics.to_csv(
        REPORT_DIR / "catboost_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 特征重要性
    importance = pd.DataFrame({
        "feature": features,
        "importance": (
            model.get_feature_importance()
        ),
    })

    importance = importance.sort_values(
        "importance",
        ascending=False,
    )

    importance.to_csv(
        REPORT_DIR
        / "catboost_feature_importance.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n特征重要性：")
    print(
        importance.to_string(index=False)
    )

    print("\nCatBoost 训练完成。")


if __name__ == "__main__":
    main()
```

### 为什么这里坚持与 Day27 使用相同的有效样本？

因为我们今天的目标是公平比较模型。

Day28 的 LightGBM 可以原生处理 NaN，而 Day27 的线性模型采用了完整特征样本过滤。

如果 CatBoost 使用一套样本、LightGBM 使用另一套样本、Linear Regression 又使用第三套样本，那么最终 RankIC 差异就可能同时来自：

- 模型算法差异。
- 样本数量差异。
- 股票覆盖范围差异。
- 交易日期差异。

因此，今天 CatBoost 先采用 Day27 的完整样本过滤口径。

后续我们再单独研究缺失值处理能力，避免把多个实验变量混在一起。

---

## 十一、运行 CatBoost

在项目根目录执行：

```bash
python -m scripts.train_catboost
```

成功后会生成：

```text
models/
├── linear_regression.joblib
├── lightgbm_model.joblib
├── catboost_model.cbm
└── catboost_metadata.joblib
```

以及：

```text
data/predictions/
├── linear_validation.parquet
├── linear_test.parquet
├── lightgbm_validation.parquet
├── lightgbm_test.parquet
├── catboost_validation.parquet
└── catboost_test.parquet
```

我们终于拥有了三类不同的模型预测结果。

---

## 十二、正式工程实践：公平比较三个模型

这部分非常重要。

不能只把三个模型各自输出的 CSV 拼在一起，然后直接比较 RankIC。

我们应该先将三个模型的预测结果按照：

```text
symbol + trade_date
```

进行交集对齐。

然后在完全相同的股票、日期、真实标签上重新计算指标。

### 【正式工程代码】scripts/compare_models.py

```python
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import (
    calculate_regression_metrics,
    calculate_daily_ic,
    summarize_daily_ic,
)


PREDICTION_DIR = Path(
    "data/predictions"
)

REPORT_DIR = Path("reports")

LABEL_COLUMN = "label_return_20d"

MODEL_NAMES = [
    "linear",
    "lightgbm",
    "catboost",
]

MIN_STOCKS = 2


def load_prediction(
    model_name,
    dataset_name,
):

    path = (
        PREDICTION_DIR
        / f"{model_name}_{dataset_name}.parquet"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_parquet(path)

    required = [
        "symbol",
        "trade_date",
        "prediction",
        LABEL_COLUMN,
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{path} 缺少字段：{missing}"
        )

    if df.duplicated(
        ["symbol", "trade_date"]
    ).any():
        raise ValueError(
            f"{path} 存在重复预测记录"
        )

    result = df[required].copy()

    result["trade_date"] = pd.to_datetime(
        result["trade_date"]
    )

    result["symbol"] = result[
        "symbol"
    ].astype(str)

    return result


def compare_dataset(
    dataset_name,
):

    merged = None

    for model_name in MODEL_NAMES:

        df = load_prediction(
            model_name,
            dataset_name,
        )

        df = df.rename(
            columns={
                "prediction": (
                    f"prediction_{model_name}"
                ),
                LABEL_COLUMN: (
                    f"label_{model_name}"
                ),
            }
        )

        if merged is None:
            merged = df
        else:
            merged = merged.merge(
                df,
                on=[
                    "symbol",
                    "trade_date",
                ],
                how="inner",
                validate="one_to_one",
            )

    if merged is None or merged.empty:
        raise ValueError(
            f"{dataset_name} 没有共同评价样本"
        )

    # 检查不同模型保存的真实标签一致
    reference_label = merged[
        "label_linear"
    ].to_numpy(dtype=float)

    for model_name in MODEL_NAMES[1:]:

        candidate = merged[
            f"label_{model_name}"
        ].to_numpy(dtype=float)

        if not np.allclose(
            reference_label,
            candidate,
            equal_nan=True,
            rtol=1e-10,
            atol=1e-12,
        ):
            raise ValueError(
                f"{model_name} 的真实标签与"
                "Linear 模型不一致"
            )

    rows = []

    for model_name in MODEL_NAMES:

        prediction_col = (
            f"prediction_{model_name}"
        )

        prediction = merged[
            prediction_col
        ].to_numpy(dtype=float)

        if not np.isfinite(prediction).all():
            raise ValueError(
                f"{model_name} 预测存在非有限值"
            )

        regression = (
            calculate_regression_metrics(
                reference_label,
                prediction,
            )
        )

        ic_data = merged[
            [
                "trade_date",
                prediction_col,
                "label_linear",
            ]
        ].rename(
            columns={
                prediction_col: "prediction",
                "label_linear": LABEL_COLUMN,
            }
        )

        daily_ic = calculate_daily_ic(
            ic_data,
            prediction_col="prediction",
            label_col=LABEL_COLUMN,
            min_stocks=MIN_STOCKS,
        )

        ic_metrics = summarize_daily_ic(
            daily_ic
        )

        rows.append({
            "dataset": dataset_name,
            "model": model_name,
            "samples": len(merged),
            "unique_dates": (
                merged["trade_date"].nunique()
            ),
            **regression,
            **ic_metrics,
        })

    return pd.DataFrame(rows)


def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    validation = compare_dataset(
        "validation"
    )

    test = compare_dataset(
        "test"
    )

    report = pd.concat(
        [
            validation,
            test,
        ],
        ignore_index=True,
    )

    report.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n模型对比结果：")

    print(
        report[
            [
                "dataset",
                "model",
                "samples",
                "mse",
                "mae",
                "r2",
                "ic_mean",
                "rank_ic_mean",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
```

运行：

```bash
python -m scripts.compare_models
```

### 这段代码比简单拼接 CSV 多解决了什么问题？

它保证：

1. 三个模型使用同一批股票日期样本。
2. 三个模型的真实标签一致。
3. 重新计算 MSE、MAE、R²。
4. 重新计算每日 IC、RankIC。
5. 不会因为模型之间缺失值处理不同而直接比较不一致的样本。

不过，评价样本对齐并不意味着训练样本已经对齐。

如果要开展严格的算法对照实验，还应该让三个模型使用相同的训练样本。我们今天先完成预测结果对齐；后续会继续规范统一的数据处理与训练入口。

---

## 十三、如何解读三个模型的结果？

下面是假设的实验结果，不是你的真实 A 股数据。

| 模型 | Validation RankIC | Test RankIC | Test R² |
|------|-------------------|-------------|---------|
| Linear Regression | 0.028 | 0.021 | -0.012 |
| LightGBM | 0.052 | 0.034 | -0.006 |
| CatBoost | 0.049 | 0.041 | -0.004 |

从这个假设结果来看：

LightGBM 的验证集 RankIC 最高。

但 CatBoost 的测试集 RankIC 最高。

这说明什么？

> 验证集最优，不保证测试集也最优。

市场环境变化、样本噪声、模型复杂度和训练机制，都可能导致不同模型在不同时间段表现不同。

但我们不能在看到测试集结果后，直接宣布 CatBoost 是未来正式使用的最优模型。

因为这相当于使用测试集重新选择模型。

更严谨的流程是：

```text
Train：训练候选模型
          ↓
Validation：选择模型与参数
          ↓
冻结模型选择规则
          ↓
Test：最终独立评价
```

如果我们已经看过 Test 并决定继续调参，那么这段测试期就不再是完全未接触的最终样本外数据。

后续需要新的未使用时间段，或者采用规范的滚动样本外验证。

---

## 十四、CatBoost 的特征重要性

我们保存了：

```text
reports/catboost_feature_importance.csv
```

默认的 `get_feature_importance()` 对普通回归任务通常返回 PredictionValuesChange 类型的重要性。

它衡量特征变化对模型预测值的贡献程度，不等同于 LightGBM 的 Gain Importance。

因此：

> 不要直接把 CatBoost 的 Importance 数值与 LightGBM 的 Gain 数值比较。

例如：

| 因子 | CatBoost Importance（示例） |
|------|----------------------------|
| momentum_20_zscore | 28 |
| roe_zscore | 21 |
| volatility_20_zscore | 18 |
| pe_zscore | 14 |
| pb_zscore | 9 |
| momentum_5_zscore | 6 |
| amount_ratio_20_zscore | 4 |

这些数字仅用于解释。

我们更应该关注：

- 哪些因子在两个树模型中都排名靠前？
- 哪些因子只在某一个模型中重要？
- 特征重要性是否随训练窗口变化？
- 去掉某个因子后，样本外 RankIC 是否明显下降？

最后一个问题，就是后续会学习的 Feature Ablation（特征消融实验）。

---

## 十五、自动化测试

创建：

`tests/test_catboost_model.py`

**【自动化测试】**

```python
import numpy as np

from src.models.catboost_model import (
    create_catboost_model,
    train_catboost_model,
)


def test_catboost_training():

    rng = np.random.default_rng(42)

    X = rng.normal(
        size=(400, 4)
    )

    y = (
        0.5 * X[:, 0] ** 2
        + 0.3 * X[:, 1]
        - 0.2 * X[:, 2]
    )

    X_train = X[:300]
    y_train = y[:300]

    X_validation = X[300:]
    y_validation = y[300:]

    model = create_catboost_model(
        iterations=100,
        depth=4,
    )

    model = train_catboost_model(
        model,
        X_train,
        y_train,
        X_validation,
        y_validation,
        early_stopping_rounds=10,
    )

    prediction = model.predict(
        X_validation
    )

    assert len(prediction) == len(
        y_validation
    )

    assert np.isfinite(
        prediction
    ).all()

    assert model.get_best_iteration() >= 0


def test_catboost_importance():

    rng = np.random.default_rng(7)

    X = rng.normal(
        size=(200, 3)
    )

    y = (
        X[:, 0] ** 2
        + X[:, 1]
    )

    model = create_catboost_model(
        iterations=50,
        depth=3,
    )

    model.fit(
        X,
        y,
    )

    importance = (
        model.get_feature_importance()
    )

    assert len(importance) == 3

    assert np.isfinite(
        importance
    ).all()


def test_invalid_depth():

    try:
        create_catboost_model(
            depth=0
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "非法 depth 应该抛出 ValueError"
        )
```

运行：

```bash
pytest -q tests/test_catboost_model.py
```

之后再运行：

```bash
python -m scripts.train_catboost
python -m scripts.compare_models
```

---

## 十六、今日练习题

### 理论题

**题1：** CatBoost 和 LightGBM 都属于 GBDT，为什么预测结果可能不同？

**题2：** 什么是 Prediction Shift？它与 Day26 的未来信息泄漏有什么区别？

**题3：** Ordered Boosting 的核心思想是什么？

**题4：** 为什么直接使用全样本目标均值编码类别特征，可能造成目标泄漏？

**题5：** CatBoost 对称树和 LightGBM 非对称树有什么区别？

**题6：** 为什么 CatBoost 的 Feature Importance 不能直接与 LightGBM 的 Gain Importance 数值比较？

### 编程题

**题7：** 调整树深度。

分别使用：

```python
depth = 3
depth = 5
depth = 7
```

观察验证集 RankIC、训练时间和最佳迭代次数。

**题8：** 调整正则化强度。

比较：

```python
l2_leaf_reg = 1
l2_leaf_reg = 3
l2_leaf_reg = 10
```

观察模型的样本外表现。

**题9：** 输出三个模型在测试集上的预测相关性。

读取：

```text
linear_test.parquet
lightgbm_test.parquet
catboost_test.parquet
```

按照 `symbol + trade_date` 对齐后，计算三个模型预测值之间的相关系数矩阵。

**题10：** 分析 CatBoost 特征重要性。

找出排名前三的因子，并结合 Day27、Day28 的结果分析差异。

---

## 十七、练习参考答案

### 理论题答案

| 题目 | 参考答案 |
|------|----------|
| 1 | 两者的树结构、生长策略、训练算法、正则化方式和参数设置不同 |
| 2 | Prediction Shift 是提升训练过程中预测统计的偏移；Day26 关注训练与评价之间的时间和标签泄漏 |
| 3 | 使用有序机制减少当前样本标签对自身训练预测或梯度估计的影响 |
| 4 | 当前样本的标签可能进入自身编码，使模型提前获得与目标相关的信息 |
| 5 | 对称树同一深度使用相同分裂条件；非对称树不同分支可独立扩展 |
| 6 | 两者的重要性定义、计算方法和数值尺度不同 |

### 编程题答案

**题7、题8：参数实验**

修改模型创建参数即可：

```python
model = create_catboost_model(
    depth=3,
    l2_leaf_reg=10.0,
)
```

但每次只修改一个主要参数，更容易判断结果变化的原因。

建议优先使用验证集比较，不要反复依据测试集选择参数。

**题9：三个模型预测相关性**

```python
import pandas as pd

from pathlib import Path


prediction_dir = Path(
    "data/predictions"
)

models = [
    "linear",
    "lightgbm",
    "catboost",
]

merged = None

for model in models:

    df = pd.read_parquet(
        prediction_dir
        / f"{model}_test.parquet"
    )

    df = df[
        [
            "symbol",
            "trade_date",
            "prediction",
        ]
    ].rename(
        columns={
            "prediction": model
        }
    )

    if merged is None:
        merged = df
    else:
        merged = merged.merge(
            df,
            on=[
                "symbol",
                "trade_date",
            ],
            how="inner",
            validate="one_to_one",
        )

print(
    merged[models].corr()
)
```

这里的相关系数衡量的是不同模型预测值之间的相似程度，不是预测值与真实收益的相关性。

如果 LightGBM 和 CatBoost 的预测相关性非常高，说明两者可能学到了相似的信号。

如果相关性较低，但各自都有稳定的样本外预测能力，那么未来可以研究模型集成。

不过，模型预测相关性低并不自动意味着集成一定更好。

---

## 十八、Day29 工程验收

今日工程验收清单：

| 验收项目 | 状态 |
|----------|------|
| CatBoost 安装成功 | |
| `catboost_model.py` 创建完成 | |
| `train_catboost.py` 正常运行 | |
| CatBoost 模型文件成功保存 | |
| Validation 预测结果生成 | |
| Test 预测结果生成 | |
| CatBoost 评价报告生成 | |
| 特征重要性报告生成 | |
| `compare_models.py` 正常运行 | |
| 三个模型使用共同评价样本 | |
| 自动化测试通过 | |

---

## 十九、Day29 总结

今天，我们完成了第三类量化机器学习模型的学习。

现在整个模型体系已经具备：

```text
                 真实 A 股数据
                      │
                      ▼
                因子与标签工程
                      │
                      ▼
                 时间序列切分
                      │
          ┌───────────┼───────────┐
          │           │           │
          ▼           ▼           ▼
       Linear      LightGBM    CatBoost
       / Ridge
          │           │           │
          └───────────┼───────────┘
                      │
                      ▼
              统一样本外评价
                      │
                      ▼
              IC / RankIC / R²
                      │
                      ▼
               模型横向比较
```

我们今天最重要的收获有三个：

**第一，CatBoost 不只是另一个 GBDT。**

它在有序提升、类别特征统计和对称树结构方面有独特设计。

**第二，算法内部的防偏差机制不能替代金融时间序列验证。**

我们仍然必须坚持 PIT、Purging、Train / Validation / Test 隔离。

**第三，模型比较必须保证评价口径一致。**

如果股票池、时间范围和有效样本不同，直接比较 RankIC 就可能得出错误结论。

### 今天最重要的一句话

> 量化模型的价值，不在于使用了多么先进的算法，而在于它能否在严格一致的样本外环境中，提供稳定、可解释、可复现的预测信号。

---

## 下一课：Day30——IC、RankIC 与 ICIR：如何科学评价因子的预测能力？

我们将系统学习：

- IC、RankIC 的统计含义与数学公式。
- 为什么要按日期计算截面 IC。
- IC Mean、IC Std、ICIR。
- 正 IC、负 IC 与因子方向。
- IC 时间序列与滚动 IC。
- 为什么只有三只股票时 RankIC 不可靠。
- 如何评价模型预测信号是否稳定。
- 如何在 `quant_ml` 工程中构建完整的因子评价报告。

Day30 将是我们从模型训练走向量化研究评价体系的关键一课。

---

## Day29 小结

今天我们完成了第三个量化预测模型：

1. 理解 Prediction Shift 与 Ordered Boosting，并区分于时间泄漏
2. 了解 Ordered Target Statistics 与 Oblivious Trees
3. 实现 `catboost_model.py` 与训练入口
4. 从 Day27 元数据复用特征列表，保持样本过滤口径一致
5. 用 `compare_models.py` 按 `symbol + trade_date` 对齐后公平比较三模型
6. 理解 CatBoost Importance 与 LightGBM Gain 不可直接比数值
7. 明确：验证集选模型，测试集只做最终独立评价

Day29 最重要的一句话：

**量化模型的价值，不在于使用了多么先进的算法，而在于它能否在严格一致的样本外环境中，提供稳定、可解释、可复现的预测信号。**

下一课：**Day30 — IC、RankIC 与 ICIR：如何科学评价因子的预测能力？**
