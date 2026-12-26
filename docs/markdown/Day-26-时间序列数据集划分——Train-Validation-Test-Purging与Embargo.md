# Day 26：时间序列数据集划分——Train、Validation、Test、Purging 与 Embargo

## 第二阶段：AI Quant Model（Day21～Day35）

今日主题：如何构建没有未来信息泄漏的量化机器学习训练集？

预计学习时间：60～90 分钟。

今天是第二阶段非常关键的一节课。

前面五天，我们已经完成了从真实 A 股数据到机器学习数据集的准备工作。

| 课程 | 核心任务 | 工程产出 |
|------|----------|----------|
| Day21 | 获取真实 A 股行情与财务因子 | 原始数据 |
| Day22 | 因子工程与时间对齐 | `ml_features.parquet` |
| Day23 | 未来 20 日收益率标签 | `ml_dataset.parquet` |
| Day24 | 缺失值与异常值处理 | `ml_dataset_cleaned.parquet` |
| Day25 | 特征标准化 | `ml_dataset_scaled.parquet` |
| Day26 | 时间序列切分与防止数据泄漏 | Train / Validation / Test |
| Day27 | 训练第一个模型 | Linear Regression |

今天我们要回答一个非常重要的问题：

> 为什么普通机器学习中常见的随机划分方法，不适合直接用于股票收益预测？

更进一步：

> 即使我们严格按照日期划分训练集和测试集，为什么仍然可能存在未来信息泄漏？

答案就涉及今天的两个核心概念：

- **Purging**：清除标签时间区间重叠的样本。
- **Embargo**：在相邻数据集之间设置时间隔离区间。

今天我们不仅学习理论，还会实现一个可复用的时间序列数据切分模块。

---

## 一、今日学习目标

| 模块 | 内容 | 学习目标 |
|------|------|----------|
| 理论1 | 为什么不能随机划分 | 理解金融时间序列的特殊性 |
| 理论2 | Train / Validation / Test | 理解三个数据集的职责 |
| 理论3 | 时间序列切分 | 掌握 Chronological Split |
| 理论4 | 标签区间重叠 | 理解隐藏的数据泄漏 |
| 理论5 | Purging | 掌握标签时间边界 |
| 理论6 | Embargo | 理解额外时间隔离 |
| 实践1 | 实现时间序列切分 | 正式工程代码 |
| 实践2 | 构建训练数据集 | 正式工程入口 |
| 实践3 | 自动化测试 | 验证切分正确性 |
| 实验 | 比较随机划分与时间划分 | 理解两种方式的区别 |

### 今日工程交付

我们继续使用现有的 `quant_ml` 工程。

新增：

```text
src/time_split.py
scripts/split_ml_dataset.py
tests/test_time_split.py
```

生成：

```text
data/processed/splits/
├── train.parquet
├── validation.parquet
├── test.parquet
└── split_report.csv
```

今天不训练模型。

我们的目标是：为 Day27 的第一个机器学习模型准备一套时间边界明确、可以审计的数据集。

---

## 二、为什么普通随机划分不适合量化？

### 2.1 回顾普通机器学习

在传统机器学习项目中，我们经常看到：

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)
```

这段代码会随机选择 80% 的样本作为训练集，20% 的样本作为测试集。

对于一些独立同分布的数据，这种方法很常见。

例如，使用房屋面积、楼层和位置预测房价。

但对于股票市场，问题就不一样了。

假设我们拥有：

```text
2020 年～2025 年
```

的股票历史数据。

随机划分后可能得到：

训练集：

```text
2020 年的股票数据
2022 年的股票数据
2024 年的股票数据
2025 年的股票数据
```

测试集：

```text
2021 年的股票数据
2023 年的股票数据
```

发现问题了吗？

我们在预测 2023 年的股票收益时，模型已经使用 2024 年和 2025 年的数据进行过训练。

这不符合真实历史交易过程。

在 2023 年，我们不可能知道 2024 年和 2025 年的股票表现。

因此，这种划分可能让测试结果过于乐观。

### 2.2 为什么量化必须尊重时间顺序？

真实交易过程是：

```text
过去数据
    ↓
训练模型
    ↓
预测未来
    ↓
未来结果发生
    ↓
评价模型
```

而不是：

```text
过去 + 未来数据
       ↓
    训练模型
       ↓
    预测过去
```

所以，对于我们的量化机器学习项目，必须遵守：

```text
Train Time < Validation Time < Test Time
```

也就是：

训练集在过去，验证集在中间，测试集在未来。

---

## 三、Train、Validation、Test 分别做什么？

这是机器学习工程中非常重要的基础知识。

### 3.1 Training Set：训练集

训练集用于：

学习模型参数。

例如线性回归：

```text
Ŷ = w1 * X1 + w2 * X2 + ... + wn * Xn + b
```

我们需要通过训练集学习：

```text
w1, w2, ..., wn, b
```

在 PyTorch 中：

```python
prediction = model(X_train)

loss = criterion(
    prediction,
    y_train,
)

loss.backward()

optimizer.step()
```

这里使用的就是训练数据。

### 3.2 Validation Set：验证集

验证集用于：

选择模型和调整超参数。

例如，我们准备训练 LightGBM。

有两个参数：

```text
num_leaves = 15
```

和：

```text
num_leaves = 31
```

到底哪个好？

我们不能只看训练集效果。

因为模型可能过拟合。

因此，我们使用验证集比较：

模型 A：

```text
Validation RankIC = 0.035
```

模型 B：

```text
Validation RankIC = 0.052
```

在其他条件相同的情况下，模型 B 在验证集上的 RankIC 更高。

因此，它可能是更好的候选模型。

但这并不意味着它一定能够在未来赚钱。

我们还需要测试集验证。

### 3.3 Test Set：测试集

测试集用于：

最终的样本外评价。

例如：

```text
Train：

2020～2022

Validation：

2023

Test：

2024～2025
```

我们在训练集训练模型。

在验证集调整参数。

最后，在测试集评价模型。

测试集不能反复用于调参。

否则：

```text
测试
  ↓
发现效果不好
  ↓
修改参数
  ↓
再次测试
  ↓
继续修改
```

最终测试集实际上也参与了模型选择。

这属于另一种形式的过拟合。

因此：

> 测试集应该尽可能模拟一次真正未知的未来。

---

## 四、量化数据切分的正确方式

### 4.1 按日期切分，而不是按行切分

我们的数据结构是：

| trade_date | symbol | PE | PB | label_return_20d |
|------------|--------|----|----|------------------|
| 2023-01-03 | A | 10 | 1.2 | 0.05 |
| 2023-01-03 | B | 15 | 1.8 | -0.02 |
| 2023-01-03 | C | 20 | 2.5 | 0.08 |
| 2023-01-04 | A | 11 | 1.3 | 0.03 |
| 2023-01-04 | B | 14 | 1.7 | 0.01 |

每一个交易日可能有数千只股票。

因此：

> 同一天的所有股票应该进入同一个数据集。

例如：

```text
2023-01-03
```

当天所有股票都属于训练集。

不能出现：

```text
股票A → Train

股票B → Validation

股票C → Test
```

因为我们要模拟的是：

在某个历史日期，对整个股票池进行预测。

所以，切分单位应该是：

```text
交易日期
```

而不是 DataFrame 的行号。

---

## 五、最容易忽略的问题：标签区间重叠

现在进入今天最重要的内容。

你还记得 Day23 吗？

我们定义：

```text
Y_{i,t} = P_{i,t+20} / P_{i,t} - 1
```

也就是未来 20 日收益率。

假设我们准备这样切分：

```text
Train：

2020-01-01 ～ 2023-12-31

Validation：

2024-01-01 ～ 2024-12-31
```

表面上看：

```text
Train < Validation
```

没有问题。

但是，考虑训练集中的最后一条样本：

```text
trade_date：

2023-12-29
```

它的标签：

```text
label_return_20d
```

需要使用：

```text
2024 年 1 月下旬
```

的股价。

于是：

```text
训练样本日期：

2023-12-29
```

但：

```text
训练标签结束日期：

2024-01-26（假设）
```

也就是说：

这条训练样本虽然属于 2023 年，但它的真实标签需要等到 2024 年才能知道。

如果我们模拟在 2023 年末训练模型，并从 2024 年初开始验证，那么这条样本的答案当时还没有揭晓。

所以它不能参与训练。

这就是：

**Label Overlap（标签区间重叠）问题。**

---

## 六、Purging：清除标签区间重叠

### 6.1 什么是 Purging？

Purging 可以理解为：

清除那些标签所使用的未来时间区间，与后续评价区间发生重叠的训练样本。

在我们当前采用的严格向前切分中，具体规则是：

```text
label_end_date < next_split_start
```

例如：

```text
Validation 开始：

2024-01-02
```

那么训练样本必须满足：

```text
label_end_date < "2024-01-02"
```

否则不能进入训练集。

**示例**

| trade_date | label_end_date | 是否保留 |
|------------|----------------|----------|
| 2023-11-20 | 2023-12-18 | 保留 |
| 2023-12-01 | 2023-12-29 | 保留 |
| 2023-12-15 | 2024-01-15 | 删除 |
| 2023-12-29 | 2024-01-26 | 删除 |

这样，我们就确保：

训练模型时使用的历史标签，在验证期开始之前已经实现。

### 6.2 为什么 Day23 要保存 label_end_date？

现在你应该理解了。

Day23 我们计算标签时，不仅保存：

```text
label_return_20d
```

还保存：

```text
label_end_date
```

例如：

```text
trade_date = 2023-12-15

label_end_date = 2024-01-15
```

这个字段就是用来确定：

一条训练样本的真实答案，最晚需要到哪一天才能知道。

如果没有这个字段，我们只能粗略地按照 20 个交易日进行间隔处理。

有了它，我们可以更准确地判断标签是否跨越切分边界。

不过还要记住 Day23 的限制：

当前 `shift(-20)` 计算的是某只股票后续第 20 条行情记录。

对于停牌股票，它未必等于严格的 20 个市场交易日。

因此，今天使用 `label_end_date` 可以正确约束当前标签定义的实际结束时间，但不会自动修复标签周期定义本身的问题。

---

## 七、Embargo：额外时间隔离

### 7.1 什么是 Embargo？

Embargo 的意思是：

在两个数据集之间额外设置一段不参与相邻训练或评价的时间区间。

假设：

```text
Train 结束：

2023-12-31

Validation 开始：

2024-01-02
```

我们已经通过 Purging 清除了跨越验证集开始日期的训练标签。

但是，在某些金融机器学习验证设计中，还可能希望进一步隔离相邻样本。

例如：

```text
Train
   ↓
Purging
   ↓
Embargo
   ↓
Validation
```

不过，这里要特别注意一个容易混淆的地方：

> Purging 和 Embargo 不是一回事。

Purging 解决的是：

标签区间重叠

Embargo 解决的是：

额外时间隔离

在严格的时间向前划分中，如果我们已经使用 `label_end_date` 完成 Purging，通常不需要机械地再添加 20 个交易日的 Embargo。

尤其在普通的前向训练、后向验证场景中，Embargo 不是一个必须存在的步骤。

它在更复杂的交叉验证设计中更加常见，例如 Purged K-Fold。

### 今天的工程设计

我们将：

- Purging 作为必需规则。
- Embargo 作为可选参数。
- 默认 `embargo_days=0`。

这样既能保证基础时间边界，又不会无意义地丢失过多训练数据。

---

## 八、今天采用什么切分方案？

我们先实现一个固定的时间序列切分方案。

例如：

```text
Train：

2020-01-01 ～ 2022-12-31

Validation：

2023-01-01 ～ 2023-12-31

Test：

2024-01-01 ～ 2025-12-31
```

这些日期只是示例。

实际使用时，要根据你 Day21 下载的数据覆盖范围调整。

如果你的真实数据只有 2023～2025 年，就不能直接使用上面的 2020 年作为训练开始时间。

我们今天的代码会从已有数据中读取日期，并使用日期比例切分，避免假设你的数据一定从某一年开始。

具体比例：

```python
train_ratio = 0.60

validation_ratio = 0.20

test_ratio = 0.20
```

但注意：

这里的比例是按照：

唯一交易日期数量

划分，而不是按照：

DataFrame 总行数

划分。

---

## 九、正式工程实践一：实现时间序列切分模块

### 9.1 项目目录

今天新增：

```text
quant_ml/
│
├── data/
│   └── processed/
│       ├── ml_dataset_scaled.parquet
│       └── splits/
│           ├── train.parquet
│           ├── validation.parquet
│           ├── test.parquet
│           └── split_report.csv
│
├── src/
│   ├── data_loader.py
│   ├── features.py
│   ├── financial_features.py
│   ├── labels.py
│   ├── data_cleaning.py
│   ├── feature_scaling.py
│   └── time_split.py
│
├── scripts/
│   ├── build_ml_features.py
│   ├── build_ml_dataset.py
│   ├── clean_ml_dataset.py
│   ├── scale_ml_dataset.py
│   └── split_ml_dataset.py
│
└── tests/
    ├── test_labels.py
    ├── test_data_cleaning.py
    ├── test_feature_scaling.py
    └── test_time_split.py
```

### 9.2 【正式工程代码】src/time_split.py

创建：

`src/time_split.py`

完整代码如下。

```python
import pandas as pd


def validate_split_dataset(
    df: pd.DataFrame,
    label_col: str,
) -> pd.DataFrame:
    """
    验证时间序列切分所需字段。
    """

    required = [
        "symbol",
        "trade_date",
        "label_end_date",
        label_col,
    ]

    missing = [
        col
        for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"缺少必要字段：{missing}"
        )

    data = df.copy()

    data["trade_date"] = pd.to_datetime(
        data["trade_date"],
        errors="raise",
    )

    data["label_end_date"] = pd.to_datetime(
        data["label_end_date"],
        errors="raise",
    )

    if data["trade_date"].isna().any():
        raise ValueError(
            "trade_date 存在缺失"
        )

    if data.duplicated(
        ["symbol", "trade_date"]
    ).any():
        raise ValueError(
            "存在重复的股票-日期记录"
        )

    # 标签有效的记录必须具有合法结束日期
    valid_label = data[label_col].notna()

    invalid_end = (
        valid_label
        & (
            data["label_end_date"].isna()
            | (
                data["label_end_date"]
                <= data["trade_date"]
            )
        )
    )

    if invalid_end.any():
        raise ValueError(
            "存在标签有效但结束日期不合法的样本"
        )

    return data.sort_values(
        ["trade_date", "symbol"]
    ).reset_index(drop=True)


def chronological_split(
    df: pd.DataFrame,
    label_col: str = "label_return_20d",
    train_ratio: float = 0.60,
    validation_ratio: float = 0.20,
    embargo_days: int = 0,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict,
]:
    """
    按唯一交易日期进行时间序列切分。

    规则：
    1. Train < Validation < Test
    2. 同一交易日所有股票属于同一数据集
    3. 训练标签必须在 Validation 开始前实现
    4. 验证标签必须在 Test 开始前实现
    5. 只保留标签已知的监督学习样本

    embargo_days：
        额外隔离的市场交易日数量。
        默认 0。
    """

    if not (
        0 < train_ratio < 1
        and 0 < validation_ratio < 1
        and train_ratio + validation_ratio < 1
    ):
        raise ValueError(
            "训练集和验证集比例不合法"
        )

    if embargo_days < 0:
        raise ValueError(
            "embargo_days 不能小于 0"
        )

    data = validate_split_dataset(
        df,
        label_col,
    )

    dates = pd.DatetimeIndex(
        sorted(
            data["trade_date"].unique()
        )
    )

    n_dates = len(dates)

    train_end_idx = int(
        n_dates * train_ratio
    )

    validation_end_idx = int(
        n_dates * (
            train_ratio + validation_ratio
        )
    )

    if not (
        0 < train_end_idx
        < validation_end_idx
        < n_dates
    ):
        raise ValueError(
            "交易日期数量不足，无法切分"
        )

    validation_start = dates[
        train_end_idx
    ]

    test_start = dates[
        validation_end_idx
    ]

    # 根据交易日期初步切分
    train = data[
        data["trade_date"] < validation_start
    ].copy()

    validation = data[
        (
            data["trade_date"]
            >= validation_start
        )
        & (
            data["trade_date"]
            < test_start
        )
    ].copy()

    test = data[
        data["trade_date"] >= test_start
    ].copy()

    # Purging：
    # 清除标签跨越下一数据集开始时间的样本
    train = train[
        train["label_end_date"]
        < validation_start
    ]

    validation = validation[
        validation["label_end_date"]
        < test_start
    ]

    # Embargo：
    # 额外剔除相邻边界之前的若干交易日
    if embargo_days > 0:

        train_dates = dates[
            :train_end_idx
        ]

        validation_dates = dates[
            train_end_idx:
            validation_end_idx
        ]

        if len(train_dates) <= embargo_days:
            raise ValueError(
                "训练期不足以设置 Embargo"
            )

        if len(validation_dates) <= embargo_days:
            raise ValueError(
                "验证期不足以设置 Embargo"
            )

        train_cutoff = train_dates[
            -embargo_days
        ]

        validation_cutoff = validation_dates[
            -embargo_days
        ]

        train = train[
            train["trade_date"]
            < train_cutoff
        ]

        validation = validation[
            validation["trade_date"]
            < validation_cutoff
        ]

    # 监督学习要求标签已知
    train = train[
        train[label_col].notna()
    ].copy()

    validation = validation[
        validation[label_col].notna()
    ].copy()

    test = test[
        test[label_col].notna()
    ].copy()

    train = train.reset_index(drop=True)

    validation = validation.reset_index(
        drop=True
    )

    test = test.reset_index(drop=True)

    if (
        train.empty
        or validation.empty
        or test.empty
    ):
        raise ValueError(
            "切分后存在空数据集，"
            "请检查数据时间范围、标签周期和切分比例"
        )

    # 最终边界检查
    assert (
        train["label_end_date"].max()
        < validation_start
    )

    assert (
        validation["label_end_date"].max()
        < test_start
    )

    assert (
        train["trade_date"].max()
        < validation["trade_date"].min()
    )

    assert (
        validation["trade_date"].max()
        < test["trade_date"].min()
    )

    metadata = {
        "train_start": train["trade_date"].min(),
        "train_end": train["trade_date"].max(),
        "validation_start": (
            validation["trade_date"].min()
        ),
        "validation_end": (
            validation["trade_date"].max()
        ),
        "test_start": test["trade_date"].min(),
        "test_end": test["trade_date"].max(),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "train_unique_dates": (
            train["trade_date"].nunique()
        ),
        "validation_unique_dates": (
            validation["trade_date"].nunique()
        ),
        "test_unique_dates": (
            test["trade_date"].nunique()
        ),
        "validation_boundary": validation_start,
        "test_boundary": test_start,
        "embargo_days": embargo_days,
    }

    return (
        train,
        validation,
        test,
        metadata,
    )
```

---

## 十、逐步理解这段代码

### 10.1 为什么使用唯一交易日期？

核心代码：

```python
dates = pd.DatetimeIndex(
    sorted(
        data["trade_date"].unique()
    )
)
```

假设：

```text
2025-01-02：3000 只股票

2025-01-03：3000 只股票

2025-01-06：3000 只股票
```

那么：

`dates`

只有：

```text
2025-01-02
2025-01-03
2025-01-06
```

三个日期。

我们按日期划分，而不是按 9000 条记录划分。

这样可以保证同一天的股票不会被拆到不同的数据集中。

### 10.2 为什么训练集要检查 label_end_date？

核心代码：

```python
train = train[
    train["label_end_date"]
    < validation_start
]
```

这意味着：

训练集中所有样本的未来收益，必须在验证集开始之前已经实现。

假设：

```text
Validation 开始：

2024-01-02
```

那么：

```text
label_end_date = 2023-12-29
```

可以保留。

但：

```text
label_end_date = 2024-01-15
```

必须删除。

这是今天最重要的 Purging 规则。

### 10.3 为什么验证集也需要 Purging？

因为我们还要使用验证集调整模型参数。

假设：

```text
Test 开始：

2025-01-02
```

但验证集最后一条样本：

```text
trade_date = 2024-12-20

label_end_date = 2025-01-20
```

如果我们假设在 2025 年初完成模型选择，那么这条验证样本的答案当时还不知道。

因此：

```python
validation = validation[
    validation["label_end_date"]
    < test_start
]
```

这一步也非常重要。

否则模型选择过程可能使用测试期内才实现的标签。

### 10.4 为什么测试集不需要同样的 Purging？

因为测试集后面暂时没有第四个评价数据集。

但测试集必须满足：

```python
label_return_20d.notna()
```

也就是说，测试样本的未来收益已经实现，我们才能计算模型评价指标。

如果我们以后增加新的时间段，或者采用滚动回测，就需要重新考虑各个时间边界。

---

## 十一、正式工程实践二：构建 Train / Validation / Test

### 11.1 【正式工程代码】scripts/split_ml_dataset.py

创建：

`scripts/split_ml_dataset.py`

完整代码：

```python
from pathlib import Path

import pandas as pd

from src.time_split import (
    chronological_split,
)


DATA_DIR = Path("data/processed")

INPUT_PATH = (
    DATA_DIR / "ml_dataset_scaled.parquet"
)

OUTPUT_DIR = (
    DATA_DIR / "splits"
)

LABEL_COLUMN = "label_return_20d"


def main():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"找不到输入文件：{INPUT_PATH}"
        )

    df = pd.read_parquet(
        INPUT_PATH
    )

    print("\n输入数据：")
    print(df.shape)

    print("\n日期范围：")
    print(
        df["trade_date"].min(),
        "～",
        df["trade_date"].max(),
    )

    (
        train,
        validation,
        test,
        metadata,
    ) = chronological_split(
        df,
        label_col=LABEL_COLUMN,
        train_ratio=0.60,
        validation_ratio=0.20,
        embargo_days=0,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train.to_parquet(
        OUTPUT_DIR / "train.parquet",
        index=False,
    )

    validation.to_parquet(
        OUTPUT_DIR / "validation.parquet",
        index=False,
    )

    test.to_parquet(
        OUTPUT_DIR / "test.parquet",
        index=False,
    )

    report = pd.DataFrame([
        {
            "dataset": "train",
            "rows": len(train),
            "unique_dates": (
                train["trade_date"].nunique()
            ),
            "start": train["trade_date"].min(),
            "end": train["trade_date"].max(),
            "label_end_max": (
                train["label_end_date"].max()
            ),
        },
        {
            "dataset": "validation",
            "rows": len(validation),
            "unique_dates": (
                validation["trade_date"].nunique()
            ),
            "start": (
                validation["trade_date"].min()
            ),
            "end": (
                validation["trade_date"].max()
            ),
            "label_end_max": (
                validation["label_end_date"].max()
            ),
        },
        {
            "dataset": "test",
            "rows": len(test),
            "unique_dates": (
                test["trade_date"].nunique()
            ),
            "start": test["trade_date"].min(),
            "end": test["trade_date"].max(),
            "label_end_max": (
                test["label_end_date"].max()
            ),
        },
    ])

    report.to_csv(
        OUTPUT_DIR / "split_report.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n数据切分完成：")

    print(
        report.to_string(index=False)
    )

    print("\n时间边界：")

    print(
        "Validation Boundary:",
        metadata["validation_boundary"],
    )

    print(
        "Test Boundary:",
        metadata["test_boundary"],
    )

    print("\n输出目录：")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
```

---

## 十二、运行工程

在项目根目录执行：

```bash
python -m scripts.split_ml_dataset
```

成功后：

```text
data/processed/splits/
├── train.parquet
├── validation.parquet
├── test.parquet
└── split_report.csv
```

输出报告可能类似：

| dataset | rows | unique_dates | start | end |
|---------|------|--------------|-------|-----|
| train | 800000 | 600 | 2020-01-02 | 2022-06-01 |
| validation | 260000 | 190 | 2022-07-01 | 2023-05-01 |
| test | 270000 | 200 | 2023-06-01 | 2024-06-28 |

以上数字只是示例，不是你的真实运行结果。

---

## 十三、自动化测试

### 13.1 【自动化测试】tests/test_time_split.py

创建：

`tests/test_time_split.py`

完整代码：

```python
import numpy as np
import pandas as pd

from src.time_split import (
    chronological_split,
)


def build_test_dataset():

    dates = pd.bdate_range(
        "2025-01-01",
        periods=100,
    )

    records = []

    for symbol in [
        "000001",
        "000002",
        "600519",
    ]:

        for i, date in enumerate(dates):

            future_idx = i + 5

            if future_idx < len(dates):

                label_end = dates[
                    future_idx
                ]

                label = 0.01

            else:

                label_end = pd.NaT

                label = np.nan

            records.append({
                "symbol": symbol,
                "trade_date": date,
                "label_end_date": label_end,
                "label_return_20d": label,
            })

    return pd.DataFrame(records)


def test_time_order():

    df = build_test_dataset()

    (
        train,
        validation,
        test,
        metadata,
    ) = chronological_split(
        df,
        train_ratio=0.60,
        validation_ratio=0.20,
    )

    assert (
        train["trade_date"].max()
        < validation["trade_date"].min()
    )

    assert (
        validation["trade_date"].max()
        < test["trade_date"].min()
    )


def test_purging():

    df = build_test_dataset()

    (
        train,
        validation,
        test,
        metadata,
    ) = chronological_split(
        df,
        train_ratio=0.60,
        validation_ratio=0.20,
    )

    assert (
        train["label_end_date"].max()
        < metadata["validation_boundary"]
    )

    assert (
        validation["label_end_date"].max()
        < metadata["test_boundary"]
    )


def test_no_unknown_labels():

    df = build_test_dataset()

    (
        train,
        validation,
        test,
        metadata,
    ) = chronological_split(
        df,
        train_ratio=0.60,
        validation_ratio=0.20,
    )

    for subset in [
        train,
        validation,
        test,
    ]:

        assert subset[
            "label_return_20d"
        ].notna().all()


def test_same_day_not_split():

    df = build_test_dataset()

    (
        train,
        validation,
        test,
        metadata,
    ) = chronological_split(
        df,
        train_ratio=0.60,
        validation_ratio=0.20,
    )

    train_dates = set(
        train["trade_date"]
    )

    validation_dates = set(
        validation["trade_date"]
    )

    test_dates = set(
        test["trade_date"]
    )

    assert train_dates.isdisjoint(
        validation_dates
    )

    assert train_dates.isdisjoint(
        test_dates
    )

    assert validation_dates.isdisjoint(
        test_dates
    )
```

运行：

```bash
pytest -q
```

这里的测试使用人工构造的小型数据，只是为了验证切分函数的逻辑。

正式模型训练仍然使用 Day21～25 生成的真实 A 股数据。

---

## 十四、教学实验：随机划分与时间划分

下面这部分属于：

**【教学实验】**

不需要进入正式工程。

我们只观察两种切分方式的时间范围。

```python
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
)


df = pd.read_parquet(
    "data/processed/ml_dataset_scaled.parquet"
)

df = df[
    df["label_return_20d"].notna()
].copy()

random_train, random_test = (
    train_test_split(
        df,
        test_size=0.2,
        random_state=42,
    )
)

print("随机划分：")

print(
    "Train:",
    random_train["trade_date"].min(),
    random_train["trade_date"].max(),
)

print(
    "Test:",
    random_test["trade_date"].min(),
    random_test["trade_date"].max(),
)
```

你很可能发现：

```text
Train：

2020～2025

Test：

2020～2025
```

也就是说：

训练集和测试集的时间范围高度重叠。

这与我们希望模拟的真实历史预测过程不一致。

相比之下，今天的时间序列切分可以保证：

```text
Train
   ↓
Validation
   ↓
Test
```

按时间顺序排列。

---

## 十五、一个非常重要的工程提醒

### 15.1 Day24、Day25 的预处理是否也需要检查？

需要。

这是今天必须强调的一点。

虽然我们已经在 Day24、Day25 使用了：

```python
groupby("trade_date")
```

进行截面填充、缩尾和标准化，但这不代表整个数据处理流程已经自动不存在泄漏。

我们还需要确认：

1. 每个交易日的股票池是否符合当时的实际可选范围。
2. 财务因子是否真正按照公告日期进行 PIT 对齐。
3. 截面统计是否只使用预测时点已经可获得的数据。
4. 是否存在使用全历史统计量进行的其他特征处理。
5. 是否存在使用未来收益筛选样本或股票池的操作。

今天的时间切分只能解决：

训练集、验证集、测试集之间的时间边界问题。

它不能自动修复之前已经发生的数据泄漏。

所以，Day27 训练模型之前，我们还要对最终特征列表做一次检查。

### 15.2 label_end_date 的严格含义

我们今天把：

```text
label_end_date
```

作为标签实现日期。

对于 Day23 的简单收盘价标签，这个处理可以作为基线。

但在更严格的实盘研究中，还需要考虑：

- 行情数据何时实际可获得。
- 财务数据公告时间。
- 信号在收盘前还是收盘后生成。
- 交易在当日还是下一交易日执行。
- 复权数据的历史可得性。
- 股票停牌与缺失行情。

例如，如果我们在 2025 年 3 月 3 日收盘后生成信号，就不能假设自己能在已经结束的当天收盘价无条件成交。

这些问题不会影响今天理解 Purging 的核心逻辑，但会影响未来回测的真实可信度。

---

## 十六、今日练习题

### 理论题

**题1：**

为什么不能直接对 A 股股票收益预测数据使用随机 `train_test_split()`？

**题2：**

Train、Validation、Test 的职责分别是什么？

**题3：**

为什么按照日期切分后，仍然可能出现未来信息泄漏？

**题4：**

Purging 和 Embargo 有什么区别？

**题5：**

为什么验证集也需要检查 `label_end_date`？

### 编程题

**题目1：修改数据切分比例**

将：

```python
train_ratio = 0.60
validation_ratio = 0.20
```

修改为：

```python
train_ratio = 0.70
validation_ratio = 0.15
```

观察三个数据集的样本数量变化。

**题目2：增加 Embargo**

将：

```python
embargo_days = 0
```

修改为：

```python
embargo_days = 5
```

比较训练集、验证集的样本数量变化。

**题目3：检查切分后的标签时间边界**

要求：

分别读取：

```text
train.parquet
validation.parquet
test.parquet
```

验证：

```python
train["label_end_date"].max() < validation["trade_date"].min()
```

以及：

```python
validation["label_end_date"].max() < test["trade_date"].min()
```

---

## 十七、练习参考答案

### 理论题答案

**第1题：**

随机划分可能让模型使用未来日期的数据训练，再预测更早日期的数据，不符合真实交易过程。

**第2题：**

Train 用于学习模型参数；Validation 用于模型选择和超参数调整；Test 用于最终样本外评价。

**第3题：**

因为未来收益标签可能跨越训练集和验证集的时间边界。即使样本日期属于训练集，它的标签也可能直到验证期才实现。

**第4题：**

Purging 用于清除标签区间重叠样本；Embargo 用于增加额外的时间隔离。

**第5题：**

因为验证集用于模型选择。如果验证标签需要在测试期才实现，那么模型选择过程就可能使用测试期的信息。

### 编程题答案

**题目1**

```python
train, validation, test, metadata = (
    chronological_split(
        df,
        train_ratio=0.70,
        validation_ratio=0.15,
    )
)

print(len(train))
print(len(validation))
print(len(test))
```

**题目2**

```python
train, validation, test, metadata = (
    chronological_split(
        df,
        train_ratio=0.60,
        validation_ratio=0.20,
        embargo_days=5,
    )
)

print(metadata)
```

这里的 Embargo 实现是额外删除边界前若干交易日的样本。

它属于我们当前前向切分工程中的可选隔离策略，并不是所有金融交叉验证方案中 Embargo 的唯一实现方式。

**题目3**

```python
from pathlib import Path
import pandas as pd


split_dir = Path(
    "data/processed/splits"
)

train = pd.read_parquet(
    split_dir / "train.parquet"
)

validation = pd.read_parquet(
    split_dir / "validation.parquet"
)

test = pd.read_parquet(
    split_dir / "test.parquet"
)

assert (
    train["label_end_date"].max()
    < validation["trade_date"].min()
)

assert (
    validation["label_end_date"].max()
    < test["trade_date"].min()
)

print("时间边界检查通过")
```

---

## 十八、Day26 工程验收

今天完成后，我们检查：

| 验收项目 | 要求 |
|----------|------|
| `src/time_split.py` | 实现时间序列切分 |
| `scripts/split_ml_dataset.py` | 正常运行 |
| `train.parquet` | 成功生成 |
| `validation.parquet` | 成功生成 |
| `test.parquet` | 成功生成 |
| `split_report.csv` | 成功生成 |
| 时间顺序 | Train < Validation < Test |
| 标签边界 | 通过 Purging 检查 |
| 同一天股票 | 不跨数据集 |
| 未知标签 | 不参与监督学习 |
| 自动化测试 | 全部通过 |

---

## 十九、Day26 总结

今天我们学习了金融机器学习中非常重要的三个概念。

**1. Chronological Split**

按照时间顺序划分：

```text
Train < Validation < Test
```

**2. Purging**

确保训练标签在后续评价期开始之前已经实现：

```text
label_end_date < next_split_start
```

**3. Embargo**

在必要时增加额外的时间隔离，降低相邻样本带来的潜在依赖问题。

现在，我们的工程已经形成：

```text
Day21：真实 A 股数据
        ↓
Day22：特征工程
        ↓
Day23：标签工程
        ↓
Day24：数据清洗
        ↓
Day25：特征标准化
        ↓
Day26：时间序列切分
        ↓
┌─────────────────────┐
│                     │
│   Train Dataset     │
│                     │
├─────────────────────┤
│                     │
│   Validation Data   │
│                     │
├─────────────────────┤
│                     │
│   Test Dataset      │
│                     │
└─────────────────────┘
        ↓
Day27：Linear Regression
```

---

## 今天最重要的一句话

> 在量化机器学习中，模型不仅不能提前看到未来的特征，也不能提前使用尚未实现的历史标签。

这就是为什么金融机器学习需要比普通随机划分更严格的时间控制。

下一课 Day27：训练我们的第一个 AI 量化选股模型——Linear Regression。

我们将第一次真正使用 Day21～26 构建的数据集，训练一个能够预测股票未来 20 日收益率的机器学习模型，并在验证集和测试集上评价其表现。

---

## Day26 小结

今天我们完成了量化机器学习的时间序列切分：

1. 理解随机划分会让训练集看到未来，不适合股票收益预测
2. 明确 Train / Validation / Test 的职责边界
3. 按交易日切分，同一天股票不跨数据集
4. 用 Purging 清除标签区间重叠：`label_end_date < next_split_start`
5. 把 Embargo 作为可选隔离，默认 `embargo_days=0`
6. 实现 `time_split.py`、切分入口与自动化测试
7. 输出 `train.parquet`、`validation.parquet`、`test.parquet` 与切分报告

Day26 最重要的一句话：

**模型不仅不能提前看到未来的特征，也不能提前使用尚未实现的历史标签。**

下一课：**Day27 — 训练第一个 AI 量化选股模型：Linear Regression**
