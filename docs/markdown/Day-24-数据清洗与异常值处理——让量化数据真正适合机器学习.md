# Day 24：数据清洗与异常值处理——让量化数据真正适合机器学习

## 第二阶段：AI Quant Model（Day21～Day35）

今日主题：Missing Values、Outliers、Winsorization 与数据质量控制

预计学习时间：60～90 分钟。

今天我们继续在 Day21 建立的 `quant_ml` 工程上开发，不重新创建项目，也不重新下载 AkShare 数据。

先回顾一下前三天完成的工作。

| 课程 | 完成内容 | 工程产出 |
|------|----------|----------|
| Day21 | 获取真实 A 股行情与财务数据 | 原始数据与基础因子 |
| Day22 | 特征工程、财务因子整理、质量检查 | `ml_features.parquet` |
| Day23 | 计算未来 20 日收益率标签 | `ml_dataset.parquet` |
| Day24 | 数据清洗与异常值处理 | 清洗后的 ML Dataset |
| Day25 | 标准化与特征变换 | 标准化特征 |
| Day26 | 时间序列数据集划分 | Train / Validation / Test |
| Day27 | 训练第一个机器学习模型 | Linear Regression |

从今天开始，我们真正进入机器学习的数据预处理阶段。

不过，今天有一个特别重要的原则：

> 数据清洗不是把所有异常数据删除，而是在尽量保留真实市场信息的前提下，处理数据错误、缺失值和极端值。

对于量化来说，这个区别非常重要。

---

## 一、今天究竟要完成什么？

我们先明确工程目标，再开始理论和代码。

Day23 已经生成：

```text
data/processed/ml_dataset.parquet
```

它可能包含：

| symbol | trade_date | PE | PB | ROE | Momentum20 | label_return_20d |
|--------|------------|----|----|-----|------------|------------------|
| 000001 | 2025-03-03 | 5.2 | 0.6 | 0.11 | 0.05 | 0.08 |
| 000002 | 2025-03-03 | 8.5 | 0.9 | 0.08 | -0.03 | -0.02 |
| 600519 | 2025-03-03 | 28.6 | 9.2 | 0.30 | 0.06 | 0.04 |
| 600036 | 2025-03-03 | NaN | 0.8 | 0.14 | 0.02 | 0.03 |
| 601318 | 2025-03-03 | 1000 | 1.1 | 0.10 | 0.01 | -0.05 |

表中的数字仅用于讲解，不是你的真实数据。正式实践仍然使用 Day21～23 已经下载和生成的数据。

观察这张表。

它至少存在两个问题：

第一，部分因子缺失。

```text
pe = NaN
```

第二，部分因子出现极端值。

```text
pe = 1000
```

如果直接将这些数据输入机器学习模型，可能产生问题。

例如：

- 线性回归无法直接处理 NaN。
- 极端值可能严重影响模型参数。
- 不同股票的因子分布可能差异很大。
- 错误的缺失值填充可能引入未来信息。
- 不合理的数据删除可能造成样本选择偏差。

因此，今天我们要建立一个独立的数据清洗模块。

### 今日工程交付

新增两个正式工程文件：

```text
src/data_cleaning.py
scripts/clean_ml_dataset.py
```

新增一个测试文件：

```text
tests/test_data_cleaning.py
```

最终生成：

```text
data/processed/ml_dataset_cleaned.parquet
data/processed/data_cleaning_report.csv
```

注意：今天不覆盖 Day23 的原始 `ml_dataset.parquet`。

原始数据应当保留，方便后续追踪问题和比较不同清洗方案。

---

## 二、先理解：量化数据为什么会出现缺失值？

这是今天第一个理论知识点。

在普通机器学习项目中，缺失值可能来自数据采集错误。

但在金融数据中，缺失值往往还有经济含义。

例如：

| 因子 | 可能缺失的原因 |
|------|----------------|
| PE | 公司亏损，市盈率不适用 |
| PB | 净资产异常、数据源未提供 |
| ROE | 财报尚未披露、数据缺失 |
| Momentum20 | 上市不足 20 个交易日 |
| Volatility20 | 历史行情不足 |
| Amount Ratio | 成交额数据缺失或历史窗口不足 |

这里要特别强调 PE。

市盈率：

```text
PE = Price / EPS
```

如果公司每股收益为负：

```text
EPS < 0
```

那么传统意义上的正市盈率就不再适用。

部分数据供应商会将这类 PE 设置为缺失。

因此：

> PE 缺失不一定意味着数据错误，也可能意味着公司正在亏损。

这会带来一个很有意思的问题。

假设：

```python
df["pe"] = df["pe"].fillna(0)
```

你认为合理吗？

不一定。

因为：

```text
PE = 0
```

可能会让模型错误地认为这家公司估值极低。

如果使用 PE 越低越好的传统因子评分方法，甚至可能把它排在前面。

所以我们需要区分：

> 数据缺失与经济含义上的不适用。

---

## 三、缺失值处理的四种方法

### 3.1 方法一：直接删除

Pandas：

```python
df.dropna()
```

例如：

| 股票 | PE | PB | ROE |
|------|----|----|-----|
| A | 10 | 1.2 | 0.15 |
| B | NaN | 0.9 | 0.10 |
| C | 20 | 2.5 | 0.18 |

执行：

```python
df = df.dropna()
```

结果：

| 股票 | PE | PB | ROE |
|------|----|----|-----|
| A | 10 | 1.2 | 0.15 |
| C | 20 | 2.5 | 0.18 |

B 被删除。

这看起来很简单。

但对于量化数据，可能带来一个严重问题：

**样本选择偏差。**

例如，亏损企业更容易缺少 PE。

如果删除所有 PE 缺失的股票，那么训练数据就可能系统性地排除亏损企业。

最终模型学习到的并不是完整股票池的规律。

因此：

> 不建议直接对整个量化数据集使用 `dropna()`。

### 3.2 方法二：均值填充

假设：

```text
pe = [10, 15, 20, NaN]
```

均值：

```text
Mean = (10 + 15 + 20) / 3 = 15
```

填充后：

```text
pe = [10, 15, 20, 15]
```

Pandas：

```python
df["pe"] = df["pe"].fillna(
    df["pe"].mean()
)
```

这种方法实现简单。

但存在两个问题。

第一，均值容易受到极端值影响。

第二，如果直接计算整个历史数据集的均值，就会使用未来日期的数据。

例如：

```python
df["pe"].mean()
```

可能使用 2025 年的数据去填充 2023 年的 PE。

对于严格的历史回测，这可能造成前视偏差。

### 3.3 方法三：中位数填充

中位数：

```text
Median(X)
```

假设：

```text
pe = [10, 12, 15, 18, 1000]
```

均值：

```text
Mean = 211
```

中位数：

```text
Median = 15
```

很明显，中位数更不容易受到极端值影响。

Pandas：

```python
df["pe"] = df["pe"].fillna(
    df["pe"].median()
)
```

但是，同样需要注意时间问题。

不能直接使用整个历史数据集的中位数填充过去的数据。

### 3.4 方法四：截面中位数填充

这是量化因子处理中常见的方法之一。

什么叫截面？

假设：

```text
2025-03-03
```

这一天有 3000 只股票。

我们可以计算这 3000 只股票的 PE 中位数。

然后只用这一天的中位数填充这一天的缺失值。

数学表达：

```text
X̃_{i,t} = X_{i,t}          如果 X_{i,t} 有效
X̃_{i,t} = Median(X_{·,t})  如果 X_{i,t} 缺失
```

其中：

- `i`：股票。
- `t`：交易日期。
- `X_{·,t}`：日期 `t` 所有股票的因子值。

例如：

| 股票 | 日期 | PE |
|------|------|----|
| A | 2025-03-03 | 10 |
| B | 2025-03-03 | 15 |
| C | 2025-03-03 | NaN |
| D | 2025-03-03 | 20 |

当天中位数：

```text
Median = 15
```

所以：

股票 C 的 PE 填充为 15

Pandas：

```python
df["pe"] = df["pe"].fillna(
    df.groupby("trade_date")["pe"]
      .transform("median")
)
```

这是今天我们要学习的核心方法。

但它也有一个前提：

> 用于计算截面中位数的股票及其因子值，必须在对应的预测时点已经可获得。

如果当天的截面数据包含后来才披露的财务信息，仍然会发生未来信息泄漏。

因此，截面填充不能代替 Day22 的 PIT 数据检查。

---

## 四、为什么还要增加缺失标记？

这是一个非常实用的机器学习技巧。

假设：

```text
pe = NaN
```

我们使用中位数：

```text
pe = 15
```

填充之后，模型无法知道：

原始 PE 就是 15

还是：

原始 PE 缺失，后来填充成 15

但是，这两种情况可能有不同的经济含义。

因此，我们可以增加一个字段：

```text
pe_missing
```

规则：

```text
MissingFlag = 1  如果原始值缺失
MissingFlag = 0  如果原始值有效
```

例如：

| 股票 | 原始 PE | 填充 PE | pe_missing |
|------|---------|---------|------------|
| A | 10 | 10 | 0 |
| B | NaN | 15 | 1 |
| C | 20 | 20 | 0 |

这样，模型既能获得填充后的数值，也能知道原始数据是否缺失。

对于 LightGBM、CatBoost 等树模型，缺失值本身也可以被模型处理。因此，填充并不是所有模型都必须执行的操作。

今天我们先实现一套统一的基础清洗流程，后续训练时再比较不同方案。

---

## 五、什么是异常值？

异常值：

**Outlier**

例如：

```text
pe = [10, 12, 15, 18, 1000]
```

这里的 1000 就是一个极端值。

但需要注意：

> 极端值不一定是错误值。

例如，某家公司净利润非常低，但股价仍然较高，就可能产生非常高的 PE。

这在经济上可能是真实的。

如果我们直接删除它，就可能丢失有价值的信息。

因此，量化因子处理中经常采用：

**Winsorization（缩尾处理）**

而不是简单删除极端样本。

---

## 六、Winsorization：缩尾处理

### 6.1 什么是缩尾？

假设某个因子：

```text
[1, 2, 3, 4, 5, 6, 7, 8, 9, 100]
```

我们希望限制极端值的影响。

可以使用：

```text
下分位数：5%

上分位数：95%
```

得到：

```text
Lower = Q_0.05
Upper = Q_0.95
```

然后：

```text
X' = Lower   如果 X < Lower
X' = Upper   如果 X > Upper
X' = X       其他情况
```

这就是缩尾。

它不是删除数据，而是把极端值限制在某个区间内。

Pandas：

```python
lower = df["pe"].quantile(0.05)
upper = df["pe"].quantile(0.95)

df["pe"] = df["pe"].clip(
    lower=lower,
    upper=upper
)
```

不过，这段代码使用的是整个 DataFrame 的分位数。

在我们的量化工程中，今天要采用：

> 按交易日期进行截面缩尾。

### 6.2 为什么按交易日期缩尾？

因为不同市场环境下，因子的分布可能不同。

例如：

```text
2023年：市场整体估值较低

2025年：市场整体估值较高
```

如果用全历史统一分位数处理，可能把不同年份的市场结构混在一起。

因此：

```text
Lower_t = Q_0.01(X_{·,t})
Upper_t = Q_0.99(X_{·,t})
```

然后：

```text
X'_{i,t} = clip(X_{i,t}, Lower_t, Upper_t)
```

这样每个交易日使用自己的截面分布。

今天我们采用 1%～99% 分位数缩尾。

这是一个研究起点，不是金融行业统一标准。后续可以比较 1%～99%、5%～95% 以及不缩尾的效果。

---

## 七、今天的数据清洗流程

现在我们把理论连接到工程。

我们的数据流：

```text
Day23
ml_dataset.parquet
        │
        ▼
检查字段与数据类型
        │
        ▼
检查重复记录
        │
        ▼
检查无穷值
        │
        ▼
保留原始缺失标记
        │
        ▼
按日期截面缩尾
        │
        ▼
按日期中位数填充
        │
        ▼
生成清洗质量报告
        │
        ▼
ml_dataset_cleaned.parquet
```

今天有三个重要设计决定。

**第一：不修改 Label。**

```text
label_return_20d
```

属于监督学习目标。

我们今天只清洗特征，不对未来收益标签进行填充。

**第二：不修改 close。**

收盘价是计算标签的基础数据，不应该当成普通因子随意缩尾或填充。

**第三：不对全部数值列自动清洗。**

我们只处理明确指定的特征字段。

这样可以避免把：

```text
close
volume
label_return_20d
```

错误地当成普通因子处理。

---

## 八、正式工程实践一：实现数据清洗模块

### 8.1 新建 src/data_cleaning.py

**【正式工程代码】**

在已有工程中新增：

`src/data_cleaning.py`

完整代码如下。

```python
import numpy as np
import pandas as pd


def validate_dataset(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    验证量化数据集基础结构。
    """

    required = [
        "symbol",
        "trade_date",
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

    data["symbol"] = (
        data["symbol"]
        .astype("string")
        .str.zfill(6)
    )

    data["trade_date"] = pd.to_datetime(
        data["trade_date"],
        errors="raise",
    )

    if data["symbol"].isna().any():
        raise ValueError("股票代码存在缺失")

    if data["trade_date"].isna().any():
        raise ValueError("交易日期存在缺失")

    duplicates = data.duplicated(
        ["symbol", "trade_date"]
    )

    if duplicates.any():
        raise ValueError(
            "存在重复的股票-日期记录"
        )

    return data


def replace_infinite_values(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """
    将指定特征中的正负无穷值替换为 NaN。
    """

    data = df.copy()

    data[feature_columns] = (
        data[feature_columns]
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
    )

    return data


def add_missing_indicators(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """
    为每个因子增加缺失标记。
    """

    data = df.copy()

    for col in feature_columns:

        data[f"{col}_missing"] = (
            data[col]
            .isna()
            .astype("int8")
        )

    return data


def winsorize_by_date(
    df: pd.DataFrame,
    feature_columns: list[str],
    lower_q: float = 0.01,
    upper_q: float = 0.99,
) -> pd.DataFrame:
    """
    按交易日期进行截面分位数缩尾。
    """

    if not 0 <= lower_q < upper_q <= 1:
        raise ValueError(
            "分位数参数不合法"
        )

    data = df.copy()

    for col in feature_columns:

        grouped = data.groupby(
            "trade_date"
        )[col]

        lower = grouped.transform(
            lambda x: x.quantile(lower_q)
        )

        upper = grouped.transform(
            lambda x: x.quantile(upper_q)
        )

        data[col] = data[col].clip(
            lower=lower,
            upper=upper,
        )

    return data


def fill_missing_by_date(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """
    按交易日期使用截面中位数填充缺失值。

    如果某一天整个截面全部缺失，
    则保留 NaN，不使用未来日期数据。
    """

    data = df.copy()

    for col in feature_columns:

        median = data.groupby(
            "trade_date"
        )[col].transform("median")

        data[col] = data[col].fillna(
            median
        )

    return data


def build_quality_report(
    before: pd.DataFrame,
    after: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """
    对比清洗前后的因子质量。
    """

    records = []

    for col in feature_columns:

        original = before[col]
        cleaned = after[col]

        records.append({
            "feature": col,
            "missing_before": int(
                original.isna().sum()
            ),
            "missing_after": int(
                cleaned.isna().sum()
            ),
            "missing_ratio_before": float(
                original.isna().mean()
            ),
            "missing_ratio_after": float(
                cleaned.isna().mean()
            ),
            "min_before": original.min(),
            "max_before": original.max(),
            "min_after": cleaned.min(),
            "max_after": cleaned.max(),
        })

    return pd.DataFrame(records)


def clean_features(
    df: pd.DataFrame,
    feature_columns: list[str],
    lower_q: float = 0.01,
    upper_q: float = 0.99,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    统一执行量化因子清洗。

    流程：
    1. 基础验证
    2. 数值类型检查
    3. 无穷值处理
    4. 缺失标记
    5. 截面缩尾
    6. 截面中位数填充
    7. 质量报告
    """

    data = validate_dataset(df)

    missing_columns = [
        col
        for col in feature_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"缺少因子字段：{missing_columns}"
        )

    for col in feature_columns:

        data[col] = pd.to_numeric(
            data[col],
            errors="raise",
        )

    data = replace_infinite_values(
        data,
        feature_columns,
    )

    before = data.copy()

    data = add_missing_indicators(
        data,
        feature_columns,
    )

    data = winsorize_by_date(
        data,
        feature_columns,
        lower_q=lower_q,
        upper_q=upper_q,
    )

    data = fill_missing_by_date(
        data,
        feature_columns,
    )

    report = build_quality_report(
        before,
        data,
        feature_columns,
    )

    return data, report
```

---

## 九、逐步理解核心代码

### 9.1 为什么先处理无穷值？

在金融数据中，有时会出现：

```python
np.inf
```

例如：

```text
Ratio = A / B
```

当：

```text
B = 0
```

就可能出现无穷值。

因此：

```python
data.replace(
    [np.inf, -np.inf],
    np.nan,
)
```

将无穷值统一转换成缺失值。

之后再按照缺失值处理规则进行处理。

### 9.2 为什么先生成缺失标记，再填充？

因为一旦填充完成：

```python
data["pe"].isna()
```

可能全部为：

```text
False
```

我们就无法知道哪些数据原来缺失。

所以顺序必须是：

```text
原始数据
   ↓
记录缺失状态
   ↓
缩尾
   ↓
填充
```

这也是为什么代码中先执行：

```python
add_missing_indicators()
```

再执行：

```python
fill_missing_by_date()
```

### 9.3 为什么先缩尾，再填充？

假设某一天的 PE：

```text
[10, 12, 15, 18, 1000, NaN]
```

如果直接用均值填充：

```text
Mean = 211
```

缺失值会被填充成 211。

显然，这可能不合理。

我们今天采用的是：

```text
先缩尾
   ↓
再计算中位数
   ↓
填充缺失值
```

这样能降低极端值对数据分布的影响。

不过，中位数本身对极端值已经比较稳健，因此这里更重要的意义是建立一致、可复现的清洗流程。

---

## 十、正式工程实践二：建立清洗入口

### 10.1 新建 scripts/clean_ml_dataset.py

**【正式工程代码】**

```python
from pathlib import Path

import pandas as pd

from src.data_cleaning import (
    clean_features,
)


DATA_DIR = Path("data/processed")

INPUT_PATH = (
    DATA_DIR / "ml_dataset.parquet"
)

OUTPUT_PATH = (
    DATA_DIR / "ml_dataset_cleaned.parquet"
)

REPORT_PATH = (
    DATA_DIR / "data_cleaning_report.csv"
)


# 明确指定需要清洗的特征
#
# 这里只列出 Day21～22 讨论过的常用因子。
# 实际使用哪些因子，以现有数据字段为准。
FEATURE_COLUMNS = [
    "pe",
    "pb",
    "roe",
    "momentum_5",
    "momentum_20",
    "volatility_20",
    "amount_ratio_20",
]


def main():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"找不到数据文件：{INPUT_PATH}"
        )

    df = pd.read_parquet(
        INPUT_PATH
    )

    print("\n原始数据：")
    print(df.shape)

    # 只使用实际存在的候选特征
    feature_columns = [
        col
        for col in FEATURE_COLUMNS
        if col in df.columns
    ]

    missing_features = [
        col
        for col in FEATURE_COLUMNS
        if col not in df.columns
    ]

    if missing_features:
        print(
            "\n以下候选因子不存在：",
            missing_features,
        )

    if not feature_columns:
        raise ValueError(
            "没有找到可清洗的因子字段"
        )

    print("\n本次清洗因子：")
    print(feature_columns)

    cleaned, report = clean_features(
        df,
        feature_columns=feature_columns,
        lower_q=0.01,
        upper_q=0.99,
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    cleaned.to_parquet(
        OUTPUT_PATH,
        index=False,
    )

    report.to_csv(
        REPORT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n清洗完成：")
    print(cleaned.shape)

    print("\n质量报告：")
    print(report.to_string(index=False))

    print("\n输出文件：")
    print(OUTPUT_PATH)
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
```

### 为什么这里使用特征白名单？

因为：

```python
FEATURE_COLUMNS = [...]
```

明确指定了需要清洗的因子。

这样我们就不会错误处理：

```text
label_return_20d
```

也不会错误处理：

```text
label_end_date
```

更不会把：

```text
close
```

当成普通因子缩尾。

这在量化工程中非常重要。

### 需要注意的一点

这段入口代码会跳过不存在的候选因子，但会在终端打印出来。

这只是为了兼容 Day21～22 可能存在的字段差异，并不代表缺少 PE、PB、ROE 可以被忽略。

如果你的目标特征本来应该包含 PE、PB、ROE，却发现它们不在数据集中，应先检查 Day22 的数据合并流程，而不是继续训练一个缺少这些财务因子的模型。

---

## 十一、运行正式工程

在 VSCode 终端进入：

```bash
cd quant_ml
```

激活你的虚拟环境。

然后执行：

```bash
python -m scripts.clean_ml_dataset
```

运行后，应该生成：

```text
data/processed/ml_dataset_cleaned.parquet
```

以及：

```text
data/processed/data_cleaning_report.csv
```

质量报告可能类似：

| feature | missing_before | missing_after | missing_ratio_before | missing_ratio_after |
|---------|----------------|---------------|----------------------|---------------------|
| pe | 1200 | 0 | 0.08 | 0 |
| pb | 300 | 0 | 0.02 | 0 |
| roe | 900 | 0 | 0.06 | 0 |
| momentum_20 | 500 | 20 | 0.03 | 0.001 |

这些数字只是示例。

实际结果取决于你的 AkShare 数据。

另外，如果某个交易日整个因子截面都缺失，代码会保留 NaN。因此不能保证所有因子清洗后缺失率都为 0。

---

## 十二、自动化测试

今天我们继续保持工程化开发习惯。

### 12.1 新建 tests/test_data_cleaning.py

**【自动化测试】**

```python
import numpy as np
import pandas as pd

from src.data_cleaning import (
    clean_features,
)


def test_missing_indicator():

    df = pd.DataFrame({
        "symbol": [
            "000001",
            "000002",
            "000003",
        ],
        "trade_date": [
            "2025-03-03",
            "2025-03-03",
            "2025-03-03",
        ],
        "pe": [
            10.0,
            np.nan,
            20.0,
        ],
    })

    cleaned, report = clean_features(
        df,
        feature_columns=["pe"],
    )

    assert (
        cleaned["pe_missing"].tolist()
        == [0, 1, 0]
    )

    assert np.isclose(
        cleaned.loc[1, "pe"],
        15.0,
    )


def test_label_unchanged():

    df = pd.DataFrame({
        "symbol": [
            "000001",
            "000002",
            "000003",
        ],
        "trade_date": [
            "2025-03-03",
            "2025-03-03",
            "2025-03-03",
        ],
        "pe": [
            10.0,
            20.0,
            1000.0,
        ],
        "label_return_20d": [
            0.10,
            -0.05,
            np.nan,
        ],
    })

    cleaned, report = clean_features(
        df,
        feature_columns=["pe"],
    )

    pd.testing.assert_series_equal(
        cleaned["label_return_20d"],
        df["label_return_20d"],
    )


def test_infinite_values():

    df = pd.DataFrame({
        "symbol": [
            "000001",
            "000002",
            "000003",
        ],
        "trade_date": [
            "2025-03-03",
            "2025-03-03",
            "2025-03-03",
        ],
        "pe": [
            10.0,
            np.inf,
            20.0,
        ],
    })

    cleaned, report = clean_features(
        df,
        feature_columns=["pe"],
    )

    assert np.isfinite(
        cleaned["pe"]
    ).all()

    assert (
        cleaned["pe_missing"].iloc[1] == 1
    )
```

运行：

```bash
pytest -q
```

如果前面的 Day23 测试也保留在工程中，pytest 会一起执行。

---

## 十三、今天还有一个重要问题：截面清洗是否会造成未来信息泄漏？

我们在 Day23 刚刚学习过：

> 预测某个历史时点时，不能使用那个时点尚未可获得的信息。

现在思考：

```python
df.groupby("trade_date")["pe"].median()
```

这段代码是否安全？

答案是：

**有条件地安全。**

假设我们在 2025 年 3 月 3 日收盘后预测股票。

我们使用：

```text
2025-03-03
```

当天所有已经可获得的 PE。

这在时间上是合理的。

但是，如果某只股票的 PE 实际上来自 2025 年 4 月才披露的数据，那么即使按 3 月 3 日分组，仍然存在未来信息泄漏。

因此：

```text
按日期分组 ≠ 自动保证 PIT 安全
```

这里的 PIT 是 Point-in-Time，即历史时点可得性。

另外，截面统计还依赖股票池的定义。正式回测时，应使用当时可纳入研究范围的股票，而不是事后才知道的幸存股票名单。

我们今天的清洗模块默认 Day22 已经完成基础时间对齐检查，但不会自动修复财务数据的 PIT 问题。

---

## 十四、为什么 Day24 不做标准化？

你可能会想到：

既然已经做了缩尾和缺失值填充，为什么不顺便做 Z-Score？

例如：

```text
Z = (X - μ) / σ
```

原因是：

缩尾、缺失值处理和标准化虽然都属于数据预处理，但它们解决的问题不同。

| 操作 | 主要目的 |
|------|----------|
| 缺失值填充 | 处理缺失观测 |
| 缺失标记 | 保留缺失信息 |
| Winsorize | 限制极端值影响 |
| Z-Score | 调整特征尺度 |
| 行业中性化 | 降低行业暴露 |
| 时间序列切分 | 建立可靠的样本外评价 |

今天先把缺失值和异常值处理清楚。

Day25 再学习标准化。

但这里提前说明一个重要工程原则：

> 凡是需要从历史样本中学习参数的预处理方法，都必须注意训练集与验证集的边界。

例如，全历史均值、全历史标准差不能直接用于历史样本外评价。

我们今天采用的同日截面中位数和分位数，是按预测日期计算的截面变换；其有效性依赖当时数据可得性和股票池定义。

Day26 划分训练、验证、测试集后，我们还会检查哪些预处理步骤需要改成仅在训练集拟合。

---

## 十五、教学实验一：观察缩尾前后的因子分布

**【教学实验】**

这部分代码不需要进入正式工程。

```python
import pandas as pd
import matplotlib.pyplot as plt


before = pd.read_parquet(
    "data/processed/ml_dataset.parquet"
)

after = pd.read_parquet(
    "data/processed/ml_dataset_cleaned.parquet"
)

feature = "pe"

before_values = before[
    feature
].dropna()

after_values = after[
    feature
].dropna()

plt.figure(figsize=(10, 6))

plt.hist(
    before_values,
    bins=80,
    alpha=0.5,
    label="Before",
)

plt.hist(
    after_values,
    bins=80,
    alpha=0.5,
    label="After",
)

plt.title("PE Distribution")

plt.xlabel("PE")

plt.ylabel("Frequency")

plt.legend()

plt.show()
```

观察：

1. 缩尾后是否减少了极端值的影响？
2. 因子分布是否更集中？
3. 为什么缩尾不会让因子自动服从正态分布？

注意：如果 PE 存在极端大值，直方图的横轴可能被拉得很长。可以额外限制绘图区间来观察主体分布，但不要把图表显示范围误认为实际数据清洗结果。

---

## 十六、教学实验二：比较均值与中位数

**【教学实验】**

```python
import pandas as pd


values = pd.Series([
    10,
    12,
    15,
    18,
    1000,
])

print(
    "Mean:",
    values.mean(),
)

print(
    "Median:",
    values.median(),
)
```

输出：

```text
Mean: 211.0

Median: 15.0
```

这说明：

均值对极端值敏感，而中位数通常更稳健。

因此，在金融因子缺失值处理中，中位数经常是一个值得尝试的基线方法。

---

## 十七、教学实验三：观察因子缺失率

**【教学实验】**

```python
import pandas as pd


df = pd.read_parquet(
    "data/processed/ml_dataset.parquet"
)

feature_columns = [
    "pe",
    "pb",
    "roe",
    "momentum_20",
]

feature_columns = [
    col
    for col in feature_columns
    if col in df.columns
]

missing_ratio = (
    df[feature_columns]
    .isna()
    .mean()
    .sort_values(
        ascending=False
    )
)

print(missing_ratio)
```

重点观察：

- 哪个因子缺失最多？
- PE 的缺失是否明显高于 PB？
- Momentum20 的缺失是否集中在上市初期？
- ROE 的缺失是否与财报披露时间有关？

这些问题比简单地把 NaN 填掉更重要。

---

## 十八、今日练习题

### 练习一：理论题

1. 为什么不能直接对整个量化数据集使用 `dropna()`？
2. 为什么 PE 缺失可能具有经济含义？
3. Winsorization 和删除异常值有什么区别？
4. 为什么按日期截面中位数填充通常比全历史中位数填充更符合历史回测的时间要求？
5. 为什么我们今天不对 `label_return_20d` 进行缺失值填充？

### 练习二：编程题

**题目1：实现 5%～95% 截面缩尾**

使用今天的：

```python
winsorize_by_date()
```

将参数修改为：

```python
lower_q = 0.05
upper_q = 0.95
```

比较与 1%～99% 缩尾的区别。

**题目2：计算清洗前后的缺失率**

要求：

- 分别读取原始数据和清洗后数据。
- 统计 PE、PB、ROE 的缺失率。
- 输出对比表格。

**题目3：统计每个交易日的有效因子数量**

要求：

- 按 `trade_date` 分组。
- 统计每天 PE 非缺失的股票数量。
- 输出有效股票数量最少的 5 个日期。

---

## 十九、练习参考答案

### 理论题答案

**第1题：**

因为不同因子的缺失原因不同。直接删除所有存在缺失值的样本，可能导致大量样本丢失，并产生样本选择偏差。

**第2题：**

因为亏损公司可能没有通常意义上的正市盈率，部分数据源会将其表示为缺失。

**第3题：**

删除异常值会移除整条记录；缩尾会保留记录，但把超出阈值的数值限制在阈值范围内。

**第4题：**

全历史中位数可能包含预测时点之后的数据；按日期截面填充只使用对应日期的数据，但仍需保证数据本身在该时点可获得。

**第5题：**

因为 Label 是监督学习的真实目标。未来收益未知时，不应该人为制造一个收益值作为训练答案。

### 编程题答案

**题目1**

```python
from src.data_cleaning import (
    winsorize_by_date,
)

result = winsorize_by_date(
    df,
    feature_columns=["pe"],
    lower_q=0.05,
    upper_q=0.95,
)

print(
    result["pe"].describe()
)
```

**题目2**

```python
import pandas as pd


before = pd.read_parquet(
    "data/processed/ml_dataset.parquet"
)

after = pd.read_parquet(
    "data/processed/ml_dataset_cleaned.parquet"
)

columns = [
    "pe",
    "pb",
    "roe",
]

columns = [
    col
    for col in columns
    if col in before.columns
    and col in after.columns
]

report = pd.DataFrame({
    "before": before[
        columns
    ].isna().mean(),

    "after": after[
        columns
    ].isna().mean(),
})

print(report)
```

**题目3**

```python
import pandas as pd


df = pd.read_parquet(
    "data/processed/ml_dataset.parquet"
)

daily_count = (
    df.groupby("trade_date")["pe"]
    .count()
)

print(
    daily_count.nsmallest(5)
)
```

---

## 二十、Day24 工程验收

今天结束前，我们检查以下内容。

| 验收项目 | 要求 |
|----------|------|
| `src/data_cleaning.py` | 实现完整清洗流程 |
| `scripts/clean_ml_dataset.py` | 能够运行 |
| `ml_dataset_cleaned.parquet` | 成功生成 |
| `data_cleaning_report.csv` | 成功生成 |
| 缺失标记 | 正确保留原始缺失信息 |
| 截面缩尾 | 按交易日期处理 |
| 缺失值填充 | 按日期中位数填充 |
| Label | 保持不变 |
| 原始数据 | 保持不变 |
| 自动化测试 | 全部通过 |

如果以上要求满足，Day24 的工程任务就完成了。

---

## 二十一、Day24 总结

今天我们学习了量化机器学习中非常重要的一部分：

**Data Cleaning（数据清洗）**

核心内容包括：

```text
Missing Value Handling
```

缺失值处理。

```text
Winsorization
```

极端值缩尾。

```text
Cross-Sectional Processing
```

截面数据处理。

以及：

```text
Point-in-Time Awareness
```

历史时点可得性意识。

我们还建立了正式工程模块：

`src/data_cleaning.py`

它会在后续模型训练中持续使用。

现在，整个工程已经发展为：

```text
真实 A 股数据
     │
     ▼
Day21：数据获取
     │
     ▼
Day22：特征工程
     │
     ▼
Day23：标签工程
     │
     ▼
Day24：数据清洗
     │
     ▼
ml_dataset_cleaned.parquet
     │
     ▼
Day25：特征标准化
     │
     ▼
Day26：时间序列切分
     │
     ▼
Day27：机器学习模型
```

---

## 今天最重要的一句话

> 量化数据清洗的目的，不是让数据看起来完美，而是让模型尽可能准确地学习真实市场规律。

一个看起来干净、没有任何缺失值的数据集，不一定比存在合理缺失值的数据集更好。

因为在金融市场中，缺失、异常和极端波动本身，也可能包含重要信息。

下一课 Day25，我们将正式学习 Z-Score 标准化、Robust Scaling、截面标准化，以及为什么线性回归、神经网络和树模型对特征尺度有不同的要求。

---

## Day24 小结

今天我们完成了量化机器学习的数据清洗：

1. 理解金融缺失值可能具有经济含义（如亏损导致 PE 缺失）
2. 掌握四种缺失处理：删除、均值、中位数、截面中位数
3. 增加缺失标记，保留“原本是否缺失”的信息
4. 用 Winsorization 限制极端值，而非简单删除样本
5. 实现按交易日的截面缩尾与截面中位数填充
6. 建立 `data_cleaning.py`、清洗入口与自动化测试
7. 输出 `ml_dataset_cleaned.parquet` 与质量报告，且不覆盖原始数据

Day24 最重要的一句话：

**量化数据清洗不是让数据看起来完美，而是让模型尽可能准确地学习真实市场规律。**

下一课：**Day25 — 特征标准化：Z-Score、Robust Scaling 与截面标准化**
