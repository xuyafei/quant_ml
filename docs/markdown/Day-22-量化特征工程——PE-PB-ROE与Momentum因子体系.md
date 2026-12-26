# Day 22：量化特征工程——PE、PB、ROE 与 Momentum 因子体系

## 第二阶段：AI Quant Model（Day21～Day35）

今天我们继续第二阶段的学习。

Day21，我们已经完成了量化机器学习工程的第一步：获取真实 A 股数据，完成基础数据清洗，并构建了初步的因子数据集。

与最初的课程设计相比，我们还有一个进展：Day21 已经获取了真实财务因子，因此今天不再使用模拟财务数据，也不再重复下载已有数据。

今天我们要做的是：

> 理解因子的经济含义，检查真实因子数据的质量与时间属性，并将其整理成可以用于机器学习的标准特征数据集。

这也是传统量化研究与机器学习量化研究之间非常重要的一步。

---

## 一、今日学习目标

预计学习时间：60～90 分钟。

| 模块 | 学习内容 | 实践目标 |
|------|----------|----------|
| 理论1 | Feature 与 Factor | 理解机器学习特征与量化因子的关系 |
| 理论2 | 估值因子 | PE、PB |
| 理论3 | 质量因子 | ROE |
| 理论4 | 动量因子 | Momentum |
| 理论5 | 因子的时间属性 | 理解 Look-Ahead Bias 与 Point-in-Time |
| 实践1 | 检查 Day21 真实数据 | 数据结构、类型、时间范围 |
| 实践2 | 因子数据整合 | 构建标准特征表 |
| 实践3 | 因子质量分析 | 缺失值、异常值、分布 |
| 实践4 | 因子时间检查 | 验证历史可得性 |
| 实践5 | 保存 ML Dataset | 输出 `ml_features.parquet` |
| 作业 | 4 道理论题、3 道编程题 | 附参考答案 |

今天的重点不是训练模型。

而是理解：

> 一份可以被 Pandas 读取的数据，不一定是一份可以用于量化机器学习训练的数据。

---

# 第一部分：量化因子与机器学习特征

## 二、Feature 和 Factor 是一回事吗？

在机器学习中，Feature 是模型的输入变量。

例如：

```python
features = {
    "pe": 12.5,
    "pb": 1.8,
    "roe": 0.16,
    "momentum_20": 0.08,
}
```

这些都是 Feature。

而在量化投资中，Factor 通常是具有一定经济含义、用于描述证券特征，或者用于解释与预测收益和风险的变量。

例如：

| 因子 | 类型 | 经济含义 |
|------|------|----------|
| PE | 估值因子 | 股价相对于盈利的估值 |
| PB | 估值因子 | 股价相对于净资产的估值 |
| ROE | 质量因子 | 企业利用股东权益创造利润的能力 |
| Momentum | 动量因子 | 过去一段时间的价格变化 |
| Volatility | 风险因子 | 股票收益率的波动程度 |
| Turnover | 流动性相关因子 | 股票交易活跃程度 |

可以这样理解：

> 因子可以成为机器学习特征，但机器学习特征不一定具有明确的投资因子含义。

例如：

```python
feature = pe * roe
```

这是一个可以输入模型的特征。

但它是否具有稳定的预测能力，需要通过历史数据检验。

---

## 三、为什么机器学习仍然需要因子工程？

前面我们已经学习：

```text
ŷ = f(X; θ)
```

其中：

- `X`：模型输入
- `θ`：模型参数
- `ŷ`：模型预测结果

对于量化模型：

```text
r̂_{i,t+20} = f(X_{i,t}; θ)
```

其中：

```text
X_{i,t} = [PE_{i,t}, PB_{i,t}, ROE_{i,t}, Momentum_{i,t}, Volatility_{i,t}]^T
```

机器学习模型可以学习因子之间的非线性关系，但前提是我们向模型提供了合理的信息。

例如：

```text
原始行情、财务报表
         ↓
     Feature Engineering
         ↓
 PE / PB / ROE / Momentum
         ↓
       ML Model
         ↓
     Expected Return
         ↓
       Ranking
         ↓
        Top-K
```

模型可以学习：

- 低 PE 是否具有预测价值。
- 高 ROE 是否具有预测价值。
- Momentum 是否存在延续效应。
- 高 ROE 与低 PE 的组合是否更有效。
- 不同市场环境下因子的作用是否变化。

但机器学习不会自动保证这些关系真实、稳定或者具有可交易性。

---

# 第二部分：四个核心因子

## 四、PE：市盈率

市盈率：

```text
PE = Price / EPS
```

也可以表示为：

```text
PE = MarketCap / NetProfit
```

需要注意，实际计算必须保持股本、盈利归属及报告期间等口径一致。

例如：

```text
股票价格：20 元
每股收益：2 元
```

那么：

```text
PE = 10
```

PE 可以粗略理解为：

投资者愿意为企业每单位盈利支付多少价格。

例如：

```text
股票A：PE = 10
股票B：PE = 40
```

A 的估值倍数低于 B。

但这不代表 A 的未来收益一定高于 B。

因为两家公司可能存在：

- 不同的盈利增长速度。
- 不同的行业特点。
- 不同的资本结构。
- 不同的经营风险。
- 不同的盈利质量。

因此：

> 低 PE 是一个值得研究的价值特征，而不是必然有效的选股规则。

### PE 的数据问题

如果企业亏损：

```text
NetProfit < 0
```

PE 可能为负。

如果企业盈利接近零，PE 还可能出现非常大的数值。

例如：

```text
5
10
20
50
5000
```

其中 5000 可能是有效的极端估值，也可能来自异常的盈利分母。

因此在机器学习中，需要检查：

```text
PE < 0

PE = 0

PE 极大值

PE 缺失值
```

后续我们会学习如何处理这些情况。

---

## 五、PB：市净率

市净率：

```text
PB = Price / BookValuePerShare
```

例如：

```text
股票价格：12 元
每股净资产：6 元
```

那么：

```text
PB = 2
```

PB 描述股票价格相对于账面净资产的估值水平。

它在银行、保险以及部分资产密集型行业的分析中较为常见。

但对于一些轻资产企业：

```text
软件
互联网
部分科技企业
```

账面净资产可能无法充分反映企业的经济价值。

所以：

> 同一个 PB 数值，在不同行业可能具有不同的经济含义。

这也是后面进行行业中性化的重要原因。

---

## 六、ROE：净资产收益率

ROE：

```text
ROE = NetProfit / AverageEquity
```

例如：

```text
净利润：10 亿元
平均股东权益：50 亿元
```

那么：

```text
ROE = 20%
```

ROE 反映企业利用股东权益创造利润的能力。

通常情况下，较高且可持续的 ROE 可能体现较强的盈利能力。

但不能简单认为：

```text
ROE 越高
股票越值得买
```

因为高 ROE 可能来自：

- 较高的利润率。
- 较高的资产周转率。
- 较高的财务杠杆。
- 一次性收益。
- 股东权益规模较小。

因此，后面我们还会引入：

```text
ROA
Debt Ratio
Gross Margin
Operating Cash Flow
```

辅助分析企业质量。

---

## 七、Momentum：动量因子

Momentum 是我们 Day21 已经实现的因子。

20 日动量：

```text
Momentum_20(t) = P_t / P_{t-20} - 1
```

例如：

```text
20 个交易日前：10 元
今天：11 元
```

那么：

```text
Momentum_20 = 10%
```

它描述过去 20 个交易日的价格变化。

与 PE、PB、ROE 不同，Momentum 主要依赖历史行情数据。

因此：

| 因子 | 主要数据来源 | 更新特点 |
|------|--------------|----------|
| PE | 价格与盈利数据 | 价格变化及盈利信息更新时变化 |
| PB | 价格与净资产数据 | 价格变化及净资产信息更新时变化 |
| ROE | 财务报表 | 随财务信息披露更新 |
| Momentum | 历史行情 | 可以每日更新 |

这意味着：

> 不同因子的时间属性并不相同。

---

# 第三部分：因子的时间属性

## 八、什么是 Look-Ahead Bias？

假设一家上市公司：

财务报告期：

```text
2024-12-31
```

年报实际披露：

```text
2025-04-20
```

其中：

```text
ROE = 18%
```

那么在：

```text
2025-01-10
```

我们能不能使用这个 ROE？

答案是：

**不能。**

因为这份年报当时尚未披露。

如果我们把 2024 年年报中的 ROE 填入 2025 年 1 月的历史数据，就发生了未来信息泄漏。

这种问题非常危险。

因为模型可能在回测中表现得非常优秀，但实际上利用了当时无法获得的信息。

---

## 九、三个重要的日期

处理财务数据时，需要区分：

| 字段 | 含义 |
|------|------|
| `report_date` | 财务报告所属期间 |
| `publish_date` | 财务信息公开披露日期 |
| `trade_date` | 模型生成信号的交易日期 |

例如：

```text
report_date：
2024-12-31

publish_date：
2025-04-20

trade_date：
2025-04-21
```

在时间顺序上，这种使用方式可能是合理的。

但如果：

```text
report_date：
2024-12-31

publish_date：
2025-04-20

trade_date：
2025-03-01
```

那么不能使用这份财务数据。

还要注意，真实工程中仅有披露日期仍然不一定足够。

因为公告可能在：

```text
盘前
盘中
盘后
```

发布。

因此需要结合实际信号生成时间。

我们后续默认：

> 每日收盘后生成信号，下一交易日才执行交易。

对于没有精确披露时间的财务数据，可以采用更加保守的生效规则。

---

## 十、什么是 Point-in-Time？

Point-in-Time，简称 PIT。

它的核心思想是：

> 重建历史上某个时点真实能够获得的信息。

例如，我们要模拟：

```text
2025-03-01
```

的选股决策。

就只能使用当时已经公开的信息。

不能使用：

```text
2025-04-20
```

才公布的财务数据。

此外，还有一个更隐蔽的问题：

**财务数据修订**

假设：

```text
2025-04-20
首次披露 ROE = 15%
```

后来：

```text
2025-08-10
修订 ROE = 12%
```

如果历史数据库只保留最终修订后的 12%，那么我们在回测 2025 年 5 月时使用 12%，仍然不符合当时的信息状态。

因此严格的 PIT 数据还需要考虑：

```text
首次披露时间
修订时间
数据版本
```

这也是为什么机构量化研究非常重视数据供应商的历史数据口径。

---

# 第四部分：基于 Day21 真实数据的工程实践

## 十一、今天的工程目标

我们已经有了 Day21 下载的真实数据。

所以今天不再创建模拟财务数据，而是直接读取已有文件。

目标：

```text
Day21 真实数据
       ↓
检查字段
       ↓
检查日期
       ↓
识别行情特征
       ↓
识别财务因子
       ↓
检查时间可得性
       ↓
因子质量分析
       ↓
生成标准特征表
       ↓
ml_features.parquet
```

这里有一个重要原则：

> 不凭空假设 Day21 的文件已经具有严格 PIT 属性。

因此我们将数据处理分成两种情况。

### 情况 A：已有完整的日频因子表

例如：

```text
symbol
trade_date
pe
pb
roe
momentum_20
```

这种情况下，不需要重新合并数据。

但必须检查这些因子的历史时间口径。

### 情况 B：行情与财务数据分开保存

例如：

行情：

```text
symbol
trade_date
close
momentum_20
```

财务：

```text
symbol
report_date
publish_date
roe
```

这种情况下，需要按照真实可用日期进行 PIT 合并。

下面我们先完成通用的数据检查和质量分析，再处理合并问题。

---

## 十二、工程目录

建议沿用 Day21 的工程：

```text
quant_ml/
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── features.parquet
│       └── ml_features.parquet
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── features.py
│   └── financial_features.py
│
├── inspect_data.py
├── build_ml_features.py
└── requirements.txt
```

今天新增：

`src/financial_features.py`

用于处理财务因子的时间对齐。

新增：

`build_ml_features.py`

用于生成标准机器学习特征表。

---

## 十三、实践一：检查 Day21 数据

创建：

`inspect_data.py`

完整代码：

```python
from pathlib import Path

import pandas as pd


DATA_DIR = Path("data/processed")


def inspect_dataframe(
    df: pd.DataFrame,
    name: str,
):

    print("=" * 60)
    print(f"Dataset: {name}")
    print("=" * 60)

    print("\nShape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nDtypes:")
    print(df.dtypes)

    print("\nHead:")
    print(df.head())

    print("\nMissing Values:")
    print(df.isna().sum())

    print("\nNumeric Statistics:")
    print(
        df.describe(
            include="number"
        )
    )

    if "trade_date" in df.columns:

        dates = pd.to_datetime(
            df["trade_date"],
            errors="coerce",
        )

        print("\nDate Range:")
        print(dates.min())
        print(dates.max())

    if "symbol" in df.columns:

        print("\nStock Count:")
        print(df["symbol"].nunique())


def main():

    files = sorted(
        DATA_DIR.glob("*.parquet")
    )

    if not files:

        raise FileNotFoundError(
            "没有找到 Parquet 数据，请检查 Day21 输出"
        )

    for file in files:

        df = pd.read_parquet(file)

        inspect_dataframe(
            df,
            file.name,
        )


if __name__ == "__main__":
    main()
```

运行：

```bash
python inspect_data.py
```

这个程序会告诉我们：

```text
数据有多少行？

包含多少只股票？

有哪些字段？

日期范围是什么？

缺失值有多少？

财务因子是否已经存在？
```

这是今天第一个重要的工程习惯：

> 先检查真实数据，再编写数据处理逻辑。

---

## 十四、实践二：统一因子字段

真实数据可能使用不同字段名。

例如：

```text
股票代码
日期
市盈率
市净率
净资产收益率
```

也可能使用：

```text
symbol
trade_date
pe
pb
roe
```

为了方便后续机器学习，我们统一字段命名。

创建：

`src/financial_features.py`

```python
import pandas as pd


COLUMN_MAP = {
    "股票代码": "symbol",
    "代码": "symbol",

    "日期": "trade_date",
    "交易日期": "trade_date",

    "市盈率": "pe",
    "市盈率-动态": "pe",

    "市净率": "pb",

    "净资产收益率": "roe",
    "净资产收益率(%)": "roe",

    "20日动量": "momentum_20",
    "20日波动率": "volatility_20",
}


def normalize_columns(
    df: pd.DataFrame,
) -> pd.DataFrame:

    df = df.copy()

    df = df.rename(
        columns=COLUMN_MAP
    )

    if df.columns.duplicated().any():
        raise ValueError(
            "字段标准化后存在重复列，请检查原始字段"
        )

    if "symbol" in df.columns:

        df["symbol"] = (
            df["symbol"]
            .astype("string")
            .str.zfill(6)
        )

    if "trade_date" in df.columns:

        df["trade_date"] = pd.to_datetime(
            df["trade_date"]
        )

    return df
```

这里有一个需要特别注意的问题：

不同数据源中的 PE 可能是：

```text
静态市盈率
动态市盈率
滚动市盈率 TTM
```

它们不是完全相同的指标。

所以统一字段名称只解决程序接口问题，不能消除财务指标的口径差异。

正式工程建议保留：

```text
pe_ttm
pe_static
pe_dynamic
```

等明确字段名，而不是全部简单合并为 `pe`。

同样，ROE 也可能是：

```text
年度 ROE
季度 ROE
ROE_TTM
加权平均 ROE
```

---

## 十五、实践三：检查因子质量

继续在 `financial_features.py` 中增加：

```python
import numpy as np


def factor_quality_report(
    df: pd.DataFrame,
    factor_columns: list[str],
) -> pd.DataFrame:

    rows = []

    for col in factor_columns:

        if col not in df.columns:
            continue

        series = pd.to_numeric(
            df[col],
            errors="coerce",
        )

        valid = series.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        rows.append({
            "factor": col,
            "count": valid.count(),
            "missing": valid.isna().sum(),
            "missing_ratio": valid.isna().mean(),
            "mean": valid.mean(),
            "std": valid.std(),
            "min": valid.min(),
            "p01": valid.quantile(0.01),
            "median": valid.median(),
            "p99": valid.quantile(0.99),
            "max": valid.max(),
        })

    return pd.DataFrame(rows)
```

这段代码用于回答：

```text
PE 缺失多少？

PB 缺失多少？

ROE 缺失多少？

Momentum 有没有异常值？

哪些因子存在极端分布？
```

例如：

```python
factor_columns = [
    "pe",
    "pb",
    "roe",
    "momentum_20",
    "volatility_20",
]
```

调用：

```python
report = factor_quality_report(
    df,
    factor_columns,
)

print(report)
```

注意：

> 发现异常值，不代表应该立即删除。

我们今天先观察数据。

Day24 会系统学习异常值处理和 Winsorize。

---

## 十六、实践四：财务因子的 PIT 合并

如果 Day21 的财务因子已经是经过验证的历史日频数据，可以跳过这一步。

如果财务数据仍然是：

```text
symbol
report_date
publish_date
roe
```

这样的披露记录，就需要按照信息可用时间合并。

假设我们有：

`financial_df`

其中：

```text
symbol
report_date
publish_date
roe
```

以及：

`price_df`

其中：

```text
symbol
trade_date
close
momentum_20
```

我们需要实现：

> 每个交易日，只匹配该股票在当时已经可用的最新财务记录。

在 `financial_features.py` 中增加：

```python
def merge_pit_financial(
    price_df: pd.DataFrame,
    financial_df: pd.DataFrame,
    trading_calendar: pd.DatetimeIndex,
) -> pd.DataFrame:

    price = price_df.copy()
    financial = financial_df.copy()

    price["symbol"] = (
        price["symbol"]
        .astype("string")
        .str.zfill(6)
    )

    financial["symbol"] = (
        financial["symbol"]
        .astype("string")
        .str.zfill(6)
    )

    price["trade_date"] = pd.to_datetime(
        price["trade_date"]
    )

    financial["report_date"] = pd.to_datetime(
        financial["report_date"]
    )

    financial["publish_date"] = pd.to_datetime(
        financial["publish_date"]
    )

    invalid = (
        financial["publish_date"]
        < financial["report_date"]
    )

    if invalid.any():
        raise ValueError(
            "存在披露日期早于报告期的财务记录"
        )

    calendar = pd.DatetimeIndex(
        trading_calendar
    ).dropna().unique().sort_values()

    if calendar.empty:
        raise ValueError(
            "交易日历不能为空"
        )

    # 保守规则：披露日期之后的第一个交易日生效
    positions = calendar.searchsorted(
        financial["publish_date"],
        side="right",
    )

    valid = positions < len(calendar)

    financial = financial.loc[valid].copy()

    financial["available_date"] = (
        calendar[
            positions[valid]
        ].to_numpy()
    )

    # 对同一股票同一生效日的多条记录，
    # 不能任意保留一条，应先确认报告期、
    # 修订版本和数据口径。
    duplicate_keys = financial.duplicated(
        ["symbol", "available_date"]
    )

    if duplicate_keys.any():
        raise ValueError(
            "同一股票同一生效日存在多条财务记录，"
            "请先处理财务版本与报告期"
        )

    price = price.sort_values(
        ["trade_date", "symbol"]
    )

    financial = financial.sort_values(
        ["available_date", "symbol"]
    )

    result = pd.merge_asof(
        price,
        financial,
        left_on="trade_date",
        right_on="available_date",
        by="symbol",
        direction="backward",
    )

    matched = result["available_date"].notna()

    if not (
        result.loc[matched, "available_date"]
        <= result.loc[matched, "trade_date"]
    ).all():
        raise ValueError(
            "检测到未来信息泄漏"
        )

    return result.sort_values(
        ["symbol", "trade_date"]
    ).reset_index(drop=True)
```

这里最重要的是：

```python
direction="backward"
```

它确保匹配的是：

当前交易日之前已经生效的财务数据。

不过，这个函数还有一个前提：

传入的 `trading_calendar` 必须是完整、可靠的市场交易日历。

不能简单使用某只股票自己的交易日期，否则停牌可能影响生效日期的判断。

此外，PIT 合并并不能自动修复原始数据中的财务修订问题。

---

## 十七、实践五：构建标准机器学习特征表

今天最终要生成：

`data/processed/ml_features.parquet`

我们先针对 Day21 已经存在完整日频因子表的情况，编写主程序。

创建：

`build_ml_features.py`

完整代码：

```python
from pathlib import Path

import pandas as pd

from src.financial_features import (
    normalize_columns,
    factor_quality_report,
)


INPUT_PATH = Path(
    "data/processed/features.parquet"
)

OUTPUT_PATH = Path(
    "data/processed/ml_features.parquet"
)

REPORT_PATH = Path(
    "data/processed/factor_quality.csv"
)


def main():

    if not INPUT_PATH.exists():

        raise FileNotFoundError(
            f"找不到 Day21 数据：{INPUT_PATH}"
        )

    df = pd.read_parquet(
        INPUT_PATH
    )

    df = normalize_columns(df)

    required_columns = [
        "symbol",
        "trade_date",
    ]

    for col in required_columns:

        if col not in df.columns:

            raise ValueError(
                f"缺少必要字段：{col}"
            )

    df = df.sort_values(
        ["symbol", "trade_date"]
    ).reset_index(drop=True)

    duplicates = df.duplicated(
        ["symbol", "trade_date"]
    )

    if duplicates.any():

        raise ValueError(
            "存在重复的股票-交易日记录"
        )

    factor_columns = [
        "pe",
        "pb",
        "roe",
        "momentum_5",
        "momentum_20",
        "volatility_20",
        "amount_ratio_20",
    ]

    available_factors = [
        col
        for col in factor_columns
        if col in df.columns
    ]

    print("\n可用因子：")
    print(available_factors)

    if not available_factors:

        raise ValueError(
            "没有找到可用的因子字段"
        )

    print("\n因子质量报告：")

    report = factor_quality_report(
        df,
        available_factors,
    )

    print(report)

    # 保存质量报告
    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report.to_csv(
        REPORT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    # 保留全部原始字段，方便后续追溯
    dataset = df.copy()

    # 不在此处用未来数据计算标准化参数
    # 不在此处构建未来收益标签
    # 不在此处随意删除所有缺失行

    dataset.to_parquet(
        OUTPUT_PATH,
        index=False,
    )

    print("\n最终数据：")
    print(dataset.head())

    print("\nShape:")
    print(dataset.shape)

    print("\n股票数量:")
    print(dataset["symbol"].nunique())

    print("\n日期范围:")
    print(dataset["trade_date"].min())
    print(dataset["trade_date"].max())

    print("\n已保存：")
    print(OUTPUT_PATH)
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
```

运行：

```bash
python build_ml_features.py
```

生成：

```text
data/processed/ml_features.parquet

data/processed/factor_quality.csv
```

注意：这个主程序只适用于 Day21 已经生成日频因子表的情况。

如果你的财务数据是单独的披露记录，应该先使用上一节的 PIT 合并函数，生成日频因子表后再执行质量分析。

另外，这个程序目前只检查数据结构和质量，不会自动证明已有财务因子不存在未来泄漏。正式进入模型训练前，还需要根据实际数据源完成时间可得性审计。

---

# 第五部分：因子质量与时间检查

## 十八、为什么不能直接删除所有缺失值？

例如：

```python
df = df.dropna()
```

看起来非常简单。

但在量化研究中，这可能造成严重的问题。

假设：

```text
股票A：财务数据完整

股票B：财务数据缺失

股票C：财务数据缺失
```

直接删除缺失值后：

只剩股票 A

这可能让训练样本偏向信息披露更完整、上市时间更长或数据覆盖更好的公司。

因此我们需要区分：

```text
正常缺失
数据源缺失
财务尚未披露
指标不适用
异常数据
```

不同缺失原因应该采用不同处理方式。

---

## 十九、为什么不立即做标准化？

假设：

```text
PE：

5
10
20
100
```

我们可以计算：

```text
Z = (X - μ) / σ
```

但问题是：

均值和标准差来自哪里？

如果我们使用 2020～2025 年的全部数据计算均值，再标准化 2020 年的训练样本，就可能使用未来的数据分布信息。

因此后面我们会区分：

### 时间序列标准化

只使用训练集拟合标准化参数，再应用于验证集和测试集。

### 截面标准化

在某个交易日，对当时股票池内的因子进行标准化。

例如：

```text
2025-03-31

股票A PE=10
股票B PE=20
股票C PE=30
```

只使用当天可获得的数据计算截面统计量。

这两种方法的目的和适用场景不同。

Day24～26 会进一步展开。

---

# 第六部分：今日实验

## 二十、实验一：查看因子分布

读取：

```python
import pandas as pd

df = pd.read_parquet(
    "data/processed/ml_features.parquet"
)
```

输出：

```python
print(
    df[
        ["pe", "pb", "roe", "momentum_20"]
    ].describe()
)
```

观察：

```text
PE 是否存在极端值？

PB 是否存在负值？

ROE 是否存在异常值？

Momentum 是否存在极端收益？
```

如果字段名称不同，使用实际字段名。

---

## 二十一、实验二：检查股票池覆盖情况

```python
coverage = (
    df.groupby("trade_date")["symbol"]
    .nunique()
)

print(coverage.describe())
```

这可以帮助我们观察：

```text
每天有多少只股票？

股票数量是否突然下降？

是否存在大规模数据缺失？
```

但股票数量变化并不一定代表数据错误。

也可能来自：

```text
上市
退市
停牌
股票池规则变化
```

需要结合具体情况分析。

---

## 二十二、实验三：检查财务因子的时间可得性

如果数据包含：

```text
trade_date
publish_date
```

可以检查：

```python
df["trade_date"] = pd.to_datetime(
    df["trade_date"]
)

df["publish_date"] = pd.to_datetime(
    df["publish_date"]
)

invalid = df[
    df["publish_date"] > df["trade_date"]
]

print(
    "披露日期晚于交易日期的记录：",
    len(invalid)
)
```

如果结果大于零，就说明这些记录存在明显的时间问题。

但即使结果为零，也不能完全证明没有未来泄漏。

还需要考虑：

- 披露具体时间。
- 数据修订版本。
- 历史财务口径。
- 交易信号生成时间。

---

# 第七部分：今日作业

## 二十三、理论题

**题1：** 为什么机器学习模型仍然需要因子工程？

**题2：** PE、PB、ROE、Momentum 分别属于什么类型的因子？

**题3：** 为什么财务报告期不能直接作为因子的生效日期？

**题4：** 为什么使用全历史均值进行 Z-Score 可能造成未来信息泄漏？

---

## 二十四、编程题

**题1：** 统计每个因子的缺失率

要求输出：

```text
factor
missing_count
missing_ratio
```

**题2：** 计算每个交易日 PE 的截面排名

要求：

- 按交易日期分组。
- PE 越低，排名分数越高。
- 保留原始 PE。
- 新增 `pe_rank_pct`。

**题3：** 检查因子数据中的重复记录

要求：

- 按 `symbol` 和 `trade_date` 检查。
- 输出重复数量。
- 如果存在重复，打印对应记录。

---

# 第八部分：作业参考答案

## 二十五、理论题答案

### 第1题

机器学习模型只能从输入数据中学习。因子工程能够把原始行情和财务数据转换为具有经济含义、适合建模的特征。

### 第2题

PE、PB 属于估值因子；ROE 属于质量因子；Momentum 属于动量因子。

### 第3题

财务报告期只是会计期间，不代表信息已经公开。必须根据披露时间和实际信号生成时间判断数据是否可用。

### 第4题

如果标准化参数使用了未来时期的数据分布，那么历史训练样本就间接使用了未来信息，导致数据泄漏。

---

## 二十六、编程题答案

### 第1题：缺失率统计

```python
factor_columns = [
    "pe",
    "pb",
    "roe",
    "momentum_20",
]

report = pd.DataFrame({
    "factor": factor_columns,
    "missing_count": [
        df[col].isna().sum()
        for col in factor_columns
    ],
    "missing_ratio": [
        df[col].isna().mean()
        for col in factor_columns
    ],
})

print(report)
```

### 第2题：PE 截面排名

```python
df["pe_rank_pct"] = (
    df.groupby("trade_date")["pe"]
    .rank(
        pct=True,
        ascending=False,
    )
)
```

这里：

```text
PE 越低
排名分数越高
```

但实际使用前，仍应处理负 PE、零 PE 和异常估值。

### 第3题：重复记录检查

```python
duplicates = df.duplicated(
    ["symbol", "trade_date"],
    keep=False,
)

print(
    "重复记录数量：",
    duplicates.sum()
)

print(
    df.loc[
        duplicates
    ].sort_values(
        ["symbol", "trade_date"]
    )
)
```

---

## Day22 总结

今天我们完成了从原始数据到量化机器学习特征的进一步整理。

整个工程链路：

```text
真实 A 股数据
      ↓
行情与财务因子
      ↓
字段标准化
      ↓
数据类型检查
      ↓
因子经济含义分析
      ↓
财务数据时间可得性检查
      ↓
PIT 合并（必要时）
      ↓
因子质量分析
      ↓
ML Feature Dataset
```

最终得到：

```text
data/processed/ml_features.parquet
```

以及：

```text
data/processed/factor_quality.csv
```

但要特别区分两个概念：

> 数据处理完成，不等于数据已经通过严格的 PIT 审计。

如果 Day21 下载的数据缺少披露日期或历史版本信息，我们仍然需要在正式训练和回测前解决这些问题。

---

## 今天最重要的一句话

> 量化机器学习的核心不只是找到有预测能力的因子，更要确保模型在历史上的每一次预测，都只使用当时真实能够获得的信息。

---

## 下一课：Day23——Label Design：未来20日收益率与预测目标

Day21，我们建立了行情数据。

Day22，我们整理了机器学习特征。

接下来：

```text
Day21
行情数据
    ↓
Day22
Feature Engineering
    ↓
Day23
Label Engineering
    ↓
Day24
Data Cleaning
    ↓
Day25
Standardization
    ↓
Day26
Time-Series Split
    ↓
Day27
Linear Regression
```

Day23 将重点研究：

> 模型到底应该预测未来 20 日绝对收益、相对基准的超额收益，还是股票在同一交易日的截面排名？

这个问题直接决定后续 LightGBM、CatBoost 和 MLP 的训练目标，也会影响最终的 Top-K 选股策略。

---

## Day22 小结

今天我们完成了量化特征工程的核心整理：

1. 区分 Feature 与 Factor：因子可作特征，但特征未必有投资含义
2. 理解 PE / PB / ROE / Momentum 的经济含义与数据问题
3. 认识 Look-Ahead Bias、`report_date` / `publish_date` / `trade_date`
4. 理解 Point-in-Time：重建历史上真实可获得的信息
5. 检查 Day21 数据，统一字段，输出因子质量报告
6. 实现 PIT 合并函数（必要时），生成 `ml_features.parquet`

Day22 最重要的一句话：

**量化机器学习不仅要找有预测力的因子，更要确保历史上每一次预测都只使用当时真实可获得的信息。**

下一课：**Day23 — Label Design：未来20日收益率与预测目标**
