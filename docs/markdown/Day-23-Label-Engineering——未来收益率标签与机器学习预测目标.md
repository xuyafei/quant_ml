# Day 23：Label Engineering——未来收益率标签与机器学习预测目标

## 第二阶段：AI Quant Model（Day21～Day35）

今日主题：如何让机器学习模型知道，我们究竟希望它预测什么？

预计学习时间：60～90 分钟。

今天是第二阶段非常重要的一节课。

Day21，我们通过 AkShare 获取了真实的 A 股历史行情和财务因子。

Day22，我们学习了 PE、PB、ROE、Momentum 等因子的经济含义，整理了特征数据，并讨论了财务数据的时间对齐和未来信息泄漏问题。

现在，我们已经有了机器学习的输入数据：

```text
X = [PE, PB, ROE, Momentum, ...]
```

但是，还缺少一个非常重要的东西：

```text
Y
```

也就是机器学习中的 Label（标签）。

今天我们要完成的任务，就是为已有的真实 A 股因子数据构建监督学习标签。

需要特别说明：今天不训练模型、不进行因子标准化，也不进行回测。我们只完成标签工程，并保证它能够被 Day24～Day35 继续使用。

---

## 一、今日学习目标

| 模块 | 学习内容 | 目标 |
|------|----------|------|
| 理论1 | 什么是 Label | 理解监督学习的预测目标 |
| 理论2 | 未来收益率 | 掌握 Forward Return |
| 理论3 | 绝对收益与超额收益 | 理解两种预测目标 |
| 理论4 | 回归与分类 | 理解不同机器学习任务 |
| 理论5 | 时间对齐 | 防止未来信息泄漏 |
| 实践1 | 构建未来收益率标签 | 生成 `label_return_20d` |
| 实践2 | 标签质量检查 | 检查缺失值、异常值 |
| 实践3 | 构建 ML Dataset | 合并 Feature 和 Label |
| 实验1 | 不同预测周期比较 | 5 日、10 日、20 日 |
| 实验2 | 观察标签分布 | 理解收益率分布 |
| 实验3 | 检查未来数据边界 | 验证标签时间 |
| 作业 | 4 道理论题、3 道编程题 | 附参考答案 |

### 今日工程交付

我们最终要生成：

```text
data/processed/
├── ml_features.parquet       # Day22：特征数据
├── ml_labels.parquet         # Day23：标签数据
├── ml_dataset.parquet        # Day23：特征 + 标签
└── label_quality.csv         # Day23：标签质量报告
```

这些文件的职责不同：

- `ml_features.parquet`：只保存特征及必要的辅助字段。
- `ml_labels.parquet`：保存股票、日期、未来收益标签。
- `ml_dataset.parquet`：把特征与标签组合，供后续训练使用。
- `label_quality.csv`：保存标签质量统计结果。

其中，`ml_dataset.parquet` 是今天最重要的交付成果。

---

# 第一部分：理解机器学习中的 Label

## 二、什么是 Label？

回忆我们前面学习的监督学习：

```text
Ŷ = f(X; θ)
```

其中：

- `X`：输入特征。
- `Y`：真实标签。
- `Ŷ`：模型预测结果。
- `θ`：模型参数。

例如，我们之前学习过神经网络预测房价。

输入：

```python
X = [
    房屋面积,
    房屋楼层,
    房屋位置,
    房龄,
]
```

标签：

```python
Y = 房屋实际成交价格
```

模型通过大量历史数据，学习输入特征与房价之间的关系。

那么，在股票量化中应该如何定义？

我们可以使用：

```python
X = [
    pe,
    pb,
    roe,
    momentum_20,
    volatility_20,
]
```

对应的标签：

```python
Y = 未来20个交易日的股票收益率
```

例如：

| 股票 | 日期 | PE | PB | ROE | Momentum20 | 未来20日收益 |
|------|------|----|----|-----|------------|--------------|
| A | 2025-03-03 | 10.5 | 1.2 | 0.15 | 0.08 | 0.052 |
| B | 2025-03-03 | 18.2 | 2.5 | 0.21 | -0.03 | -0.021 |
| C | 2025-03-03 | 8.6 | 0.9 | 0.12 | 0.06 | 0.037 |

以上数字仅用于说明数据结构。

这样，一行数据就是一个监督学习样本：

```text
(X_{i,t}, Y_{i,t})
```

其中：

- `i`：股票。
- `t`：交易日期。

我们最终希望模型学到：

```text
Ŷ_{i,t} = f(X_{i,t}; θ)
```

也就是：

> 根据股票当前已知的因子，预测它未来的收益。

---

# 第二部分：未来收益率标签

## 三、什么是 Forward Return？

Forward Return，中文通常称为未来收益率。

假设某只股票：

```text
2025-03-03 收盘价：10 元

20 个交易日后收盘价：11 元
```

那么未来 20 日收益率：

```text
R_{t,t+20} = P_{t+20} / P_t - 1
```

代入：

```text
R_{t,t+20} = 11 / 10 - 1 = 10%
```

因此：

```text
label_return_20d = 0.10
```

如果 20 个交易日后价格为 9 元：

```text
R_{t,t+20} = 9 / 10 - 1 = -10%
```

则：

```text
label_return_20d = -0.10
```

这就是最基本的收益率标签。

### 一个需要明确的约定

本课程 Day23 先使用：

```text
Y_{i,t} = P_{i,t+20} / P_{i,t} - 1
```

作为研究基线标签。

它表示：

在交易日 `t` 收盘时观察到的价格，与 20 个交易日后收盘价格之间的变化。

但它不等于可直接实现的实盘收益。

因为我们计划在 `t` 日收盘后生成信号，实际交易通常要等到下一交易日。正式回测时，必须使用真实可执行的买卖价格，并考虑停牌、涨跌停、交易成本等因素。

因此今天先构建一个清晰、可验证的监督学习目标；Day33～34 再处理可交易收益与回测执行逻辑。

---

## 四、为什么选择 20 个交易日？

因为我们的传统量化工程已经采用过月度调仓和 Top-K 选股。

A 股一个月通常约有 20 个交易日。

所以我们可以先研究：

```text
Y_{i,t} = R_{i, t → t+20}
```

它与月度持有周期比较接近。

当然，我们也可以构建：

```text
R_{t,t+5}
R_{t,t+10}
R_{t,t+20}
R_{t,t+60}
```

不同预测周期对应不同策略特征。

| 预测周期 | 特点 | 可能适用的策略 |
|----------|------|----------------|
| 5 日 | 短期噪声较大 | 短周期交易 |
| 10 日 | 较短持有周期 | 短中期策略 |
| 20 日 | 接近月度周期 | 月度 Top-K |
| 60 日 | 中期收益变化 | 中期选股 |

这里并不是说 20 日一定最好。

20 日只是我们第一版机器学习模型的基线预测周期。

以后可以通过样本外实验比较不同周期。

---

# 第三部分：绝对收益与超额收益

## 五、模型应该预测绝对收益吗？

假设：

```text
股票A未来20日收益：8%

股票B未来20日收益：5%
```

如果预测绝对收益，那么：

```text
A 优于 B
```

这是非常直观的。

但存在一个问题：

股票收益可能受到整体市场行情的显著影响。

例如：

牛市：

```text
股票A：上涨 15%
股票B：上涨 10%
```

熊市：

```text
股票A：下跌 5%
股票B：下跌 10%
```

虽然市场环境完全不同，但 A 都比 B 表现得更好。

因此，对于以股票排名为目标的量化策略，我们还可以考虑超额收益。

---

## 六、什么是 Excess Return？

超额收益：

```text
ExcessReturn = StockReturn - BenchmarkReturn
```

例如：

```text
股票未来20日收益：8%

沪深300未来20日收益：5%
```

那么：

```text
ExcessReturn = 8% - 5% = 3%
```

如果：

```text
股票未来20日收益：-5%

沪深300未来20日收益：-10%
```

那么：

```text
ExcessReturn = -5% - (-10%) = 5%
```

虽然股票本身下跌，但它相对于基准表现更好。

### 一个很有意思的数学结论

假设在同一个交易日，所有股票都减去相同的基准收益：

```text
Y_{i,t}^{excess} = Y_{i,t}^{absolute} - R_{benchmark,t}
```

由于：

```text
R_{benchmark,t}
```

对当天所有股票都相同，因此：

> 减去同一个基准收益，不会改变当天股票之间的收益排名。

例如：

| 股票 | 绝对收益 | 基准收益 | 超额收益 |
|------|----------|----------|----------|
| A | 10% | 5% | 5% |
| B | 8% | 5% | 3% |
| C | 2% | 5% | -3% |

无论按绝对收益还是超额收益排序：

```text
A > B > C
```

排名都相同。

但是，绝对收益与超额收益作为回归标签时，模型学习的目标仍然有所不同，尤其是跨日期训练时。

---

## 七、今天到底使用哪一种？

为了保持工程清晰，我们先采用：

> 主标签：未来 20 日绝对收益。

字段：

```text
label_return_20d
```

暂时不引入基准收益数据。

原因是：

1. 计算简单。
2. 容易验证。
3. 方便理解监督学习。
4. 可以直接用于后续线性回归、LightGBM、CatBoost 和 MLP。

未来在模型评价阶段，我们再增加超额收益、RankIC 和分层收益等分析。

---

# 第四部分：回归还是分类？

## 八、量化机器学习可以有不同的预测任务

### 任务一：回归

预测一个连续数值：

未来 20 日收益率

例如：

```python
prediction = 0.052
```

表示预测收益率为 5.2%。

数学表达：

```text
Ŷ = f(X)
```

常见模型：

- Linear Regression
- LightGBM Regressor
- CatBoost Regressor
- MLP Regressor

这是我们第一版项目选择的方向。

### 任务二：二分类

我们也可以把未来收益转换成：

```text
上涨：1

下跌或不涨：0
```

例如：

```text
Y = 1  if R_{t,t+20} > 0
Y = 0  if R_{t,t+20} ≤ 0
```

对应：

```text
label_up_20d
```

模型预测：

```text
P(up) = 0.73
```

表示模型估计未来 20 日上涨的概率为 73%。

但注意：

> 上涨概率高，不代表预期收益一定高。

例如：

- 股票 A：80% 概率上涨 1%，20% 概率下跌 20%。
- 股票 B：50% 概率上涨 15%，50% 概率下跌 3%。

两只股票的上涨概率与期望收益可能完全不同。

因此，如果我们的最终目标是 Top-K 选股，单纯预测上涨概率未必是最合适的选择。

### 任务三：截面排名

我们还可以让模型学习：

某只股票在当天股票池中的相对表现

例如：

| 股票 | 未来收益 | 截面排名 |
|------|----------|----------|
| A | 10% | 1 |
| B | 5% | 2 |
| C | -3% | 3 |

这类问题可以进一步发展为：

- 截面收益回归
- Learning to Rank
- 排名损失函数

但这些属于后续更深入的内容。

### 今天的选择

```text
Regression + Forward 20-Day Return
```

即：

> 回归任务 + 未来 20 日收益率标签。

---

# 第五部分：标签工程中的时间问题

## 九、Feature 和 Label 的时间方向完全不同

这是今天最重要的知识点之一。

假设：

交易日：2025-03-03

特征：

```text
PE
PB
ROE
Momentum20
```

必须是当时已经知道的信息。

但标签：

未来 20 日收益率

来自未来。

因此：

```text
                  时间轴

过去                         现在                         未来
─────────────────────────────┼───────────────────────────────
                             │
      过去20日价格            │          未来20日价格
      PE / PB / ROE           │
      Momentum               │
                             │
          Feature            │              Label
                             │
                             t
```

我们可以使用未来数据计算历史训练标签。

这并不是未来信息泄漏。

因为监督学习本来就需要历史样本的真实结果。

真正的未来信息泄漏发生在：

> 模型预测某个历史时点时，使用了那个时点尚不可获得的信息。

例如：

```text
2025-03-03 的 Feature 中
包含 2025-04-01 才公布的财务数据
```

这是错误的。

而：

```text
2025-03-03 的 Label
使用 2025-03-31 的价格
```

在历史监督学习中是正常的。

---

## 十、为什么标签不能参与特征计算？

假设：

```python
df["label_return_20d"]
```

已经计算完成。

如果我们把它加入：

```python
feature_columns
```

例如：

```python
X = df[
    [
        "pe",
        "pb",
        "roe",
        "momentum_20",
        "label_return_20d",
    ]
]
```

那么模型就直接看到了答案。

这属于典型的 Target Leakage。

模型训练时可能获得极高的准确率，但没有任何实际预测意义。

因此，我们从今天开始建立一个严格规则：

> 所有以 `label_` 开头的字段，都不能作为模型输入特征。

正式训练时，还应该采用显式的特征白名单，而不是简单选择所有数值列。

---

# 第六部分：正式工程实践

今天开始，我们严格区分代码类型。

- **【正式工程代码】**：必须加入工程，后续持续复用。
- **【辅助工具】**：用于检查和调试，建议保留。
- **【教学实验】**：只用于理解原理，不参与正式工程运行。

---

## 十一、今天新增哪些文件？

沿用 Day21、Day22 的项目。

```text
quant_ml/
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── ml_features.parquet
│       ├── ml_labels.parquet
│       ├── ml_dataset.parquet
│       └── label_quality.csv
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── features.py
│   ├── financial_features.py
│   └── labels.py                  # Day23 新增
│
├── scripts/
│   ├── inspect_data.py
│   ├── build_ml_features.py
│   └── build_ml_dataset.py        # Day23 新增
│
├── experiments/                   # 可选
│
├── tests/
│   └── test_labels.py             # Day23 新增
│
└── requirements.txt
```

今天真正需要新增的正式工程文件只有三个：

| 文件 | 类型 | 作用 |
|------|------|------|
| `src/labels.py` | 正式工程代码 | 计算未来收益率标签 |
| `scripts/build_ml_dataset.py` | 正式工程入口 | 生成机器学习数据集 |
| `tests/test_labels.py` | 自动化测试 | 验证标签计算是否正确 |

我们不重新下载 AkShare 数据。

---

# 第七部分：实践一——计算未来收益率标签

## 十二、Pandas 的 shift() 函数

这是今天最重要的 Pandas API。

假设：

```python
import pandas as pd

df = pd.DataFrame({
    "close": [10, 11, 12, 13, 14]
})
```

执行：

```python
df["future_close"] = df["close"].shift(-2)
```

结果：

| close | future_close |
|-------|--------------|
| 10 | 12 |
| 11 | 13 |
| 12 | 14 |
| 13 | NaN |
| 14 | NaN |

为什么？

因为：

```python
shift(-2)
```

表示把未来第 2 行的数值移动到当前行。

所以：

```python
future_close = close.shift(-20)
```

可以得到未来 20 个观测位置的收盘价。

但是对于股票数据，有一个重要要求：

> 必须按照股票代码分组后再计算。

否则，某只股票最后一天的数据可能错误地引用另一只股票的价格。

---

## 十三、【正式工程代码】src/labels.py

创建：

`src/labels.py`

完整代码：

```python
import numpy as np
import pandas as pd


def calculate_forward_return(
    df: pd.DataFrame,
    horizon: int = 20,
    price_col: str = "close",
) -> pd.DataFrame:
    """
    计算未来 N 个观测交易日收益率。

    参数
    ----
    df:
        股票历史行情数据。

    horizon:
        预测周期，默认 20。

    price_col:
        用于计算收益率的价格列。

    返回
    ----
    DataFrame:
        包含 symbol、trade_date、未来收益率标签。

    注意
    ----
    1. 必须使用口径一致的价格序列。
    2. 同一股票必须按日期排序。
    3. 不允许重复的 symbol-trade_date。
    4. 未来数据不足时，标签为 NaN。
    5. horizon 表示该股票后续第 N 条行情记录，
       不一定等于市场日历上的 N 个交易日。
    """

    if horizon <= 0:
        raise ValueError(
            "horizon 必须大于 0"
        )

    required = [
        "symbol",
        "trade_date",
        price_col,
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

    data = df[
        required
    ].copy()

    data["symbol"] = (
        data["symbol"]
        .astype("string")
        .str.zfill(6)
    )

    data["trade_date"] = pd.to_datetime(
        data["trade_date"]
    )

    data[price_col] = pd.to_numeric(
        data[price_col],
        errors="coerce",
    )

    data = data.sort_values(
        ["symbol", "trade_date"]
    ).reset_index(drop=True)

    duplicates = data.duplicated(
        ["symbol", "trade_date"]
    )

    if duplicates.any():
        raise ValueError(
            "存在重复的股票-日期记录"
        )

    if (
        data[price_col].dropna() <= 0
    ).any():
        raise ValueError(
            "价格必须为正数"
        )

    # 按股票分组，取得未来价格
    grouped = data.groupby(
        "symbol",
        sort=False,
    )

    future_price = grouped[
        price_col
    ].shift(-horizon)

    # 记录标签结束日期，便于后续时间切分
    future_date = grouped[
        "trade_date"
    ].shift(-horizon)

    label_col = (
        f"label_return_{horizon}d"
    )

    data[label_col] = (
        future_price / data[price_col] - 1
    )

    data["label_end_date"] = future_date

    # 清理无穷值
    data[label_col] = data[
        label_col
    ].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return data[
        [
            "symbol",
            "trade_date",
            "label_end_date",
            label_col,
        ]
    ]
```

### 代码解释

最核心的是：

```python
future_price = grouped[
    price_col
].shift(-horizon)
```

以及：

```python
data[label_col] = (
    future_price / data[price_col] - 1
)
```

这两行就实现了：

```text
R_{t,t+20} = P_{t+20} / P_t - 1
```

### 为什么保留 label_end_date？

因为 Day26 我们要做时间序列切分。

假设：

训练集截止：2024-12-31

但某条训练样本：

```text
trade_date：2024-12-20

label_end_date：2025-01-20
```

那么这条样本的标签已经使用了 2025 年的价格。

如果验证集从 2025 年开始，就可能产生训练与验证时间区间重叠的问题。

因此：

> `label_end_date` 是后续进行 Purging（清除标签区间重叠样本）的重要辅助字段。

我们今天先保留它。

---

# 第八部分：关于价格复权的重要说明

## 十四、为什么不能随便使用 close？

你在 Day21 使用 AkShare 下载历史行情时，可能采用了：

```python
adjust="hfq"
```

即后复权行情。

后复权价格与未复权价格不同。

例如，股票发生分红、送股、拆股等公司行为后，如果直接使用未复权收盘价计算收益率，可能产生非经济意义的价格跳变。

因此，计算历史收益率时，需要明确复权口径。

对于今天的研究标签，我们先采用：

> Day21 已下载的后复权收盘价，计算价格变化率。

但是这里有两个必须注意的问题。

第一，后复权价格计算的收益率是研究近似值，并不必然等于投资者实际获得的总收益。

第二，复权数据本身也可能涉及未来公司行为及数据版本问题。对于严格的历史 PIT 研究，最好使用经过验证的历史可得价格和公司行为数据。

所以：

> 今天的 `label_return_20d` 是研究用标签，不是完整的实盘收益核算。

这一区别我们在回测阶段会继续讨论。

---

# 第九部分：实践二——构建完整机器学习数据集

## 十五、为什么 Feature 和 Label 要分开保存？

因为它们具有不同的用途。

Feature：

用于预测

Label：

用于训练与评价

例如：

`ml_features.parquet`

包含：

```text
symbol
trade_date
pe
pb
roe
momentum_20
volatility_20
close
```

而：

`ml_labels.parquet`

包含：

```text
symbol
trade_date
label_end_date
label_return_20d
```

最后再合并：

`ml_dataset.parquet`

这样做有几个好处。

首先，避免标签意外混入特征计算。

其次，未来可以更换标签定义，而不必重新下载和计算所有因子。

最后，模型训练时可以明确区分输入与监督信号。

---

## 十六、【正式工程代码】scripts/build_ml_dataset.py

创建：

`scripts/build_ml_dataset.py`

完整代码：

```python
from pathlib import Path
import sys

# 直接运行脚本时，Python 默认只将 scripts 目录加入模块搜索路径。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.labels import (
    calculate_forward_return,
)


DATA_DIR = PROJECT_ROOT / "data" / "processed"

FEATURE_PATH = (
    DATA_DIR / "ml_features.parquet"
)

LABEL_PATH = (
    DATA_DIR / "ml_labels.parquet"
)

DATASET_PATH = (
    DATA_DIR / "ml_dataset.parquet"
)

QUALITY_PATH = (
    DATA_DIR / "label_quality.csv"
)

HORIZON = 20

LABEL_COLUMN = (
    f"label_return_{HORIZON}d"
)


def validate_features(
    df: pd.DataFrame,
) -> pd.DataFrame:

    required = [
        "symbol",
        "trade_date",
        "close",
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
        data["trade_date"]
    )

    duplicates = data.duplicated(
        ["symbol", "trade_date"]
    )

    if duplicates.any():
        raise ValueError(
            "Feature 数据存在重复记录"
        )

    return data


def build_label_quality(
    labels: pd.DataFrame,
) -> pd.DataFrame:

    series = labels[
        LABEL_COLUMN
    ].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    report = pd.DataFrame([
        {
            "label": LABEL_COLUMN,
            "total_count": len(series),
            "valid_count": series.count(),
            "missing_count": series.isna().sum(),
            "missing_ratio": series.isna().mean(),
            "mean": series.mean(),
            "std": series.std(),
            "min": series.min(),
            "p01": series.quantile(0.01),
            "median": series.median(),
            "p99": series.quantile(0.99),
            "max": series.max(),
        }
    ])

    return report


def main():

    if not FEATURE_PATH.exists():

        raise FileNotFoundError(
            f"找不到特征文件：{FEATURE_PATH}"
        )

    features = pd.read_parquet(
        FEATURE_PATH
    )

    features = validate_features(
        features
    )

    print("\nFeature Shape:")
    print(features.shape)

    # 计算标签
    labels = calculate_forward_return(
        features,
        horizon=HORIZON,
        price_col="close",
    )

    # 保存标签
    LABEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    labels.to_parquet(
        LABEL_PATH,
        index=False,
    )

    # 标签质量报告
    quality = build_label_quality(
        labels
    )

    quality.to_csv(
        QUALITY_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    # 防止已有数据中存在同名标签字段
    conflicting_columns = [
        col
        for col in labels.columns
        if col not in ["symbol", "trade_date"]
        and col in features.columns
    ]

    if conflicting_columns:
        raise ValueError(
            "Feature 数据中存在标签字段冲突："
            f"{conflicting_columns}"
        )

    # 合并特征与标签
    dataset = features.merge(
        labels,
        on=[
            "symbol",
            "trade_date",
        ],
        how="left",
        validate="one_to_one",
    )

    dataset = dataset.sort_values(
        ["trade_date", "symbol"]
    ).reset_index(drop=True)

    dataset.to_parquet(
        DATASET_PATH,
        index=False,
    )

    print("\nLabel Quality:")
    print(quality)

    print("\nDataset Shape:")
    print(dataset.shape)

    print("\nDataset Preview:")
    print(
        dataset[
            [
                "symbol",
                "trade_date",
                "label_end_date",
                LABEL_COLUMN,
            ]
        ].head(10)
    )

    print("\n输出文件：")
    print(LABEL_PATH)
    print(DATASET_PATH)
    print(QUALITY_PATH)


if __name__ == "__main__":
    main()
```

### 如何运行？

在项目根目录执行：

```bash
python -m scripts.build_ml_dataset
```

运行成功后：

```text
data/processed/
├── ml_features.parquet
├── ml_labels.parquet
├── ml_dataset.parquet
└── label_quality.csv
```

### 为什么不直接删除标签为空的行？

因为最后 20 个观测位置通常没有足够的未来价格。

例如：

最后一天：2025-12-31

我们无法知道它后面 20 个交易日的价格。

因此：

```text
label_return_20d = NaN
```

这是正常现象。

今天保留这些记录。

未来训练时，我们只选择标签已知的历史样本；而实际预测时，最新数据恰恰可能没有标签。

---

# 第十部分：自动化测试

## 十七、为什么今天必须写测试？

因为标签计算错误，后面的模型训练就没有意义。

尤其是：

```python
shift(-20)
```

这种操作，看起来简单，但很容易出现：

- 没有按股票分组。
- 日期没有排序。
- 使用了错误的价格列。
- 把未来收益算成过去收益。
- 最后 20 条数据没有正确标记缺失。

因此，我们为标签工程增加自动化测试。

---

## 十八、【自动化测试】tests/test_labels.py

创建：

`tests/test_labels.py`

完整代码：

```python
import numpy as np
import pandas as pd

from src.labels import (
    calculate_forward_return,
)


def test_forward_return():

    df = pd.DataFrame({
        "symbol": [
            "000001",
            "000001",
            "000001",
            "000001",
        ],
        "trade_date": pd.to_datetime([
            "2025-01-02",
            "2025-01-03",
            "2025-01-06",
            "2025-01-07",
        ]),
        "close": [
            10.0,
            11.0,
            12.0,
            13.0,
        ],
    })

    result = calculate_forward_return(
        df,
        horizon=2,
    )

    expected = [
        0.20,
        13.0 / 11.0 - 1,
        np.nan,
        np.nan,
    ]

    actual = result[
        "label_return_2d"
    ].to_numpy()

    np.testing.assert_allclose(
        actual,
        expected,
        equal_nan=True,
    )


def test_multiple_stocks():

    df = pd.DataFrame({
        "symbol": [
            "000001",
            "000001",
            "600519",
            "600519",
        ],
        "trade_date": pd.to_datetime([
            "2025-01-02",
            "2025-01-03",
            "2025-01-02",
            "2025-01-03",
        ]),
        "close": [
            10.0,
            11.0,
            100.0,
            90.0,
        ],
    })

    result = calculate_forward_return(
        df,
        horizon=1,
    )

    stock_a = result[
        result["symbol"] == "000001"
    ]

    stock_b = result[
        result["symbol"] == "600519"
    ]

    assert np.isclose(
        stock_a.iloc[0]["label_return_1d"],
        0.10,
    )

    assert np.isclose(
        stock_b.iloc[0]["label_return_1d"],
        -0.10,
    )
```

运行：

```bash
pytest -q
```

如果尚未安装 pytest：

```bash
pip install pytest
```

预期：

```text
2 passed
```

这里的测试非常值得长期保留。

以后我们修改标签定义时，可以立即发现是否破坏了原来的计算逻辑。

---

# 第十一部分：一个非常重要的工程限制

## 十九、shift(-20) 是否真的等于未来 20 个市场交易日？

不一定。

这是今天需要特别理解的地方。

假设某只股票：

```text
2025-03-03
2025-03-04
2025-03-05
```

之后停牌 10 个交易日。

那么：

```python
shift(-20)
```

寻找的是：

这只股票后续第 20 条行情记录。

而不是：

整个 A 股市场日历上的第 20 个交易日。

这两个概念不同。

对于停牌股票，差异可能很大。

此外，如果 Day21 的数据源存在缺失行情，`shift(-20)` 也会把缺失的日期跳过去。

### 我们今天为什么仍然使用它？

因为它是一个容易理解、便于验证的基础实现。

但必须明确：

> 它是“未来 20 条有效行情记录收益率”，而不是严格的“未来 20 个市场交易日收益率”。

对于最终用于 A 股选股回测的模型，我更推荐使用：

```text
完整交易日历
+
股票价格面板
+
停牌状态
+
可交易性规则
```

来构建严格的 20 个市场交易日标签。

因此，今天的实现是第一版基线。

在 Day26 数据集切分和 Day33 回测之前，我们需要把这一点处理好。

---

# 第十二部分：教学实验

以下三个实验都属于：

**【教学实验】**

你可以在 VSCode 中创建临时 Python 文件运行，也可以放在：

`experiments/`

但它们不需要进入正式工程主流程。

---

## 二十、实验一：比较不同预测周期

```python
import pandas as pd

from src.labels import (
    calculate_forward_return,
)


df = pd.read_parquet(
    "data/processed/ml_features.parquet"
)

for horizon in [5, 10, 20]:

    labels = calculate_forward_return(
        df,
        horizon=horizon,
    )

    col = f"label_return_{horizon}d"

    print(
        f"\n{horizon}日收益率统计："
    )

    print(
        labels[col].describe()
    )
```

观察：

- 哪个周期的收益率波动更大？
- 哪个周期的极端值更多？
- 哪个周期的缺失值更多？

通常预测周期越长，收益率分布的离散程度可能越大，但具体结果取决于市场和样本。

---

## 二十一、实验二：观察未来收益率分布

```python
import matplotlib.pyplot as plt
import pandas as pd


df = pd.read_parquet(
    "data/processed/ml_labels.parquet"
)

returns = df[
    "label_return_20d"
].dropna()

plt.figure(figsize=(10, 6))

plt.hist(
    returns,
    bins=80,
)

plt.title(
    "Forward 20-Day Return Distribution"
)

plt.xlabel("Return")

plt.ylabel("Frequency")

plt.grid(alpha=0.3)

plt.show()
```

重点观察：

```text
分布是否对称？

是否存在长尾？

是否存在极端正收益？

是否存在极端负收益？
```

金融收益率往往并不服从理想的正态分布。

这会影响后续模型训练和损失函数选择。

---

## 二十二、实验三：验证标签的时间方向

```python
import pandas as pd


df = pd.read_parquet(
    "data/processed/ml_labels.parquet"
)

valid = df[
    df["label_end_date"].notna()
]

invalid = valid[
    valid["label_end_date"]
    <= valid["trade_date"]
]

print(
    "标签结束日期异常记录：",
    len(invalid)
)
```

正常情况下：

```text
0
```

如果不是 0，就说明标签时间顺序存在问题。

不过，这只能验证结束日期晚于起始日期，不能单独证明预测周期正确。

---

# 第十三部分：今日作业

## 二十三、理论题

**题1：**

为什么监督学习必须同时具有 Feature 和 Label？

**题2：**

为什么未来收益率可以作为历史训练标签，却不能作为预测时的输入特征？

**题3：**

为什么绝对收益和超额收益在同一交易日的股票排名可能完全一致？

**题4：**

为什么 `shift(-20)` 不一定等于未来 20 个市场交易日？

---

## 二十四、编程题

**题1：** 实现未来 5 日收益率

要求：

- 使用已有 `calculate_forward_return()`。
- 生成 `label_return_5d`。
- 输出前 10 条记录。

**题2：** 生成上涨分类标签

要求：

根据：

`label_return_20d`

生成：

`label_up_20d`

规则：

```text
未来收益 > 0：1

未来收益 <= 0：0

未来收益缺失：保持缺失
```

**题3：** 计算不同日期的平均未来收益

要求：

- 按 `trade_date` 分组。
- 计算当日股票池的平均未来 20 日收益。
- 输出平均未来收益最高的 5 个日期。

---

# 第十四部分：作业参考答案

## 二十五、理论题答案

### 第1题

Feature 是模型输入，Label 是监督学习的目标。模型通过历史样本学习输入与目标之间的关系。

### 第2题

历史训练时，我们已经知道未来实际发生的收益，可以将其作为监督信号。但真实预测时，未来收益尚未发生，不能作为输入。

### 第3题

同一交易日所有股票减去相同的基准收益，不会改变它们之间的大小关系，因此排名保持不变。

### 第4题

`shift(-20)` 按某只股票的数据行移动。如果股票停牌或行情缺失，后续 20 条记录可能跨越超过 20 个市场交易日。

---

## 二十六、编程题答案

### 第1题

```python
from src.labels import (
    calculate_forward_return,
)

labels = calculate_forward_return(
    df,
    horizon=5,
)

print(
    labels[
        [
            "symbol",
            "trade_date",
            "label_return_5d",
        ]
    ].head(10)
)
```

### 第2题

```python
import numpy as np

df["label_up_20d"] = np.where(
    df["label_return_20d"].isna(),
    np.nan,
    (
        df["label_return_20d"] > 0
    ).astype(float),
)
```

这样可以避免将缺失的未来收益错误标记为下跌。

### 第3题

```python
daily_mean = (
    df.groupby("trade_date")[
        "label_return_20d"
    ]
    .mean()
)

top5 = daily_mean.nlargest(5)

print(top5)
```

需要注意，这里只是教学统计，不代表我们在这些日期能够提前知道未来收益。

---

# 第十五部分：Day23 工程验收

今天结束前，我们需要确认以下内容。

| 验收项目 | 预期结果 |
|----------|----------|
| `src/labels.py` | 可以计算任意正整数周期的未来收益 |
| `ml_labels.parquet` | 包含股票、日期、标签结束日期和收益标签 |
| `ml_dataset.parquet` | 正确合并 Feature 和 Label |
| `label_quality.csv` | 包含标签缺失率与分布统计 |
| 多股票测试 | 不会跨股票计算收益 |
| 日期测试 | 标签结束日期晚于起始日期 |
| 未来数据不足 | 标签为 NaN |
| 原始数据 | 不被修改 |
| PIT 状态 | 继续保留 Day22 的数据可得性检查结论 |

如果这些内容全部完成，那么 Day23 的工程任务就完成了。

---

## Day23 总结

今天，我们第一次真正建立了量化监督学习的数据结构。

回顾整个过程：

```text
Day21：真实 A 股数据
          ↓
Day22：Feature Engineering
          ↓
    PE / PB / ROE
    Momentum / Volatility
          ↓
Day23：Label Engineering
          ↓
    Forward 20-Day Return
          ↓
    ┌───────────────┐
    │   ML Dataset  │
    │               │
    │   X = Feature │
    │   Y = Label   │
    └───────────────┘
          ↓
    后续模型训练
```

现在，我们终于拥有了监督学习所需的两个核心部分：

```text
X = 历史可得的股票因子

Y = 未来收益率标签
```

但要注意，当前数据集仍然只是候选训练数据集。

在正式训练之前，还需要完成：

1. 财务因子的 PIT 审计。
2. 严格的市场交易日标签定义。
3. 异常值与缺失值处理。
4. 特征标准化。
5. 时间序列训练集、验证集和测试集划分。
6. 标签区间重叠处理。

---

## 今天最重要的一句话

> Feature 决定模型能够看到什么，Label 决定模型究竟要学习什么。

对于量化机器学习来说，标签设计甚至可能比选择 LightGBM、CatBoost 还是神经网络更重要。

因为如果预测目标设计错误，即使模型训练得非常好，也未必能够转化为有效的交易策略。

---

## 下一课：Day24——数据清洗与异常值处理

下一节我们将学习：

如何把已经包含 Feature 和 Label 的真实量化数据集，处理成适合机器学习训练的数据。

重点包括：

- 缺失值处理。
- 极端值与异常值。
- Winsorize 缩尾处理。
- 训练样本筛选。
- 如何避免数据清洗引入未来信息。
- 为什么不能直接对整个量化数据集执行 `dropna()`。

从 Day24 开始，我们会逐步把这份真实 A 股数据集变成能够训练第一个量化机器学习模型的标准数据集。

---

## Day23 小结

今天我们完成了量化监督学习的标签工程：

1. 理解 Label：`Ŷ = f(X; θ)`，量化中 Y 为未来收益率
2. 定义 Forward Return：`Y = P_{t+20}/P_t - 1`
3. 区分绝对收益与超额收益；今日采用绝对收益基线
4. 选择回归任务，而非简单涨跌分类
5. 理解 Feature 用过去、Label 用未来，以及 Target Leakage
6. 实现 `labels.py`、`build_ml_dataset.py`、`test_labels.py`
7. 输出 `ml_labels.parquet`、`ml_dataset.parquet`、`label_quality.csv`

Day23 最重要的一句话：

**Feature 决定模型能够看到什么，Label 决定模型究竟要学习什么。**

下一课：**Day24 — 数据清洗与异常值处理：Winsorize 与训练样本筛选**
