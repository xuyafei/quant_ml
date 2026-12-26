# Day 32：Top-K 模型选股——从收益预测到可执行的选股信号

## 第二阶段：AI Quant Model（Day21～Day35）

预计学习时间：60～90 分钟。

今天，我们正式把机器学习模型的预测结果转化为股票选择。

前面几天，我们已经完成了三个重要阶段：

| 阶段 | 课程 | 已完成的工作 |
|------|------|--------------|
| 模型训练 | Day27～29 | Linear / Ridge、LightGBM、CatBoost |
| 预测评价 | Day30 | IC、RankIC、ICIR、滚动稳定性 |
| 模型解释 | Day31 | Feature Importance、Permutation、SHAP |
| 模型应用 | Day32 | 预测排序、Top-K 选股、生成选股信号 |

今天的核心问题是：

> 如果 LightGBM 预测了 20 只股票未来 20 期的收益，我们究竟应该选择哪几只？又如何保证选股结果没有使用未来信息？

今天继续使用你的 `quant_ml` 工程，不重新下载数据，不重新训练模型。

本节课将使用已经保存的模型预测结果，构建一个独立、可测试的 Top-K 选股模块。

---

## 一、今天的学习目标

| 模块 | 内容 | 目标 |
|------|------|------|
| 理论1 | Top-K 选股原理 | 从预测收益到股票排名 |
| 理论2 | 股票池与可投资性 | 区分研究样本和可交易股票 |
| 理论3 | 信号日期与执行日期 | 避免未来函数 |
| 理论4 | Top-K 组合权重 | 理解等权配置 |
| 实践1 | Top-K 选股模块 | 支持任意模型预测结果 |
| 实践2 | 多模型选股比较 | Linear、LightGBM、CatBoost |
| 实践3 | 选股信号保存 | 输出可复用的 Parquet / CSV |
| 实践4 | 信号诊断 | 检查持仓集中度与换手代理指标 |
| 测试 | 自动化测试 | 保证排序、筛选与时间逻辑正确 |

今天新增：

```text
quant_ml/
├── src/
│   └── portfolio/
│       ├── __init__.py
│       └── topk_selector.py
├── scripts/
│   └── generate_topk_signals.py
├── tests/
│   └── test_topk_selector.py
└── data/
    └── signals/
        ├── linear_topk_test.parquet
        ├── lightgbm_topk_test.parquet
        ├── catboost_topk_test.parquet
        └── topk_summary.csv
```

注意：今天生成的是研究用选股信号，不是实盘订单，也不是完整回测。

---

## 二、Top-K 选股的基本原理

假设模型在某个交易日预测 20 只股票的未来收益。

我们选择预测收益最高的 5 只：

$$
S_t = \operatorname{TopK}_{i \in U_t}(\hat{r}_{i,t})
$$

其中：

- $U_t$：交易日 $t$ 的候选股票池。
- $\hat{r}_{i,t}$：模型对股票 $i$ 的未来收益预测。
- $K$：选股数量。
- $S_t$：当天选出的股票集合。

如果采用等权配置：

$$
w_{i,t} =
\begin{cases}
\dfrac{1}{K}, & i \in S_t \\[6pt]
0, & i \notin S_t
\end{cases}
$$

一个具体例子：按预测收益从高到低排序，取前 $K$ 只，并分配等权。

$K$ 的选择会影响组合集中度。

$K$ 越小，组合越集中；$K$ 越大，分散程度通常越高。

但不能简单认为 $K=5$ 一定优于 $K=10$。这个问题需要后续通过严格的组合回测研究。

---

## 三、选股模型最容易出现的三个问题

### 3.1 股票池不等于可交易股票池

假设我们的机器学习数据集包含 20 只股票。

这 20 只股票是研究股票池：

$$
U_t^{research}
$$

但当天真正可以下单的股票可能更少：

$$
U_t^{tradable} \subseteq U_t^{research}
$$

例如某只股票当天停牌，或者出现涨跌停、流动性不足等问题。

因此，正式选股系统需要：

$$
S_t = \operatorname{TopK}_{i \in U_t^{tradable}}(\hat{r}_{i,t})
$$

今天先实现一个通用的 `eligible` 资格字段。

但必须强调：这个字段必须由预测时已经可获得的信息生成。

不能用未来是否成功成交来倒推当天的候选资格。

### 3.2 信号日期不等于交易日期

这是今天最重要的知识点。

假设我们使用 2025 年 6 月 10 日的收盘价和成交额计算因子。

这些因子只有在当天收盘之后才能完整获得。

因此不能同时假设：

```text
2025-06-10 收盘后计算信号
2025-06-10 收盘价立即买入
```

这会产生执行时点上的未来信息问题。

正确的研究顺序应该是：

```text
T日收盘后：计算因子 / 模型预测 / 生成选股信号
          ↓
T+1日：按可成交价格尝试执行买入
          ↓
持有期：按策略规则持有 / 调仓
```

需要特别注意：Day23 的标签是从 $T$ 日收盘价计算到未来第 20 个观测日收盘价的收益。

如果我们在 $T+1$ 才实际买入，那么标签对应的收益区间与真实可交易持有区间并不完全一致。

今天先不改变已有标签，但正式回测时必须处理这个差异，不能直接把 Day23 的标签收益当成可实现的策略收益。

### 3.3 不能根据测试集选择最佳 K

假设我们尝试：

```text
K=3
K=5
K=10
```

然后发现测试集上 $K=3$ 收益最高。

如果据此选择 $K=3$，再宣称测试集证明了策略有效，就存在测试集选择偏差。

正确方式：

> 在训练或验证阶段选择 $K$，冻结规则后再进行测试。

今天默认 $K=5$，主要用于工程学习。

---

## 四、【正式工程代码】Top-K 选股模块

创建：

```text
src/portfolio/__init__.py
src/portfolio/topk_selector.py
```

`__init__.py` 可以先保持为空。

`topk_selector.py`：

```python
# ============================================================
# Day32：Top-K 选股模块
# 输入：模型预测结果（symbol / trade_date / prediction）
# 输出：signal_date、目标股票、排名、等权目标权重
# ============================================================

from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "symbol",
    "trade_date",
    "prediction",
]


def select_topk(
    predictions: pd.DataFrame,
    top_k: int = 5,
    eligible_column: str | None = None,
    require_full_k: bool = True,
) -> pd.DataFrame:
    """
    按交易日选择预测值最高的 Top-K 股票。

    参数：
        predictions:
            包含 symbol、trade_date、prediction

        top_k:
            每日目标持仓数量

        eligible_column:
            可选的候选资格字段，必须为布尔类型

        require_full_k:
            True：不足 K 只股票的日期报错
            False：允许少于 K 只并重新等权

    返回：
        signal_date
        symbol
        prediction
        rank
        target_weight
    """

    if top_k < 1:
        raise ValueError(
            "top_k必须至少为1"
        )

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in predictions.columns
    ]

    if missing:
        raise ValueError(
            f"缺少必要字段：{missing}"
        )

    df = predictions.copy()

    df["trade_date"] = pd.to_datetime(
        df["trade_date"],
        errors="raise",
    )

    if df["trade_date"].isna().any():
        raise ValueError(
            "trade_date存在缺失值"
        )

    if df[["symbol", "trade_date"]].isna().any().any():
        raise ValueError(
            "symbol或trade_date存在缺失值"
        )

    if df.duplicated(
        ["symbol", "trade_date"]
    ).any():
        raise ValueError(
            "存在重复的股票日期记录"
        )

    df["prediction"] = pd.to_numeric(
        df["prediction"],
        errors="raise",
    )

    df = df.loc[
        np.isfinite(df["prediction"])
    ].copy()

    if eligible_column is not None:

        if eligible_column not in df.columns:
            raise ValueError(
                f"缺少资格字段：{eligible_column}"
            )

        if not pd.api.types.is_bool_dtype(
            df[eligible_column]
        ):
            raise ValueError(
                "资格字段必须是布尔类型"
            )

        df = df.loc[
            df[eligible_column].fillna(False)
        ].copy()

    if df.empty:
        raise ValueError(
            "没有可用的候选股票"
        )

    # 用股票代码作为同分时的确定性排序规则。
    df["symbol"] = df["symbol"].astype(str)

    df = df.sort_values(
        [
            "trade_date",
            "prediction",
            "symbol",
        ],
        ascending=[True, False, True],
        kind="mergesort",
    )

    counts = df.groupby(
        "trade_date"
    )["symbol"].nunique()

    if require_full_k:

        insufficient = counts[
            counts < top_k
        ]

        if not insufficient.empty:
            raise ValueError(
                "部分日期候选股票不足Top-K："
                f"{insufficient.to_dict()}"
            )

    selected = df.groupby(
        "trade_date",
        group_keys=False,
    ).head(top_k).copy()

    selected["rank"] = (
        selected.groupby("trade_date")
        .cumcount() + 1
    )

    selected["selected_count"] = (
        selected.groupby("trade_date")[
            "symbol"
        ].transform("size")
    )

    selected["target_weight"] = (
        1.0 / selected["selected_count"]
    )

    selected = selected.rename(
        columns={
            "trade_date": "signal_date"
        }
    )

    return selected[
        [
            "signal_date",
            "symbol",
            "prediction",
            "rank",
            "target_weight",
        ]
    ].reset_index(drop=True)


def summarize_topk(
    signals: pd.DataFrame,
) -> pd.DataFrame:
    """
    汇总每日选股数量、权重与持仓集合变化。

    注意：
    turnover_proxy / membership_changes
    不是实际交易换手率。
    """

    required = [
        "signal_date",
        "symbol",
        "target_weight",
    ]

    missing = [
        col for col in required
        if col not in signals.columns
    ]

    if missing:
        raise ValueError(
            f"缺少字段：{missing}"
        )

    df = signals.copy()

    df["signal_date"] = pd.to_datetime(
        df["signal_date"]
    )

    if df.duplicated(
        ["signal_date", "symbol"]
    ).any():
        raise ValueError(
            "选股信号存在重复股票日期"
        )

    rows = []
    previous_symbols = None

    for date, group in df.groupby(
        "signal_date",
        sort=True,
    ):

        symbols = set(
            group["symbol"]
        )

        if previous_symbols is None:
            changed = np.nan
        else:
            changed = len(
                symbols.symmetric_difference(
                    previous_symbols
                )
            )

        weights = group[
            "target_weight"
        ].to_numpy(dtype=float)

        rows.append({
            "signal_date": date,
            "selected_count": len(symbols),
            "weight_sum": weights.sum(),
            "max_weight": weights.max(),
            "weight_hhi": (
                weights ** 2
            ).sum(),
            "membership_changes": changed,
        })

        previous_symbols = symbols

    return pd.DataFrame(rows)
```

### 4.1 为什么需要 `require_full_k`？

假设我们选择 Top-5。

但某个交易日只有 4 只满足资格条件的股票。

这里有两种研究方案：

严格模式：

```python
require_full_k=True
```

直接报错，要求研究者检查股票池或交易资格数据。

宽松模式：

```python
require_full_k=False
```

允许选 4 只，并按每只 25% 等权。

但这会改变组合集中度。

因此，今天默认使用严格模式，避免静默改变策略。

---

## 五、【工程入口代码】生成三模型 Top-K 信号

创建：

```text
scripts/generate_topk_signals.py
```

```python
# ============================================================
# Day32：生成三模型 Top-K 选股信号
# 输入：data/predictions/*_test.parquet
# 输出：data/signals/*_topk_test.parquet + topk_summary.csv
# ============================================================

from pathlib import Path

import pandas as pd

from src.portfolio.topk_selector import (
    select_topk,
    summarize_topk,
)


PREDICTION_DIR = Path(
    "data/predictions"
)

SIGNAL_DIR = Path(
    "data/signals"
)

MODELS = [
    "linear",
    "lightgbm",
    "catboost",
]

DATASET = "test"
TOP_K = 5


def main():

    SIGNAL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_summaries = []

    for model_name in MODELS:

        path = (
            PREDICTION_DIR
            / f"{model_name}_{DATASET}.parquet"
        )

        if not path.exists():
            raise FileNotFoundError(path)

        predictions = pd.read_parquet(
            path
        )

        signals = select_topk(
            predictions,
            top_k=TOP_K,
            require_full_k=True,
        )

        output_path = (
            SIGNAL_DIR
            / f"{model_name}_topk_{DATASET}.parquet"
        )

        signals.to_parquet(
            output_path,
            index=False,
        )

        summary = summarize_topk(
            signals
        )

        summary["model"] = model_name
        summary["top_k"] = TOP_K

        all_summaries.append(
            summary
        )

        print(
            f"\n{model_name}："
            f"{len(signals)}条选股记录"
        )

        print(
            signals.head(10).to_string(
                index=False
            )
        )

    report = pd.concat(
        all_summaries,
        ignore_index=True,
    )

    report.to_csv(
        SIGNAL_DIR / "topk_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nTop-K信号生成完成。")


if __name__ == "__main__":
    main()
```

运行：

```bash
python -m scripts.generate_topk_signals
```

成功后生成：

```text
data/signals/
├── linear_topk_test.parquet
├── lightgbm_topk_test.parquet
├── catboost_topk_test.parquet
└── topk_summary.csv
```

这些文件可以作为后续回测模块的输入。

但目前还没有包含真实成交价格、订单状态、交易费用以及持仓滚动。

---

## 六、为什么今天不直接计算 Top-K 策略收益？

你可能会想到：

我们已经有：

```text
prediction
label_return_20d
```

那直接选出 Top-5，然后计算它们的平均未来收益不就可以了吗？

确实可以计算一个研究性前瞻收益指标：

$$
\overline{R}_{TopK,t}^{label} = \frac{1}{K}\sum_{i \in S_t} r_{i,t}^{(20)}
$$

但它不等于策略实际可实现收益。

原因有三个：

第一，Day23 的收益标签从信号日收盘价开始计算，而实际交易可能在下一交易日才能执行。

第二，如果每天选股一次，连续的 20 期持有窗口高度重叠，不能把每天的 20 期收益简单当作独立的单期收益来复利。

第三，真实交易存在手续费、滑点、停牌、涨跌停和成交限制。

所以，今天我们把选股信号与回测执行明确分离：

```text
模型预测
    ↓
Top-K排序
    ↓
目标权重
    ↓
执行时点映射
    ↓
可交易性检查
    ↓
模拟成交
    ↓
持仓与现金更新
    ↓
策略收益
```

这是从研究模型走向交易系统时必须保持的架构边界。

---

## 七、如何比较三个模型选出的股票？

Day29 我们比较的是模型预测结果。

今天还可以比较它们的选股重合程度。

假设某一天：

```text
Linear：
A B C D E

LightGBM：
A B F G H

CatBoost：
A B C F I
```

那么 Linear 与 LightGBM 的交集为：

$$
|S_L \cap S_G| = 2
$$

可以计算 Jaccard 相似度：

$$
\boxed{J(A,B) = \frac{|A \cap B|}{|A \cup B|}}
$$

上例中：

$$
J = \frac{2}{5 + 5 - 2} = 0.25
$$

这说明两种模型的选股集合只有部分重合。

较低的重合度可能意味着模型学习了不同信号，也可能意味着预测噪声较大。

不能仅凭低重合度就认定模型集成一定有效。

### 【教学实验】计算两模型 Top-K 重合度

```python
import pandas as pd


linear = pd.read_parquet(
    "data/signals/linear_topk_test.parquet"
)

lightgbm = pd.read_parquet(
    "data/signals/lightgbm_topk_test.parquet"
)

rows = []

common_dates = sorted(
    set(linear["signal_date"])
    & set(lightgbm["signal_date"])
)

for date in common_dates:

    a = set(
        linear.loc[
            linear["signal_date"] == date,
            "symbol",
        ]
    )

    b = set(
        lightgbm.loc[
            lightgbm["signal_date"] == date,
            "symbol",
        ]
    )

    union = a | b

    jaccard = (
        len(a & b) / len(union)
        if union
        else float("nan")
    )

    rows.append({
        "signal_date": date,
        "jaccard": jaccard,
    })

result = pd.DataFrame(rows)

print(result.describe())
```

---

## 八、自动化测试

创建：

```text
tests/test_topk_selector.py
```

```python
# ============================================================
# Day32：Top-K 选股单元测试
# ============================================================

import pandas as pd
import pytest

from src.portfolio.topk_selector import (
    select_topk,
    summarize_topk,
)


def build_predictions():

    rows = []

    for date in [
        "2025-01-02",
        "2025-01-03",
    ]:
        for i in range(10):

            rows.append({
                "trade_date": date,
                "symbol": f"S{i:03d}",
                "prediction": float(i),
            })

    return pd.DataFrame(rows)


def test_select_topk():

    df = build_predictions()

    result = select_topk(
        df,
        top_k=3,
    )

    assert len(result) == 6

    for _, group in result.groupby(
        "signal_date"
    ):

        assert len(group) == 3

        assert group["symbol"].tolist() == [
            "S009",
            "S008",
            "S007",
        ]

        assert group[
            "target_weight"
        ].sum() == pytest.approx(1.0)


def test_insufficient_candidates():

    df = build_predictions()

    with pytest.raises(ValueError):

        select_topk(
            df,
            top_k=20,
            require_full_k=True,
        )


def test_allow_fewer_candidates():

    df = build_predictions()

    result = select_topk(
        df,
        top_k=20,
        require_full_k=False,
    )

    assert len(result) == 20

    assert result[
        "target_weight"
    ].iloc[0] == pytest.approx(0.1)


def test_eligible_filter():

    df = build_predictions()

    df["eligible"] = (
        df["symbol"] != "S009"
    )

    result = select_topk(
        df,
        top_k=2,
        eligible_column="eligible",
    )

    for _, group in result.groupby(
        "signal_date"
    ):

        assert group["symbol"].tolist() == [
            "S008",
            "S007",
        ]


def test_summary():

    df = build_predictions()

    signals = select_topk(
        df,
        top_k=3,
    )

    summary = summarize_topk(
        signals
    )

    assert len(summary) == 2

    assert (
        summary["weight_sum"]
        .round(10) == 1.0
    ).all()

    assert summary[
        "membership_changes"
    ].iloc[1] == 0
```

运行：

```bash
pytest -q tests/test_topk_selector.py
```

然后：

```bash
python -m scripts.generate_topk_signals
```

---

## 九、今天需要理解的组合集中度指标

除了股票数量，我们还可以用 HHI 衡量组合权重集中度：

$$
HHI_t = \sum_{i=1}^{K} w_{i,t}^2
$$

对于等权组合：

$$
HHI = \frac{1}{K}
$$

这里还有一个重要区别：

> 股票数量多，不一定意味着风险充分分散。

例如 20 只股票全部来自同一行业，虽然每只只有 5% 权重，但组合仍可能具有很强的行业集中风险。

后续我们会加入行业、风格和风险约束。

---

## 十、今日练习题

### 理论题

1. 为什么 Top-K 选股应该使用预测收益排序，而不是直接使用真实未来收益排序？
2. 为什么信号日期和实际交易日期必须区分？
3. 为什么每日选出的 Top-5 未来 20 期平均收益，不能直接当成策略每日收益？
4. 为什么不能根据 Test 结果反复调整 $K$？
5. 股票池中有 20 只股票，$K=5$，等权组合的单只股票权重和 HHI 分别是多少？

### 编程题

1. 将 `TOP_K` 从 5 改为 3、10，观察目标权重与选股集合变化。
2. 为 `select_topk()` 增加一个最低预测值阈值，例如只选择预测值大于 0 的股票，并设计不足 $K$ 只时的处理规则。
3. 计算 Linear、LightGBM、CatBoost 三个模型每天的 Top-K Jaccard 相似度。
4. 设计一个单元测试，验证预测值相同时，程序能够按股票代码稳定排序。
5. 在选股信号中增加 `model_name`、`top_k`、`signal_generated_at` 等元数据，并明确哪些字段来自历史回测模拟，哪些来自实际运行时间。

### 参考答案要点

**第1题：** 真实未来收益在信号生成时不可获得，使用它排序属于直接未来泄漏。

**第2题：** 收盘因子只能在数据可获得之后使用，实际下单必须发生在信号形成之后。

**第3题：** 因为收益标签区间重叠、实际成交时间不同，而且尚未扣除交易成本。

**第4题：** 因为会利用测试集进行策略选择，破坏独立样本外评价。

**第5题：**

$$
w = \frac{1}{5} = 20\%
$$

$$
HHI = 5 \times 0.2^2 = 0.2
$$

**编程题第4题（同分稳定排序）可以这样写：**

```python
def test_tie_break_by_symbol():

    df = pd.DataFrame({
        "trade_date": ["2025-01-02"] * 3,
        "symbol": ["C", "A", "B"],
        "prediction": [0.1, 0.1, 0.1],
    })

    result = select_topk(
        df,
        top_k=2,
    )

    assert result["symbol"].tolist() == [
        "A",
        "B",
    ]
```

---

## 十一、Day32 工程验收

今日验收清单：

- [ ] 理解 Top-K 从预测到排名、再到等权目标权重的流程
- [ ] 理解研究股票池与可交易股票池的区别
- [ ] 理解信号日期与执行日期必须分离
- [ ] 理解不能用 Test 反复挑选最佳 $K$
- [ ] 创建 `src/portfolio/__init__.py`
- [ ] 创建 `src/portfolio/topk_selector.py`
- [ ] 创建 `scripts/generate_topk_signals.py`
- [ ] 创建 `tests/test_topk_selector.py`
- [ ] 自动化测试通过
- [ ] 生成三模型 Top-K 信号文件
- [ ] 生成 `topk_summary.csv` 并检查权重合计与集中度

---

## 十二、Day32 总结

今天，我们完成了一个关键转变：

> 机器学习预测值不再只是评价报告中的一列数字，而是能够生成结构化的股票选择信号。

现在工程的数据流变成：

```text
真实A股数据
     │
     ▼
技术因子 + 财务因子
     │
     ▼
机器学习预测模型
     │
     ▼
未来收益预测
     │
     ▼
股票池资格筛选
     │
     ▼
Top-K排序
     │
     ▼
目标股票与权重
     │
     ▼
选股信号文件
     │
     ▼
后续组合构建与回测
```

今天最重要的一句话：

> 预测正确不等于交易盈利。量化系统必须把模型预测、选股信号、组合权重和真实交易执行分成清晰、可验证的不同环节。

下一课的具体主题，我们继续以最初确定的课程表为准，不再临时改变课程顺序。
