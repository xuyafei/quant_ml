# Day 30：IC、RankIC 与 ICIR——如何科学评价量化因子的预测能力？

## 第二阶段：AI Quant Model（Day21～Day35）

预计学习时间：60～90 分钟。

今天是我们量化机器学习课程中非常重要的一天。

经过 Day21～Day29，我们已经完成了：

- 真实 A 股行情、估值及财务因子的处理。
- 未来 20 期收益标签构建与时间序列切分。
- Linear Regression、Ridge、LightGBM、CatBoost 模型训练。
- 验证集与测试集预测结果保存。
- 初步计算 IC 和 RankIC。

但到目前为止，我们主要是在使用评价指标，还没有真正建立完整的量化因子评价体系。

今天我们要回答一个比“哪个模型更先进”更重要的问题：

> 模型预测的收益率，究竟有没有稳定的股票排序能力？这种能力是偶然出现的，还是能够跨越不同交易日期持续存在？

今天的核心指标是：

$$
\boxed{IC,\quad RankIC,\quad ICIR}
$$

我们还将学习滚动 IC、正 IC 比例、因子方向、截面样本数量，以及 20 期重叠收益标签带来的统计问题。

---

## 一、今天的学习目标

| 模块 | 学习内容 | 完成目标 |
|------|----------|----------|
| 理论1 | IC 的数学原理 | 理解 Pearson 相关系数 |
| 理论2 | RankIC 的数学原理 | 理解 Spearman 秩相关 |
| 理论3 | ICIR | 衡量预测能力的稳定性 |
| 理论4 | 截面样本数量 | 理解为什么少量股票不可靠 |
| 理论5 | 滚动 IC | 观察预测能力是否衰减 |
| 理论6 | 因子方向与显著性 | 避免错误解释负 IC |
| 实践1 | 扩展评价模块 | 计算完整 IC 报告 |
| 实践2 | 三模型横向分析 | 使用相同股票与日期 |
| 实践3 | 可视化 | IC 时间序列与滚动均值 |
| 测试 | 自动化测试 | 验证统计计算正确性 |

今天继续使用现有的 `quant_ml` 工程，不重新下载数据，不重训 Day27～Day29 的模型。

---

## 二、为什么预测收益率不准，模型仍然可能有价值？

假设某一天，模型对五只股票的预测如下：

| 股票 | 预测未来收益 | 真实未来收益 |
|------|--------------|--------------|
| A | 8% | 4% |
| B | 6% | 3% |
| C | 4% | 2% |
| D | 2% | 1% |
| E | 0% | -1% |

模型预测的绝对数值并不准确。

但股票排序完全正确。

如果我们采用 Top-K 选股策略，可能更关心：

$$
\hat{R}_A > \hat{R}_B > \hat{R}_C > \hat{R}_D > \hat{R}_E
$$

是否与真实收益排序一致。

这就是为什么量化选股不能只看 MSE、MAE 和 $R^2$。

不过，这不意味着回归误差没有价值。

如果模型最终要用于仓位优化、收益预测或风险收益比估计，预测值的尺度与校准程度仍然很重要。

RankIC 衡量排序能力，MSE 衡量数值预测误差，两者回答的是不同问题。

---

## 三、IC：信息系数

### 3.1 IC 的定义

IC（Information Coefficient）在我们当前课程中，指某个交易日的股票截面预测值与未来真实收益之间的 Pearson 相关系数。

设交易日为 $t$，股票数量为 $N_t$。

模型预测：

$$
\hat{r}_{1,t},\hat{r}_{2,t},\ldots,\hat{r}_{N_t,t}
$$

未来真实收益：

$$
r_{1,t},r_{2,t},\ldots,r_{N_t,t}
$$

则：

$$
\boxed{
IC_t =
\frac{
\sum_{i=1}^{N_t}(\hat{r}_{i,t}-\overline{\hat{r}}_t)\,(r_{i,t}-\bar{r}_t)
}{
\sqrt{\sum_i(\hat{r}_{i,t}-\overline{\hat{r}}_t)^2}\,
\sqrt{\sum_i(r_{i,t}-\bar{r}_t)^2}
}
}
$$

取值范围：

$$
-1 \leq IC_t \leq 1
$$

| IC | 解释 |
|----|------|
| 接近 +1 | 预测值与真实收益呈很强的正线性相关 |
| 接近 0 | 没有明显的线性相关关系 |
| 接近 -1 | 呈很强的负线性相关 |

需要注意，IC=0 不代表不存在任何预测关系，它只能说明在该截面上没有线性相关。

### 3.2 为什么要每天计算 IC？

因为我们研究的是股票之间的相对收益。

假设 2024 年某天：

- A：预测收益 5%
- B：预测收益 3%
- C：预测收益 1%

我们要判断的是：这一天，模型能否把未来表现更好的股票排在前面。

因此，每个交易日都应该形成一个独立的截面。

```text
2024-01-02 → IC₁
2024-01-03 → IC₂
2024-01-04 → IC₃
...
2024-12-31 → ICₙ
```

然后研究整个 IC 时间序列。

不能把所有日期、所有股票直接拼接后计算一个总相关系数，并把它当作日度截面 IC。

那样会混入日期之间的市场整体涨跌、预测值尺度变化等影响。

---

## 四、RankIC：为什么量化选股更经常关注它？

RankIC 通常使用 Spearman 秩相关系数。

其计算过程可以理解为：

1. 对同一天所有股票的预测值进行排序。
2. 对真实未来收益进行排序。
3. 计算两组排名的 Pearson 相关系数。

数学表达：

$$
\boxed{RankIC_t = Corr\left(Rank(\hat{r}_{i,t}),\, Rank(r_{i,t})\right)}
$$

没有并列排名时，还可以写成：

$$
RankIC_t = 1 - \frac{6\sum_{i=1}^{N_t} d_i^2}{N_t(N_t^2 - 1)}
$$

其中 $d_i$ 是两组排名之差。

存在并列值时，应该使用一般的 Spearman 秩相关计算，而不是直接套用这个简化公式。

### 4.1 IC 和 RankIC 的区别

假设：

| 股票 | 预测值 | 真实收益 |
|------|--------|----------|
| A | 1 | 1% |
| B | 2 | 2% |
| C | 3 | 3% |
| D | 4 | 4% |
| E | 100 | 5% |

预测值与真实收益的排序完全相同。

因此：

$$
RankIC = 1
$$

但由于 E 的预测值异常大，Pearson IC 不再等于 1。

这体现了两种指标的区别：

- IC 更关注线性数值关系；
- RankIC 更关注单调排序关系。

对于我们之后的 Top-K 选股，RankIC 是一个非常重要的评价指标。

但它也不是唯一指标，因为全市场排序良好，不代表最靠前的少量股票一定能获得扣除交易成本后的超额收益。

---

## 五、ICIR：预测能力是否稳定？

IC Mean 衡量平均预测方向与强度。

但它没有告诉我们，这种能力是否稳定。

假设两个模型的每日 IC：

| 日期 | 模型 A | 模型 B |
|------|--------|--------|
| Day1 | 0.04 | 0.30 |
| Day2 | 0.05 | -0.20 |
| Day3 | 0.06 | 0.20 |
| Day4 | 0.05 | -0.10 |
| Day5 | 0.05 | 0.05 |

模型 B 偶尔会出现很高的 IC，但波动也很大。

模型 A 的 IC 虽然不高，却更稳定。

因此，我们引入 ICIR（Information Coefficient Information Ratio）：

$$
\boxed{ICIR = \frac{\overline{IC}}{Std(IC)}}
$$

其中：

$$
\overline{IC} = \frac{1}{T}\sum_{t=1}^{T} IC_t
$$

$$
Std(IC) = \sqrt{\frac{1}{T-1}\sum_{t=1}^{T}(IC_t - \overline{IC})^2}
$$

今天采用样本标准差，即 `ddof=1`。

这里计算的是每个观察期的 ICIR，不做年化。

ICIR 越大，通常意味着相对于 IC 波动，其平均正向预测能力越强。

但要注意：

- ICIR 为负数，意味着平均 IC 为负。
- IC 标准差接近零时，ICIR 可能非常不稳定。
- 只有很少几个有效交易日时，ICIR 没有充分的统计意义。
- 不应把 ICIR 与策略收益的信息比率混为一谈。

---

## 六、20 期收益标签带来的特殊问题

这是今天与普通机器学习课程最不同的地方。

我们 Day23 的标签定义为：

$$
r_{i,t}^{(20)} = \frac{P_{i,t+20}}{P_{i,t}} - 1
$$

这里的 20 是该股票价格序列向后 20 条观测记录；若存在停牌等情况，未必严格对应 20 个市场交易日。

假设连续两个交易日产生标签：

```text
t日标签：
t → t+20

t+1日标签：
t+1 → t+21
```

它们的收益区间高度重叠。

因此：

$$
IC_t,\quad IC_{t+1}
$$

也可能存在显著的时间相关性。

这会带来一个重要后果：

不能把连续每日 IC 当作完全独立的样本，直接使用普通独立样本公式宣称统计显著。

例如：

$$
t = \frac{\overline{IC}}{Std(IC)/\sqrt{T}}
$$

这个普通 t 统计量隐含了较强的独立性假设。

对于重叠 20 期收益标签，通常需要考虑序列相关，例如使用 Newey–West / HAC 标准误、非重叠观察窗口或区块自助法。

今天我们先计算描述性 ICIR，并额外加入一个 HAC 均值检验作为研究辅助。

同时要记住：HAC 可以调整标准误，但不能修复数据泄漏、错误标签或选择偏差。

---

## 七、Day30 正式工程设计

今天不修改 Day27～Day29 的模型训练代码，而是在预测结果之上建立独立的评价层。

```text
quant_ml/
├── src/
│   ├── evaluation.py              # Day27已有，保留
│   └── factor_analysis.py         # 今天新增
│
├── scripts/
│   ├── compare_models.py          # Day29已有
│   └── analyze_ic.py              # 今天新增
│
├── tests/
│   └── test_factor_analysis.py    # 今天新增
│
├── data/
│   └── predictions/
│       ├── linear_validation.parquet
│       ├── lightgbm_validation.parquet
│       ├── catboost_validation.parquet
│       ├── linear_test.parquet
│       ├── lightgbm_test.parquet
│       └── catboost_test.parquet
│
└── reports/
    └── ic_analysis/
        ├── validation_daily_ic.csv
        ├── validation_summary.csv
        ├── validation_rolling_ic.csv
        ├── validation_ic.png
        ├── test_daily_ic.csv
        ├── test_summary.csv
        ├── test_rolling_ic.csv
        └── test_ic.png
```

本次实现有几个工程要求：

1. 不重新训练模型。
2. 复用 Day27～Day29 已保存的真实预测结果。
3. 三个模型在同一批股票和交易日期上计算指标。
4. 对样本数量不足的日期，不伪造 IC。
5. 不用测试集结果重新选择模型参数。
6. 区分普通 ICIR 与考虑时间相关性的统计检验。

### 7.1 为什么要新增 `factor_analysis.py`？

Day27 的 `src/evaluation.py` 已经可以计算每日 IC 和 RankIC。

今天我们希望在它的基础上扩展：

```text
calculate_ic_summary()
calculate_rolling_ic()
calculate_ic_hac()
```

这样职责更加清晰：

| 模块 | 主要职责 |
|------|----------|
| `evaluation.py` | 基础回归指标、每日截面相关系数 |
| `factor_analysis.py` | ICIR、滚动统计、稳定性分析 |
| `analyze_ic.py` | 加载预测结果、生成研究报告 |

---

## 八、【正式工程代码】`src/factor_analysis.py`

创建文件：

```text
src/factor_analysis.py
```

完整代码：

```python
# ============================================================
# Day30：因子评价体系 —— IC / RankIC / ICIR / 滚动统计 / HAC
# 职责：在每日截面相关系数之上，做稳定性与时间相关分析
# 注意：不重新训练模型，只消费 Day27～Day29 的预测结果
# ============================================================

from __future__ import annotations

import numpy as np
import pandas as pd

from scipy.stats import norm


def calculate_ic_summary(
    daily_ic: pd.DataFrame,
    column: str = "rank_ic",
) -> dict:
    """
    对每日 IC / RankIC 进行统计汇总。

    约定：
    - ICIR 不年化
    - 标准差使用 ddof=1
    - NaN 不参与统计
    """

    if column not in daily_ic.columns:
        raise ValueError(
            f"缺少字段：{column}"
        )

    values = pd.to_numeric(
        daily_ic[column],
        errors="coerce",
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    ).dropna()

    count = len(values)

    if count == 0:
        return {
            "count": 0,
            "mean": np.nan,
            "std": np.nan,
            "icir": np.nan,
            "positive_ratio": np.nan,
            "negative_ratio": np.nan,
            "median": np.nan,
        }

    mean = float(values.mean())

    std = (
        float(values.std(ddof=1))
        if count >= 2
        else np.nan
    )

    # 常数序列的均值舍入可能使计算出的标准差略大于零。
    if count >= 2 and values.eq(values.iloc[0]).all():
        std = 0.0

    if np.isfinite(std) and std > 0:
        icir = mean / std
    else:
        icir = np.nan

    return {
        "count": count,
        "mean": mean,
        "std": std,
        "icir": icir,
        "positive_ratio": float(
            (values > 0).mean()
        ),
        "negative_ratio": float(
            (values < 0).mean()
        ),
        "median": float(values.median()),
    }


def calculate_rolling_ic(
    daily_ic: pd.DataFrame,
    window: int = 20,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """
    计算滚动 IC / RankIC 均值及滚动 ICIR。

    window 代表有效交易日观察窗口，
    并不自动等于自然日数量。
    """

    if window < 2:
        raise ValueError(
            "window至少为2"
        )

    if min_periods is None:
        min_periods = window

    if not 2 <= min_periods <= window:
        raise ValueError(
            "min_periods必须在2到window之间"
        )

    required = [
        "trade_date",
        "ic",
        "rank_ic",
    ]

    missing = [
        c for c in required
        if c not in daily_ic.columns
    ]

    if missing:
        raise ValueError(
            f"缺少字段：{missing}"
        )

    result = daily_ic.copy()

    result["trade_date"] = pd.to_datetime(
        result["trade_date"]
    )

    if result["trade_date"].duplicated().any():
        raise ValueError(
            "每日IC数据存在重复日期"
        )

    result = result.sort_values(
        "trade_date"
    ).reset_index(drop=True)

    for column in ["ic", "rank_ic"]:

        series = pd.to_numeric(
            result[column],
            errors="coerce",
        ).replace(
            [np.inf, -np.inf],
            np.nan,
        )

        rolling = series.rolling(
            window=window,
            min_periods=min_periods,
        )

        mean = rolling.mean()
        std = rolling.std(ddof=1)

        result[f"{column}_rolling_mean"] = mean

        result[f"{column}_rolling_icir"] = (
            mean / std.where(std > 0)
        )

    return result


def calculate_ic_hac(
    daily_ic: pd.DataFrame,
    column: str = "rank_ic",
    max_lags: int = 19,
) -> dict:
    """
    对 IC 均值进行 Newey-West / HAC 检验。

    使用 Bartlett 核及指定滞后阶数。

    仅用于研究性统计分析，不保证
    处理了所有市场依赖或多重检验问题。
    """

    if max_lags < 0:
        raise ValueError(
            "max_lags不能为负"
        )

    if column not in daily_ic.columns:
        raise ValueError(
            f"缺少字段：{column}"
        )

    df = daily_ic[
        ["trade_date", column]
    ].copy()

    df["trade_date"] = pd.to_datetime(
        df["trade_date"]
    )

    if df["trade_date"].duplicated().any():
        raise ValueError(
            "IC数据存在重复交易日期"
        )

    df = df.sort_values("trade_date")

    values = pd.to_numeric(
        df[column],
        errors="coerce",
    ).to_numpy(dtype=float)

    # HAC 要求等间隔观察序列。
    # 缺失 IC 日期不应简单压缩后视为连续。
    if not np.isfinite(values).all():
        return {
            "hac_t": np.nan,
            "hac_pvalue": np.nan,
            "hac_se": np.nan,
            "hac_lags": np.nan,
        }

    n = len(values)

    if n < 3 or max_lags >= n:
        return {
            "hac_t": np.nan,
            "hac_pvalue": np.nan,
            "hac_se": np.nan,
            "hac_lags": np.nan,
        }

    centered = values - values.mean()

    gamma0 = (
        np.dot(centered, centered) / n
    )

    long_run_var = gamma0

    for lag in range(1, max_lags + 1):

        gamma = (
            np.dot(
                centered[lag:],
                centered[:-lag],
            ) / n
        )

        weight = (
            1 - lag / (max_lags + 1)
        )

        long_run_var += (
            2 * weight * gamma
        )

    if long_run_var <= 0:
        return {
            "hac_t": np.nan,
            "hac_pvalue": np.nan,
            "hac_se": np.nan,
            "hac_lags": max_lags,
        }

    se = np.sqrt(long_run_var / n)

    t_value = float(
        values.mean() / se
    )

    # 大样本正态近似，双侧检验
    pvalue = float(
        2 * norm.sf(abs(t_value))
    )

    return {
        "hac_t": t_value,
        "hac_pvalue": pvalue,
        "hac_se": float(se),
        "hac_lags": max_lags,
    }
```

### 8.1 这段代码有三个需要理解的地方

第一，ICIR 不做年化。

我们今天定义：

$$
ICIR = \frac{Mean(IC_t)}{Std(IC_t)}
$$

不直接乘以 $\sqrt{252}$。

因为我们的 20 期收益标签存在重叠，简单年化容易产生误导。

第二，滚动 ICIR 不是策略收益的信息比率。

它衡量的是模型截面相关性的稳定性，而不是资金净值的风险调整收益。

第三，HAC 检验不是万能的。

这里默认使用 `max_lags=19`，是根据 20 期标签重叠问题设置的一个研究起点，并非经过数据驱动确定的最优滞后阶数。

更严格的做法是检查 IC 序列自相关，并比较不同滞后阶数下的统计结果。

此外，如果每日 IC 存在缺失日期，上面代码会拒绝直接计算 HAC，以避免把不连续观察压缩成连续序列。后续正式研究可以建立完整的市场交易日历，再明确处理缺失观察。

---

## 九、【工程入口代码】生成完整 IC 研究报告

创建：

```text
scripts/analyze_ic.py
```

我们使用三个模型的预测结果，先对齐股票与交易日期，再计算指标。

为了避免以前出现过的股票数量不匹配问题，今天把 `MIN_STOCKS` 设为显式研究参数，而不是隐藏在函数内部。

建议：

- 教学功能测试可以使用 2～3 只股票。
- 正式截面研究至少应使用足够广泛的股票池。
- `MIN_STOCKS=30` 只是本课的初始过滤门槛，不是统计可靠性的充分保证。

代码如下：

```python
# ============================================================
# Day30：IC 研究报告入口
# 读取三模型共同预测样本 → 日度 IC → 滚动统计 → HAC → 图表
# ============================================================

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation import calculate_daily_ic

from src.factor_analysis import (
    calculate_ic_summary,
    calculate_rolling_ic,
    calculate_ic_hac,
)


PREDICTION_DIR = Path("data/predictions")
OUTPUT_DIR = Path("reports/ic_analysis")

MODELS = [
    "linear",
    "lightgbm",
    "catboost",
]

LABEL = "label_return_20d"

MIN_STOCKS = 30
ROLLING_WINDOW = 20
HAC_LAGS = 19


def load_common_predictions(dataset: str):
    """把三个模型的预测按 symbol + trade_date 内连接对齐。"""

    merged = None

    for model_name in MODELS:

        path = (
            PREDICTION_DIR
            / f"{model_name}_{dataset}.parquet"
        )

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_parquet(path)

        required = [
            "symbol",
            "trade_date",
            "prediction",
            LABEL,
        ]

        missing = [
            c for c in required
            if c not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{path}缺少字段：{missing}"
            )

        df = df[required].copy()

        df["symbol"] = df[
            "symbol"
        ].astype(str)

        df["trade_date"] = pd.to_datetime(
            df["trade_date"]
        )

        if df.duplicated(
            ["symbol", "trade_date"]
        ).any():
            raise ValueError(
                f"{path}存在重复股票日期"
            )

        df = df.rename(
            columns={
                "prediction": f"pred_{model_name}",
                LABEL: f"label_{model_name}",
            }
        )

        if merged is None:
            merged = df
        else:
            merged = merged.merge(
                df,
                on=["symbol", "trade_date"],
                how="inner",
                validate="one_to_one",
            )

    if merged is None or merged.empty:
        raise ValueError(
            f"{dataset}没有共同评价样本"
        )

    # 三个模型必须共享同一套真实标签
    reference = merged[
        "label_linear"
    ].to_numpy(dtype=float)

    if not np.isfinite(reference).all():
        raise ValueError(
            "共同样本中存在无效真实标签"
        )

    for model_name in MODELS[1:]:

        other = merged[
            f"label_{model_name}"
        ].to_numpy(dtype=float)

        if not np.allclose(
            reference,
            other,
            rtol=1e-10,
            atol=1e-12,
            equal_nan=False,
        ):
            raise ValueError(
                f"{model_name}的标签与Linear不一致"
            )

    for model_name in MODELS:

        prediction = merged[
            f"pred_{model_name}"
        ].to_numpy(dtype=float)

        if not np.isfinite(prediction).all():
            raise ValueError(
                f"{model_name}存在无效预测值"
            )

    return merged


def plot_ic(daily_df, dataset):
    """画每日 RankIC 与滚动均值对比图。"""

    fig, axes = plt.subplots(
        2, 1,
        figsize=(13, 8),
        sharex=True,
    )

    for model_name in MODELS:

        df = daily_df[
            daily_df["model"] == model_name
        ].sort_values("trade_date")

        axes[0].plot(
            df["trade_date"],
            df["rank_ic"],
            alpha=0.55,
            label=model_name,
        )

        axes[1].plot(
            df["trade_date"],
            df["rank_ic_rolling_mean"],
            label=model_name,
        )

    axes[0].axhline(
        0,
        color="gray",
        linestyle="--",
    )

    axes[1].axhline(
        0,
        color="gray",
        linestyle="--",
    )

    axes[0].set_title(
        f"{dataset}: Daily RankIC"
    )

    axes[1].set_title(
        f"{dataset}: Rolling RankIC Mean"
    )

    axes[0].set_ylabel("RankIC")
    axes[1].set_ylabel("Rolling Mean")

    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / f"{dataset}_ic.png",
        dpi=160,
    )

    plt.close(fig)


def analyze_dataset(dataset):
    """对 validation 或 test 生成完整 IC 报告。"""

    merged = load_common_predictions(
        dataset
    )

    daily_results = []
    rolling_results = []
    summary_results = []

    for model_name in MODELS:

        prediction_col = (
            f"pred_{model_name}"
        )

        frame = merged[
            [
                "trade_date",
                prediction_col,
                "label_linear",
            ]
        ].rename(
            columns={
                prediction_col: "prediction",
                "label_linear": LABEL,
            }
        )

        # 保留完整的日期轴。
        # 股票数不足或相关系数不可计算时记 NaN。
        all_dates = pd.DataFrame({
            "trade_date": sorted(
                merged["trade_date"].unique()
            )
        })

        daily = calculate_daily_ic(
            frame,
            prediction_col="prediction",
            label_col=LABEL,
            min_stocks=MIN_STOCKS,
        )

        daily = all_dates.merge(
            daily,
            on="trade_date",
            how="left",
            validate="one_to_one",
        )

        daily["model"] = model_name
        daily["dataset"] = dataset

        rolling = calculate_rolling_ic(
            daily,
            window=ROLLING_WINDOW,
        )

        rank_summary = calculate_ic_summary(
            daily,
            column="rank_ic",
        )

        ic_summary = calculate_ic_summary(
            daily,
            column="ic",
        )

        hac = calculate_ic_hac(
            daily,
            column="rank_ic",
            max_lags=HAC_LAGS,
        )

        summary_results.append({
            "dataset": dataset,
            "model": model_name,
            "common_samples": len(merged),
            "total_dates": len(all_dates),
            "ic_days": ic_summary["count"],
            "ic_mean": ic_summary["mean"],
            "ic_std": ic_summary["std"],
            "icir": ic_summary["icir"],
            "rank_ic_days": rank_summary["count"],
            "rank_ic_mean": rank_summary["mean"],
            "rank_ic_std": rank_summary["std"],
            "rank_icir": rank_summary["icir"],
            "rank_ic_positive_ratio": (
                rank_summary["positive_ratio"]
            ),
            "rank_ic_median": (
                rank_summary["median"]
            ),
            **hac,
        })

        daily_results.append(daily)
        rolling_results.append(rolling)

    daily_df = pd.concat(
        daily_results,
        ignore_index=True,
    )

    rolling_df = pd.concat(
        rolling_results,
        ignore_index=True,
    )

    summary_df = pd.DataFrame(
        summary_results
    )

    daily_df.to_csv(
        OUTPUT_DIR
        / f"{dataset}_daily_ic.csv",
        index=False,
        encoding="utf-8-sig",
    )

    rolling_df.to_csv(
        OUTPUT_DIR
        / f"{dataset}_rolling_ic.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary_df.to_csv(
        OUTPUT_DIR
        / f"{dataset}_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    plot_ic(
        rolling_df,
        dataset,
    )

    print(f"\n{dataset} IC分析结果：")

    print(
        summary_df.to_string(index=False)
    )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    analyze_dataset("validation")
    analyze_dataset("test")

    print("\nIC研究报告已生成。")


if __name__ == "__main__":
    main()
```

### 9.1 运行程序

```bash
python -m scripts.analyze_ic
```

程序会读取：

```text
data/predictions/linear_validation.parquet
data/predictions/lightgbm_validation.parquet
data/predictions/catboost_validation.parquet
```

以及对应的测试集预测文件。

然后生成完整研究报告。

### 9.2 为什么我们不自动降低 `MIN_STOCKS`？

之前的课程出现过一个问题：下载的股票数量与评价函数的最小股票数量不一致。

今天不再通过偷偷降低门槛来解决。

假设你的股票池有 500 只股票，但某一天只有 12 只有效预测：

```text
2025-03-10
有效股票数：12
```

如果正式研究要求至少 30 只股票，那么当天就应该记录为无效 IC 日期。

这比强行计算一个不稳定的 RankIC 更合理。

如果你仍然使用较小的教学股票池，可以明确把：

```python
MIN_STOCKS = 30
```

改成：

```python
MIN_STOCKS = 3
```

但需要把它视为功能验证模式，而不是正式因子有效性研究。

还有一个实现细节：Day27 的 `calculate_daily_ic()` 需要能够返回包含 `trade_date`、`ic`、`rank_ic`、`stock_count` 的 DataFrame，包括在所有日期均不满足门槛时返回空表。若你已经修改了该函数的返回字段，应在入口中相应适配，而不是猜测字段。

---

## 十、如何阅读生成的报告？

我们重点关注：

```text
reports/ic_analysis/validation_summary.csv
```

以及：

```text
reports/ic_analysis/test_summary.csv
```

假设结果如下。

以下均为教学示例，并非你的真实回测结果。

| 模型 | RankIC Mean | RankIC Std | RankICIR | 正 RankIC 比例 |
|------|-------------|------------|----------|----------------|
| Linear | 0.025 | 0.120 | 0.208 | 57% |
| LightGBM | 0.045 | 0.135 | 0.333 | 63% |
| CatBoost | 0.041 | 0.110 | 0.373 | 65% |

这里出现一个有意思的现象：

LightGBM 的平均 RankIC 最高，但 CatBoost 的 RankICIR 更高。

这意味着：

- LightGBM 的平均排序相关性更强。
- CatBoost 的相关性相对于自身波动更稳定。
- 仅凭这张表还不能判断哪个模型能够创造更高的实盘收益。

我们可以把它们可视化（自行查看生成的 `validation_ic.png` / `test_ic.png`）。

注意：图中两个指标的数值尺度不同，只适合观察相对差异，不应将柱高直接理解为相同经济含义。

---

## 十一、滚动 RankIC：发现模型失效

假设某个模型的 RankIC 时间序列如下（见 `*_ic.png` 中的滚动均值子图）。

从图上可以观察到：

前几个月模型有正向预测能力，之后逐渐衰减，甚至变为负值。

可能的原因包括：

- 市场风格发生变化。
- 某些因子失效。
- 训练数据不再代表当前市场。
- 股票池或数据质量发生变化。
- 模型学习了只在特定时期有效的历史规律。

但仅凭滚动 RankIC 下降，不能直接断言发生了结构性变化。

还需要进一步检验，并结合交易成本、行业暴露和市场环境分析。

### 11.1 滚动窗口长度如何选择？

常见研究窗口包括：

| 窗口 | 特点 |
|------|------|
| 20 个有效观察日 | 灵敏，但噪声较大 |
| 60 个有效观察日 | 相对平衡 |
| 120 个有效观察日 | 更平滑，但反应较慢 |

注意：滚动 20 个观察日的 IC 均值，不等于未来 20 期收益标签本身。

这是两个不同维度。

---

## 十二、负 IC 是不是意味着因子无效？

不一定。

假设一个因子的 RankIC 长期稳定在：

$$
RankIC = -0.06
$$

它意味着因子值越高，未来收益排名可能越低。

如果这是一个稳定、可重复、在独立样本外仍成立的关系，那么可以研究反向使用：

$$
Factor' = -Factor
$$

反向后：

$$
RankIC(Factor', R) = -RankIC(Factor, R)
$$

但有一个重要约束：

不能先看到测试集 RankIC 为负，再临时反转因子，并声称测试集表现很好。

正确做法是使用训练集和验证集确定因子方向，然后冻结规则，再进入测试集。

例如：

```python
factor_direction = -1
```

应当是在测试之前确定的。

这与我们前面反复强调的模型选择原则完全一致。

---

## 十三、【自动化测试】`tests/test_factor_analysis.py`

今天的测试不能只检查程序是否运行，还要检查统计公式是否正确。

创建：

```text
tests/test_factor_analysis.py
```

```python
# ============================================================
# Day30：factor_analysis 单元测试
# 目标：验证 ICIR / 滚动统计 / HAC 的数值约定，而不是只测“能跑”
# ============================================================

import numpy as np
import pandas as pd
import pytest

from src.factor_analysis import (
    calculate_ic_summary,
    calculate_rolling_ic,
    calculate_ic_hac,
)


def test_ic_summary():

    df = pd.DataFrame({
        "rank_ic": [
            0.1,
            0.2,
            0.3,
            0.4,
        ]
    })

    result = calculate_ic_summary(df)

    assert result["count"] == 4

    assert result["mean"] == pytest.approx(
        0.25
    )

    expected_std = np.std(
        [0.1, 0.2, 0.3, 0.4],
        ddof=1,
    )

    assert result["std"] == pytest.approx(
        expected_std
    )

    assert result["icir"] == pytest.approx(
        0.25 / expected_std
    )

    assert result["positive_ratio"] == 1.0


def test_empty_ic():

    df = pd.DataFrame({
        "rank_ic": [
            np.nan,
            np.nan,
        ]
    })

    result = calculate_ic_summary(df)

    assert result["count"] == 0

    assert np.isnan(result["icir"])


def test_constant_ic():

    df = pd.DataFrame({
        "rank_ic": [
            0.1,
            0.1,
            0.1,
        ]
    })

    result = calculate_ic_summary(df)

    assert result["std"] == pytest.approx(
        0.0,
        abs=1e-12,
    )

    assert np.isnan(result["icir"])


def test_rolling_ic():

    df = pd.DataFrame({
        "trade_date": pd.date_range(
            "2025-01-01",
            periods=5,
        ),
        "ic": [
            0.1, 0.2, 0.3, 0.4, 0.5
        ],
        "rank_ic": [
            0.2, 0.3, 0.4, 0.5, 0.6
        ],
    })

    result = calculate_rolling_ic(
        df,
        window=3,
    )

    assert np.isnan(
        result.loc[
            0,
            "rank_ic_rolling_mean",
        ]
    )

    assert result.loc[
        2,
        "rank_ic_rolling_mean",
    ] == pytest.approx(0.3)


def test_hac_insufficient_samples():

    df = pd.DataFrame({
        "trade_date": pd.date_range(
            "2025-01-01",
            periods=3,
        ),
        "rank_ic": [
            0.1, 0.2, 0.3
        ],
    })

    result = calculate_ic_hac(
        df,
        max_lags=19,
    )

    assert np.isnan(result["hac_t"])


def test_hac_valid_series():

    rng = np.random.default_rng(42)

    df = pd.DataFrame({
        "trade_date": pd.bdate_range(
            "2025-01-01",
            periods=100,
        ),
        "rank_ic": (
            rng.normal(
                0.03,
                0.1,
                size=100,
            )
        ),
    })

    result = calculate_ic_hac(
        df,
        max_lags=5,
    )

    assert np.isfinite(result["hac_t"])
    assert np.isfinite(result["hac_se"])
    assert 0 <= result["hac_pvalue"] <= 1
```

执行：

```bash
pytest -q tests/test_factor_analysis.py
```

然后执行：

```bash
python -m scripts.analyze_ic
```

最后检查：

```bash
ls reports/ic_analysis
```

需要注意：上面的 HAC 测试只验证数值计算。正式统计分析还要确认交易日期是否构成完整、连续的市场交易日观察序列。`pd.bdate_range` 也不能替代包含中国法定休市日的 A 股交易日历。

---

## 十四、进一步理解：IC 高，就一定能赚钱吗？

答案是：不一定。

IC 衡量的是预测值与未来收益之间的相关性。

但量化策略真正能否盈利，还取决于：

| 研究问题 | IC 能否直接回答？ |
|----------|-------------------|
| 模型是否具有截面排序能力？ | 可以提供证据 |
| Top-K 股票是否有超额收益？ | 不能直接确定 |
| 扣除手续费后能否盈利？ | 不能 |
| 换手率是否过高？ | 不能 |
| 是否集中在某个行业？ | 不能 |
| 是否暴露于小市值或高波动风险？ | 不能 |
| 是否能在涨停、停牌等条件下成交？ | 不能 |

举个例子。

假设某模型 RankIC 长期为正，但它偏好的股票都是流动性较差的小市值股票。

理论收益可能很好，但实际交易可能出现：

- 买入冲击成本较高。
- 大量换手吞噬收益。
- 无法按回测价格成交。
- 市场风格切换时集中回撤。

因此，我们后续还必须从预测研究进入组合构建与交易回测。

---

## 十五、今日高质量练习题

### 理论题

**题1：** 为什么在多股票量化选股中，通常按交易日期分别计算 IC，而不是把全部日期拼接起来计算一次相关系数？

**题2：** IC=0 是否意味着模型完全没有预测能力？请从线性相关和非线性关系的角度解释。

**题3：** 为什么 RankIC 对预测值的严格单调变换不敏感？

**题4：** 两个模型的平均 RankIC 都为 0.04，但标准差分别为 0.10 和 0.20。它们的 RankICIR 分别是多少？

**题5：** 如果某个因子的 RankIC 长期为负，我们是否应该立即反向使用？为什么？

**题6：** 为什么使用未来 20 期收益标签时，连续每日 IC 不能简单看成相互独立？

### 编程题

**题7：** 实现一个 IC 方向诊断函数。

输入每日 IC，输出平均 IC、正 IC 比例以及方向建议。

要求：只能根据训练集或验证集确定方向，不能根据测试集自动反转。

**题8：** 计算 60 期滚动 RankIC。

复用今天的：

```python
calculate_rolling_ic()
```

把窗口设置为 60，并观察不同模型的滚动表现。

**题9：** 增加样本覆盖率统计。

统计每个交易日：

- 原始股票数量
- 有效预测数量
- 有效预测占比
- 是否满足 `MIN_STOCKS`

思考有效样本过少是否会影响 RankIC 的解释。

**题10：** 比较不同 ICIR 统计窗口。

分别计算：

- 20 期
- 60 期
- 120 期

的滚动 ICIR。

观察模型稳定性结论是否发生变化。

---

## 十六、练习参考答案

### 理论题答案

| 题目 | 答案 |
|------|------|
| 1 | 因为研究目标是每个交易日股票之间的相对预测能力，跨日期拼接会混入时间维度影响 |
| 2 | 不意味着完全没有预测能力，可能存在非线性或其他形式的依赖 |
| 3 | 严格单调递增变换保持排序，因此 Spearman 相关系数不变 |
| 4 | 分别为 0.4 和 0.2 |
| 5 | 不能，应在合法训练或验证阶段确认方向稳定性，再冻结规则 |
| 6 | 相邻 20 期收益标签高度重叠，导致每日 IC 可能存在序列相关 |

### 题7：因子方向诊断

```python
import numpy as np
import pandas as pd


def diagnose_direction(
    daily_ic: pd.DataFrame,
    column: str = "rank_ic",
):
    """
    仅用于训练/验证阶段的方向诊断。
    禁止用测试集结果自动反转后再宣称样本外成功。
    """

    values = daily_ic[column].dropna()

    if values.empty:
        return {
            "mean_ic": np.nan,
            "positive_ratio": np.nan,
            "direction": 0,
        }

    mean_ic = values.mean()

    direction = (
        1 if mean_ic > 0
        else -1 if mean_ic < 0
        else 0
    )

    return {
        "mean_ic": float(mean_ic),
        "positive_ratio": float(
            (values > 0).mean()
        ),
        "direction": direction,
    }
```

这个函数只是提供方向诊断，不代表统计显著性已经得到验证。实际使用时，必须限定输入为允许参与模型选择的数据集。

### 题8：60 期滚动 RankIC

```python
import pandas as pd

from src.factor_analysis import (
    calculate_rolling_ic,
)


df = pd.read_csv(
    "reports/ic_analysis/validation_daily_ic.csv"
)

lightgbm = df[
    df["model"] == "lightgbm"
].copy()

result = calculate_rolling_ic(
    lightgbm,
    window=60,
)

print(
    result[
        [
            "trade_date",
            "rank_ic_rolling_mean",
            "rank_ic_rolling_icir",
        ]
    ].tail(10)
)
```

### 题9：有效样本覆盖率

```python
import pandas as pd


def calculate_coverage(
    df: pd.DataFrame,
    prediction_col: str = "prediction",
    label_col: str = "label_return_20d",
):
    """
    粗略覆盖率统计。
    正式研究应以当日可投资股票池为分母，并排除 inf / -inf。
    """

    data = df.copy()

    data["valid"] = (
        data[prediction_col].notna()
        & data[label_col].notna()
    )

    result = data.groupby(
        "trade_date"
    ).agg(
        total_stocks=("symbol", "size"),
        valid_stocks=("valid", "sum"),
    )

    result["coverage"] = (
        result["valid_stocks"]
        / result["total_stocks"]
    )

    return result.reset_index()
```

注意，正式使用时还要排除 `inf`、`-inf`，并以同一天真实可投资股票池作为覆盖率分母。仅用已经进入预测文件的股票作为分母，可能高估覆盖率。

---

## 十七、Day30 总结

今天，我们终于建立了一个比简单回归指标更加符合量化选股研究需求的评价体系。

现在模型评价可以分成三个层次：

```text
回归误差（MSE / MAE / R²）
          ↓
截面相关性（IC / RankIC / ICIR）
          ↓
可投资性（分层收益 / Top-K / 交易成本）← Day31 起
```

但我们还没有回答最后一个问题：

> 如果一个模型能够把未来表现更好的股票排在前面，如何把这种预测能力转化为真实的组合收益？

这就需要从因子评价走向投资组合研究。

今天最重要的一句话：

> 优秀的量化模型，不是偶尔预测正确，而是在严格的样本外环境中，持续表现出可验证的预测能力。

---

## 下一课：Day31——因子分层与 Q1～Q5 组合分析

我们将正式学习：

- 按预测因子把股票划分为五组。
- Q1～Q5 的未来收益表现。
- 多空组合 Q5−Q1。
- 单调性检验。
- 分层收益曲线。
- 为什么高 RankIC 不一定带来优秀的 Top-K 收益。
- 如何在 `quant_ml` 中建立因子分层研究模块。

Day31 将是我们从统计预测能力走向可投资性研究的第一步。
