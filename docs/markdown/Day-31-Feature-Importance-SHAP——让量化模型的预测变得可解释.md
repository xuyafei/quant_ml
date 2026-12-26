# Day 31：Feature Importance / SHAP——让量化模型的预测变得可解释

## 第二阶段：AI Quant Model（Day21～Day35）

预计学习时间：60～90 分钟。

今天我们不再训练新的模型，而是研究：

> 模型为什么认为某只股票未来 20 期的收益更高？究竟是 PE、ROE、动量，还是波动率推动了这个预测？

我们会使用三种方法：

| 方法 | 核心问题 | 适用范围 |
|------|----------|----------|
| Model-native Importance | 模型训练时哪些特征贡献较大？ | LightGBM、CatBoost |
| Permutation Importance | 打乱某个特征后，模型表现下降多少？ | 各类模型 |
| SHAP | 某个特征如何推动某只股票的预测？ | 本课重点研究树模型 |

今天最终交付：

```text
quant_ml/
├── src/
│   └── explainability.py
├── scripts/
│   └── analyze_feature_importance.py
├── tests/
│   └── test_explainability.py
└── reports/
    └── explainability/
        ├── native_importance.csv
        ├── permutation_importance.csv
        ├── shap_importance.csv
        ├── shap_values.parquet
        ├── shap_summary.png
        └── shap_waterfall.png
```

---

## 一、为什么量化模型必须研究可解释性？

Day27 的线性回归模型：

$$
\hat{r} = \beta_0 + \beta_1 PE + \beta_2 PB + \beta_3 ROE + \cdots
$$

我们能够通过系数判断每个因子的线性作用方向。

但 LightGBM 和 CatBoost 不同。

它们会学习大量条件判断，例如：

```text
如果 ROE 较高
    且 PE 较低
    且20期动量为正
那么提高预测收益

如果波动率较高
    且成交额异常
那么降低预测收益
```

实际树模型的决策过程比这个例子复杂得多。

我们不能只看：

```text
股票A：预测收益 0.035
股票B：预测收益 0.012
```

还希望知道为什么。

这不仅是模型解释问题，也是量化研究中的风险控制问题。

假如一个模型主要依赖 `momentum_20_zscore`，那么它可能对市场动量风格变化较敏感。

假如模型过度依赖某个估值因子，也需要研究该因子在不同市场环境下的稳定性。

不过必须明确：

> 模型可解释性解释的是模型的计算行为，不等于证明股票未来上涨的真实经济原因。

---

## 二、第一种方法：模型原生特征重要性

### 2.1 LightGBM 的 Split Importance

统计某个特征被用于树节点分裂的次数。

例如：

| 因子 | Split 次数（示例） |
|------|--------------------|
| momentum_20 | 152 |
| roe | 105 |
| volatility_20 | 89 |
| pe | 72 |

这说明 `momentum_20` 被用于分裂的次数最多。

但次数多，不代表它带来的损失改善最大。

### 2.2 LightGBM 的 Gain Importance

统计使用该因子进行分裂时，目标函数的累计改善量。

$$
Importance_j = \sum_{s:\, feature(s)=j} Gain(s)
$$

这可以回答：

> 模型在训练过程中，哪些因子的分裂带来了较大的损失下降？

但它也存在局限：

- 相关特征可能互相替代。
- 特征重要性受模型参数影响。
- 训练集重要，不代表样本外仍然重要。
- 高重要性不意味着因果关系。

### 2.3 CatBoost 的特征重要性

Day29 中：

```python
model.get_feature_importance()
```

对于普通回归模型，默认通常返回 PredictionValuesChange。

它衡量特征对预测值变化的贡献程度。

因此，不能直接比较：

```text
LightGBM Gain = 300
CatBoost Importance = 25
```

因为它们不是同一个度量尺度。

---

## 三、第二种方法：Permutation Importance

Permutation Importance（置换重要性）的思想非常直观。

假设我们已经训练好 LightGBM。

在验证集上计算原始 RankIC：

$$
RankIC_{\text{original}} = 0.055
$$

然后将 PE 因子的数值随机打乱，再次预测：

$$
RankIC_{\text{permuted PE}} = 0.030
$$

那么：

$$
\boxed{Importance_{PE} = 0.055 - 0.030 = 0.025}
$$

说明打乱 PE 后，模型的平均 RankIC 下降了 0.025。

这为 PE 对模型预测表现的贡献提供了证据。

但它不意味着 PE 对未来收益具有独立的因果作用。

### 3.1 为什么今天采用“按交易日打乱”？

这是一个重要的量化工程细节。

我们的因子是按日截面标准化的：

```text
2025-01-02：全部股票的PE_Z
2025-01-03：全部股票的PE_Z
...
```

如果把所有日期混在一起随机打乱，可能破坏原本的日期分布结构。

所以今天我们采用：

> 在每个交易日内部，随机打乱同一个因子的股票对应值。

这样可以保留每一天该因子的边际分布，同时破坏它与股票及其他因子的对应关系。

但如果特征高度相关，打乱一个特征也可能产生不现实的特征组合。这是 Permutation Importance 的固有限制之一。

### 3.2 为什么不能在 Test 上反复做特征筛选？

因为我们会根据重要性结果决定是否保留因子。

这已经属于模型选择。

因此，今天：

- 使用 Validation 研究特征重要性。
- Test 只用于已经冻结的模型及研究方案的独立报告。
- 不依据 Test SHAP 或重要性排名反复修改模型。

---

## 四、第三种方法：SHAP

SHAP 的全称是：

**SHapley Additive exPlanations**。

它借鉴了合作博弈论中的 Shapley Value。

基本思想是：

把模型预测相对于一个基准值的变化，分配给各个特征。

对于某只股票：

$$
\boxed{f(x) = E[f(X)] + \sum_{j=1}^{M} \phi_j}
$$

其中：

- $f(x)$：模型对该股票的预测值。
- $E[f(X)]$：解释器定义的基准预测值。
- $\phi_j$：第 $j$ 个特征的 SHAP 贡献。

举一个教学示例：模型预测 = 基准值 + 各因子 SHAP 贡献之和。

这比简单的特征重要性更进一步。

因为它不仅告诉我们 ROE 很重要，还能告诉我们：

> 对于当前这只股票，ROE 对模型预测是正向贡献还是负向贡献。

注意：SHAP 正贡献表示提高模型输出，并不表示该特征必然提高真实未来收益。

---

## 五、SHAP 的数学原理

对于 $M$ 个特征，第 $j$ 个特征的 Shapley Value 可写为：

$$
\phi_j =
\sum_{S \subseteq F \setminus \{j\}}
\frac{|S|!\,(M-|S|-1)!}{M!}
\left[ v(S \cup \{j\}) - v(S) \right]
$$

其中：

- $F$：全部特征集合。
- $S$：不包含特征 $j$ 的一个子集。
- $v(S)$：特征集合 $S$ 对预测的价值函数。

它考虑某个特征在不同特征组合中的边际贡献，然后进行加权平均。

对于七个因子，直接枚举全部组合还可以理解。

但如果有数百个因子，直接计算的成本就非常高。

因此，针对树模型，有专门的 TreeSHAP 算法提高计算效率。

### 5.1 SHAP 的局限

这里要理解两个概念：

- **Interventional SHAP**：通过指定背景样本，采用干预式特征处理假设进行解释。
- **Tree-path-dependent SHAP**：利用树结构中的训练样本路径统计定义解释背景。

两者可能得到不同的 SHAP 值。

尤其在 PE、PB、ROE、动量等因子存在相关性时，SHAP 贡献会依赖特征依赖关系的处理假设。

因此：

> SHAP 不是唯一客观的因果贡献分解，而是在特定解释假设下，对模型预测进行分配。

今天我们选择固定的训练集背景样本，使用 TreeExplainer 对 LightGBM 进行解释。

这样既可以明确解释基准，也方便后续复现实验。

---

## 六、今天的正式工程实现

### 6.1 安装依赖

在已有的 `quant_ml` 虚拟环境中运行：

```bash
python -m pip install shap matplotlib
```

检查：

```bash
python -c "import shap; print(shap.__version__)"
```

今天的正式 SHAP 分析先使用 LightGBM。CatBoost 可以在后续扩展中采用相同的解释框架，但不能未经检查就假设两个模型的解释输出结构完全相同。

### 6.2 【正式工程代码】`src/explainability.py`

创建：

```text
src/explainability.py
```

这个模块实现三个功能：

1. 获取 LightGBM 的原生特征重要性。
2. 计算按交易日打乱的 Permutation Importance。
3. 计算 SHAP 值并验证加法分解。

```python
# ============================================================
# Day31：模型可解释性
# - LightGBM 原生 Split / Gain
# - 按交易日置换的 Permutation Importance
# - TreeSHAP（固定 Train 背景样本）
# ============================================================

from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from src.evaluation import (
    calculate_daily_ic,
)


def lightgbm_native_importance(
    model,
    feature_columns,
):
    """
    同时获取 Split 与 Gain 重要性。
    """

    booster = model.booster_

    split = booster.feature_importance(
        importance_type="split"
    )

    gain = booster.feature_importance(
        importance_type="gain"
    )

    result = pd.DataFrame({
        "feature": feature_columns,
        "split": split,
        "gain": gain,
    })

    total_gain = result["gain"].sum()

    result["gain_ratio"] = (
        result["gain"] / total_gain
        if total_gain > 0
        else 0.0
    )

    return result.sort_values(
        "gain",
        ascending=False,
    ).reset_index(drop=True)


def mean_rank_ic(
    model,
    X,
    y,
    metadata,
    min_stocks=5,
):
    """
    计算模型的日度平均 RankIC。
    """

    prediction = model.predict(X)

    frame = metadata[
        ["trade_date"]
    ].copy()

    frame["prediction"] = prediction
    frame["label"] = np.asarray(y)

    daily = calculate_daily_ic(
        frame,
        prediction_col="prediction",
        label_col="label",
        min_stocks=min_stocks,
    )

    if daily.empty:
        return np.nan

    return float(
        daily["rank_ic"].mean()
    )


def permutation_importance_by_date(
    model,
    X,
    y,
    metadata,
    n_repeats=5,
    random_state=42,
    min_stocks=5,
):
    """
    在每个交易日内部打乱单个特征。

    使用 Validation RankIC Mean 的下降
    衡量置换重要性。
    """

    if n_repeats < 1:
        raise ValueError(
            "n_repeats必须至少为1"
        )

    if not X.index.equals(metadata.index):
        raise ValueError(
            "X与metadata索引必须一致"
        )

    if len(X) != len(y):
        raise ValueError(
            "X与y长度不一致"
        )

    baseline = mean_rank_ic(
        model,
        X,
        y,
        metadata,
        min_stocks=min_stocks,
    )

    if not np.isfinite(baseline):
        raise ValueError(
            "没有足够有效日期计算基准RankIC"
        )

    dates = pd.to_datetime(
        metadata["trade_date"]
    )

    groups = [
        np.asarray(indices, dtype=int)
        for indices in dates.groupby(
            dates,
            sort=False,
        ).indices.values()
    ]

    rng = np.random.default_rng(
        random_state
    )

    rows = []

    for feature in X.columns:

        drops = []

        for _ in range(n_repeats):

            X_permuted = X.copy()

            values = X_permuted[
                feature
            ].to_numpy(copy=True)

            for indices in groups:

                values[indices] = values[
                    rng.permutation(indices)
                ]

            X_permuted[feature] = values

            score = mean_rank_ic(
                model,
                X_permuted,
                y,
                metadata,
                min_stocks=min_stocks,
            )

            drops.append(
                baseline - score
            )

        rows.append({
            "feature": feature,
            "baseline_rank_ic": baseline,
            "importance_mean": float(
                np.mean(drops)
            ),
            "importance_std": float(
                np.std(drops, ddof=1)
            ) if n_repeats > 1 else 0.0,
        })

    return pd.DataFrame(
        rows
    ).sort_values(
        "importance_mean",
        ascending=False,
    ).reset_index(drop=True)


def compute_tree_shap(
    model,
    X_explain,
    X_background,
):
    """
    使用固定训练背景计算 LightGBM SHAP。

    回归模型输出应为单一预测值。
    """

    explainer = shap.TreeExplainer(
        model,
        data=X_background,
        feature_perturbation="interventional",
        model_output="raw",
    )

    explanation = explainer(
        X_explain
    )

    values = np.asarray(
        explanation.values
    )

    base_values = np.asarray(
        explanation.base_values
    )

    if values.ndim != 2:
        raise ValueError(
            "预期SHAP结果为二维数组"
        )

    prediction = np.asarray(
        model.predict(X_explain)
    )

    reconstructed = (
        base_values.reshape(-1)
        + values.sum(axis=1)
    )

    if not np.allclose(
        prediction,
        reconstructed,
        rtol=1e-4,
        atol=1e-5,
    ):
        raise ValueError(
            "SHAP加法分解与模型预测不一致"
        )

    return explanation


def summarize_shap(
    explanation,
    feature_columns,
):
    """
    使用 Mean Absolute SHAP 衡量全局重要性。
    """

    values = np.asarray(
        explanation.values
    )

    importance = np.abs(
        values
    ).mean(axis=0)

    return pd.DataFrame({
        "feature": feature_columns,
        "mean_abs_shap": importance,
    }).sort_values(
        "mean_abs_shap",
        ascending=False,
    ).reset_index(drop=True)
```

### 6.3 代码中的两个重要细节

第一，Permutation Importance 可以为负数。

如果打乱某个特征之后，验证集 RankIC 反而提高，那么：

$$
Importance_j < 0
$$

这可能意味着该特征在当前验证期内带来了不利影响，也可能只是随机波动。

不能简单地认为负重要性就必须删除该因子。

第二，Mean Absolute SHAP 没有方向信息。

我们计算：

$$
Importance_j = \frac{1}{N}\sum_{i=1}^{N}|\phi_{ij}|
$$

它衡量特征对模型输出的平均影响幅度。

由于使用了绝对值，无法直接判断该特征总体是推高还是压低预测。

要研究方向，需要进一步分析 SHAP 值与因子值之间的关系。

---

## 七、【工程入口代码】`scripts/analyze_feature_importance.py`

今天复用 Day28 已经训练完成的 LightGBM 模型。

特别注意：`joblib.load()` 只应加载你自己生成或可信来源的模型文件，因为反序列化不可信文件可能执行任意代码。

```python
# ============================================================
# Day31：特征重要性与 SHAP 分析入口
# 复用 Day28 LightGBM；背景样本来自 Train；解释样本来自 Validation
# ============================================================

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import shap

from src.explainability import (
    lightgbm_native_importance,
    permutation_importance_by_date,
    compute_tree_shap,
    summarize_shap,
)


MODEL_PATH = Path(
    "models/lightgbm_model.joblib"
)

TRAIN_PATH = Path(
    "data/processed/splits/train.parquet"
)

VALIDATION_PATH = Path(
    "data/processed/splits/validation.parquet"
)

OUTPUT_DIR = Path(
    "reports/explainability"
)

RANDOM_SEED = 42

BACKGROUND_SIZE = 100
SHAP_SAMPLE_SIZE = 300

# 正式研究可适当提高门槛。
MIN_STOCKS = 5


def prepare_data(
    df,
    features,
    label,
):
    """
    使用与 Day27 一致的完整样本口径。
    """

    required = [
        "symbol",
        "trade_date",
        label,
        *features,
    ]

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            f"缺少字段：{missing}"
        )

    X = df[features].apply(
        pd.to_numeric,
        errors="raise",
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    )

    y = pd.to_numeric(
        df[label],
        errors="raise",
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    )

    valid = (
        X.notna().all(axis=1)
        & y.notna()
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


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            MODEL_PATH
        )

    artifact = joblib.load(
        MODEL_PATH
    )

    model = artifact["model"]

    features = artifact[
        "feature_columns"
    ]

    label = artifact[
        "label_column"
    ]

    train = pd.read_parquet(
        TRAIN_PATH
    )

    validation = pd.read_parquet(
        VALIDATION_PATH
    )

    X_train, _, _ = prepare_data(
        train,
        features,
        label,
    )

    X_val, y_val, meta_val = prepare_data(
        validation,
        features,
        label,
    )

    if X_train.empty or X_val.empty:
        raise ValueError(
            "训练或验证数据为空"
        )

    # 1. LightGBM 原生重要性
    native = lightgbm_native_importance(
        model,
        features,
    )

    native.to_csv(
        OUTPUT_DIR / "native_importance.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 2. 验证集置换重要性
    permutation = (
        permutation_importance_by_date(
            model,
            X_val,
            y_val,
            meta_val,
            n_repeats=5,
            random_state=RANDOM_SEED,
            min_stocks=MIN_STOCKS,
        )
    )

    permutation.to_csv(
        OUTPUT_DIR
        / "permutation_importance.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 3. SHAP 背景样本必须来自 Train
    background = X_train.sample(
        n=min(
            BACKGROUND_SIZE,
            len(X_train),
        ),
        random_state=RANDOM_SEED,
    ).reset_index(drop=True)

    # 解释 Validation 中的代表性样本
    sampled_indices = X_val.sample(
        n=min(
            SHAP_SAMPLE_SIZE,
            len(X_val),
        ),
        random_state=RANDOM_SEED,
    ).index

    X_explain = X_val.loc[
        sampled_indices
    ].reset_index(drop=True)

    meta_explain = meta_val.loc[
        sampled_indices
    ].reset_index(drop=True)

    explanation = compute_tree_shap(
        model,
        X_explain,
        background,
    )

    shap_importance = summarize_shap(
        explanation,
        features,
    )

    shap_importance.to_csv(
        OUTPUT_DIR / "shap_importance.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 保存每只股票的 SHAP 贡献
    shap_values = meta_explain.copy()

    for i, feature in enumerate(features):
        shap_values[
            f"shap_{feature}"
        ] = explanation.values[:, i]

    shap_values["base_value"] = (
        np.asarray(
            explanation.base_values
        ).reshape(-1)
    )

    shap_values["prediction"] = (
        model.predict(X_explain)
    )

    shap_values.to_parquet(
        OUTPUT_DIR / "shap_values.parquet",
        index=False,
    )

    # SHAP Beeswarm
    shap.plots.beeswarm(
        explanation,
        show=False,
        max_display=len(features),
    )

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "shap_summary.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close()

    # 单只股票的 Waterfall
    shap.plots.waterfall(
        explanation[0],
        show=False,
        max_display=len(features),
    )

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "shap_waterfall.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close()

    print("\nLightGBM原生重要性：")
    print(native.to_string(index=False))

    print("\nPermutation Importance：")
    print(
        permutation.to_string(index=False)
    )

    print("\nMean Absolute SHAP：")
    print(
        shap_importance.to_string(index=False)
    )

    print("\nDay31分析完成。")


if __name__ == "__main__":
    main()
```

这里有一个需要提前说明的工程边界：Day28 的 LightGBM 可以处理缺失特征，但今天的解释脚本使用完整特征样本，与 Day27 的基线口径保持一致。如果 Day28 实际训练时包含了大量缺失特征样本，那么本课解释的是它在完整特征子集上的行为，而不是全部训练样本的行为。

另外，SHAP 的背景样本和解释样本都是抽样获得的，因此全局 SHAP 排名也会受到抽样方式影响。后续可以通过多次抽样检验稳定性。

---

## 八、运行 Day31

在 `quant_ml` 工程根目录执行：

```bash
python -m scripts.analyze_feature_importance
```

成功后检查：

```bash
ls reports/explainability
```

会生成以下研究结果：

| 文件 | 用途 |
|------|------|
| `native_importance.csv` | LightGBM Split / Gain |
| `permutation_importance.csv` | 验证集置换重要性 |
| `shap_importance.csv` | 全局 Mean Absolute SHAP |
| `shap_values.parquet` | 每只股票的局部 SHAP 贡献 |
| `shap_summary.png` | 全局 SHAP 分布图 |
| `shap_waterfall.png` | 单只股票预测解释图 |

其中我建议你重点观察两张图片。

### 8.1 SHAP Summary Plot

运行后查看：

```text
reports/explainability/shap_summary.png
```

这类图通常包含三个维度：

- 纵轴：因子名称。
- 横轴：SHAP 值，即对预测输出的贡献。
- 颜色：该因子的实际取值高低。

例如，如果 `roe_zscore` 的高值样本主要分布在 SHAP 正值区域，可能说明模型在这些样本上倾向于让较高 ROE 推高预测。

但 SHAP 关系不一定单调，不能只凭少数散点判断整体规律。

### 8.2 SHAP Waterfall Plot

运行后查看：

```text
reports/explainability/shap_waterfall.png
```

Waterfall 用于解释某一条具体预测。

它会展示：

```text
基准预测值
    +
ROE贡献
    +
PE贡献
    +
Momentum贡献
    +
其他因子贡献
    =
最终预测值
```

这非常适合以后我们的 AI Agent 研究模块。

例如，未来 Agent 可以依据结构化解释结果生成：

> 模型对该股票的预测高于基准值，主要来自 ROE 和 20 期动量的正向贡献；波动率因子产生了负向贡献。

但 Agent 必须清楚区分：这是模型内部的预测依据，而不是已经验证的股价上涨原因。

---

## 九、【自动化测试】`tests/test_explainability.py`

今天的测试主要检查三个问题：

1. 特征重要性结果结构是否正确。
2. 按日置换是否产生可计算结果。
3. SHAP 分解之和是否还原模型预测。

测试使用小型人工数据，这是单元测试，不会替代正式 A 股训练数据。

```python
# ============================================================
# Day31：explainability 单元测试
# ============================================================

import numpy as np
import pandas as pd

from lightgbm import LGBMRegressor

from src.explainability import (
    lightgbm_native_importance,
    permutation_importance_by_date,
    compute_tree_shap,
    summarize_shap,
)


def build_test_data():

    rng = np.random.default_rng(42)

    dates = pd.bdate_range(
        "2025-01-01",
        periods=20,
    )

    rows = []

    for date in dates:
        for stock_id in range(20):

            x1 = rng.normal()
            x2 = rng.normal()

            label = (
                0.5 * x1
                + 0.2 * x2 ** 2
                + rng.normal(scale=0.05)
            )

            rows.append({
                "trade_date": date,
                "symbol": f"S{stock_id:03d}",
                "x1": x1,
                "x2": x2,
                "label": label,
            })

    return pd.DataFrame(rows)


def train_test_model(df):

    X = df[["x1", "x2"]]
    y = df["label"]

    model = LGBMRegressor(
        n_estimators=50,
        num_leaves=7,
        min_child_samples=5,
        random_state=42,
        verbosity=-1,
    )

    model.fit(X, y)

    return model


def test_native_importance():

    df = build_test_data()
    model = train_test_model(df)

    result = lightgbm_native_importance(
        model,
        ["x1", "x2"],
    )

    assert len(result) == 2

    assert set(result["feature"]) == {
        "x1", "x2"
    }

    assert (
        result["gain"] >= 0
    ).all()


def test_permutation_importance():

    df = build_test_data()
    model = train_test_model(df)

    X = df[["x1", "x2"]]
    y = df["label"]

    metadata = df[
        ["symbol", "trade_date"]
    ]

    result = permutation_importance_by_date(
        model,
        X,
        y,
        metadata,
        n_repeats=2,
        min_stocks=5,
    )

    assert len(result) == 2

    assert np.isfinite(
        result["importance_mean"]
    ).all()


def test_shap_additivity():

    df = build_test_data()
    model = train_test_model(df)

    X = df[["x1", "x2"]]

    background = X.iloc[:50]
    explain = X.iloc[50:60]

    explanation = compute_tree_shap(
        model,
        explain,
        background,
    )

    assert explanation.values.shape == (
        10, 2
    )

    importance = summarize_shap(
        explanation,
        ["x1", "x2"],
    )

    assert len(importance) == 2

    assert (
        importance["mean_abs_shap"] >= 0
    ).all()
```

运行：

```bash
pytest -q tests/test_explainability.py
```

然后运行完整工程：

```bash
python -m scripts.analyze_feature_importance
```

---

## 十、如何综合分析三种特征重要性？

假设你运行之后得到以下结果。

教学示例，不是你的真实工程输出。

| 因子 | LightGBM Gain 排名 | Permutation 排名 | SHAP 排名 |
|------|--------------------|------------------|-----------|
| momentum_20 | 1 | 1 | 2 |
| roe | 2 | 2 | 1 |
| volatility_20 | 3 | 4 | 3 |
| pe | 4 | 3 | 4 |
| pb | 5 | 6 | 5 |
| amount_ratio_20 | 6 | 5 | 6 |
| momentum_5 | 7 | 7 | 7 |

我们可以得出什么？

第一，Momentum20 和 ROE 在多种解释方法中排名靠前。

这说明它们可能是模型的重要预测输入，值得进一步研究。

第二，三种方法的排序并不完全一致。

这是正常现象，因为它们衡量的对象不同。

第三，不能根据一次特征重要性排名直接删除其他因子。

例如 PB 排名第五，不代表 PB 没有价值。

它可能与 PE 或 ROE 存在较强相关性，导致贡献被其他特征分担。

正确的下一步是消融实验：

```text
完整模型
   ↓
去掉PB
   ↓
重新训练
   ↓
比较Validation RankIC
```

如果去掉 PB 后，验证集 RankIC 没有下降，甚至改善，那么我们才有更多理由考虑简化模型。

不过消融实验涉及重新训练，今天先不实施。

---

## 十一、今天的练习题

### 理论题

**题1：** LightGBM 的 Split Importance 和 Gain Importance 有什么区别？

**题2：** 为什么 Permutation Importance 应该优先在 Validation 上计算，而不是直接在 Test 上反复分析并修改模型？

**题3：** SHAP 值为正，是否意味着这个因子会使股票真实收益上涨？

**题4：** 为什么两个高度相关的因子可能在 SHAP 中分担贡献？

**题5：** 为什么全局 Mean Absolute SHAP 无法直接判断因子的正负方向？

### 编程题

**题6：** 修改 `analyze_feature_importance.py`，分别输出 LightGBM 的 Gain 和 Split 排名。

**题7：** 把 `SHAP_SAMPLE_SIZE` 从 300 改为 100、500、1000，观察特征重要性排序是否稳定。只使用验证集进行研究。

**题8：** 从 `shap_values.parquet` 中找出模型预测值最高的五只股票，输出它们对应的 SHAP 贡献。

**题9：** 对 `roe_zscore` 绘制 SHAP Dependence 散点图，观察 ROE 的作用是否存在非线性或阈值效应。

---

## 十二、练习参考答案

### 理论题参考答案

| 题目 | 答案 |
|------|------|
| 1 | Split 统计分裂次数；Gain 统计分裂带来的目标函数改善量 |
| 2 | 因为根据重要性修改特征属于模型选择，反复使用 Test 会造成选择偏差 |
| 3 | 不是，只表示在当前解释框架下，该特征提高了模型预测值 |
| 4 | 相关因子携带相似信息，其贡献分配依赖模型结构和 SHAP 解释假设 |
| 5 | 因为取了绝对值，正负方向信息被消除了 |

### 题6

```python
native = lightgbm_native_importance(
    model,
    features,
)

print(
    native.sort_values(
        "gain",
        ascending=False,
    )
)

print(
    native.sort_values(
        "split",
        ascending=False,
    )
)
```

### 题8

```python
import pandas as pd

df = pd.read_parquet(
    "reports/explainability/shap_values.parquet"
)

top5 = df.nlargest(
    5,
    "prediction",
)

print(
    top5.to_string(index=False)
)
```

### 题9

在今天的训练入口中，计算出 `explanation` 之后增加：

```python
import shap
import matplotlib.pyplot as plt

shap.plots.scatter(
    explanation[:, "roe_zscore"],
    show=False,
)

plt.tight_layout()

plt.savefig(
    "reports/explainability/shap_roe.png",
    dpi=160,
    bbox_inches="tight",
)

plt.close()
```

这个实验尤其值得你关注，因为我们在 Day28 就讨论过：ROE 与未来收益之间可能不是简单的线性关系。

但散点图反映的是模型学到的关系，仍需通过样本外实验验证其经济有效性。

---

## 十三、Day31 工程验收

今日验收清单（0/11 项完成）：

- [ ] 理解 Split、Gain、Permutation、SHAP 的区别
- [ ] 理解 SHAP 的加法分解与解释假设
- [ ] 安装 SHAP 并完成环境检查
- [ ] 创建 `src/explainability.py`
- [ ] 创建 `scripts/analyze_feature_importance.py`
- [ ] 创建 `tests/test_explainability.py`
- [ ] 自动化测试通过
- [ ] 生成原生特征重要性报告
- [ ] 生成 Permutation Importance 报告
- [ ] 生成 SHAP 全局与局部解释图
- [ ] 检查 SHAP 贡献之和与模型预测一致

---

## 十四、Day31 总结

今天，我们让量化机器学习系统从“能够预测”，向“能够解释预测”迈进了一步。

现在 `quant_ml` 已经具备：

```text
真实A股数据
     │
     ▼
技术因子 + 财务因子
     │
     ▼
机器学习数据集
     │
     ▼
Train / Validation / Test
     │
     ▼
Linear / LightGBM / CatBoost
     │
     ├── 预测评价
     │     └── IC / RankIC / ICIR
     │
     └── 模型解释
           ├── Native Importance
           ├── Permutation Importance
           └── SHAP
                 ├── 全局因子贡献
                 └── 单只股票贡献
```

我们今天最重要的一句话：

> 模型能够解释自己为什么预测某只股票上涨，不代表它的预测一定正确；可解释性让我们看清模型的判断依据，而样本外验证才能检验这些依据是否真正有效。

---

## 下一课：Day32——模型选股 Top-K

这次按照我们原定的课程顺序，Day32 学习 Top-K 模型选股。

我们将把 Linear、LightGBM、CatBoost 的预测结果转化为每日股票排名，研究 Top-K 选股规则、股票池约束、信号日期与执行日期的关系，并为后续组合构建和回测做好准备。

从 Day32 开始，我们将真正进入：

```text
模型预测 → 股票排序 → 选股信号 → 组合研究
```
