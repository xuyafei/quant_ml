# Day 28：LightGBM——从线性回归走向非线性量化选股

## 第二阶段：AI Quant Model（Day21～Day35）

预计学习时间：60～90 分钟。

今天我们正式进入树模型与梯度提升算法的学习。

Day27，我们已经训练了第一个量化机器学习模型：Linear Regression / Ridge Regression。

今天要解决的问题是：

> 股票收益与 PE、PB、ROE、动量、波动率之间的关系，真的可以用一条直线来描述吗？

大概率没有这么简单。

例如，同样是低 PE 股票，在盈利质量较高和盈利质量较差的情况下，未来表现可能完全不同。再比如，动量因子的作用可能取决于波动率、市场环境以及股票流动性。

这些都是非线性关系和特征交互关系。

今天我们使用 LightGBM 来研究它们。

---

## 一、今天的学习目标

| 模块 | 学习内容 | 最终目标 |
|------|----------|----------|
| 理论1 | 线性模型的局限性 | 理解非线性关系 |
| 理论2 | 决策树原理 | 理解树如何预测收益 |
| 理论3 | GBDT 梯度提升 | 理解多棵树如何协作 |
| 理论4 | LightGBM 核心技术 | 理解 Histogram、Leaf-wise |
| 理论5 | 过拟合与正则化 | 掌握关键超参数 |
| 实践1 | 构建 LightGBM 模型 | 复用 Day27 数据 |
| 实践2 | Early Stopping | 用验证集控制训练 |
| 实践3 | IC / RankIC 评价 | 与线性模型比较 |
| 实践4 | 特征重要性 | 分析模型关注的因子 |
| 测试 | 自动化测试 | 保证工程稳定 |

今天交付的文件：

```text
quant_ml/
├── src/
│   └── models/
│       ├── linear_model.py
│       └── lightgbm_model.py       # 新增
│
├── scripts/
│   ├── train_linear_model.py
│   └── train_lightgbm.py           # 新增
│
├── tests/
│   └── test_lightgbm_model.py      # 新增
│
├── models/
│   └── lightgbm_model.joblib
│
├── data/
│   └── predictions/
│       ├── lightgbm_validation.parquet
│       └── lightgbm_test.parquet
│
└── reports/
    ├── lightgbm_metrics.csv
    ├── lightgbm_feature_importance.csv
    └── lightgbm_training_history.csv
```

---

## 二、为什么线性回归可能不够？

### 2.1 线性模型的基本假设

Day27 的模型：

```text
R̂_{i,t+20} = w1 * PE_{i,t} + w2 * PB_{i,t} + w3 * ROE_{i,t} + w4 * Momentum_{i,t} + b
```

这意味着，在其他特征不变的条件下，每个因子对预测收益的边际影响是固定的。

例如：

```text
∂R̂ / ∂ROE = w3
```

无论 ROE 是 5%、15% 还是 30%，模型给出的边际影响都一样。

但真实市场可能存在更复杂的关系。

假设我们研究 ROE 与未来收益的关系：

> 教学示意：ROE 与未来收益之间可能存在非线性关系。

这个假设的非线性关系表达了：

- ROE 太低，盈利能力不足。
- ROE 适中偏高，可能更受市场认可。
- ROE 极高，也可能存在周期性或不可持续的问题。

线性模型无法自动学习这样的弯曲关系，除非我们主动加入平方项、分段项或交互项。

而决策树能够直接根据因子阈值划分不同区域。

### 2.2 更重要的是因子交互

例如：

```text
R̂ = f(PE, ROE)
```

可能存在这样的规则：

```text
如果 ROE 高
且 PE 低
→ 预测收益更高

如果 ROE 低
且 PE 低
→ 低 PE 未必有价值
```

这个规则体现了：

> PE 的作用取决于 ROE 所处的区间。

这种关系不再是简单的因子加权求和。

这正是树模型值得研究的原因。

---

## 三、决策树的数学原理

### 3.1 决策树如何预测收益？

回归决策树会不断寻找特征和阈值，将样本划分为不同区域。

例如：

```text
PE ≤ 20
```

可以把样本划分成两个集合：

```text
D_L = {i : PE_i ≤ 20}

D_R = {i : PE_i > 20}
```

对于普通平方误差回归树，每个叶子节点的预测值通常是该节点训练标签的平均值：

```text
ŷ_L = (1 / |D_L|) * Σ_{i∈D_L} y_i

ŷ_R = (1 / |D_R|) * Σ_{i∈D_R} y_i
```

决策树希望找到使划分后误差尽可能小的特征和阈值。

对应的目标可以写成：

```text
min_{j,s} [
  Σ_{x_ij ≤ s} (y_i - ȳ_L)^2
  +
  Σ_{x_ij > s} (y_i - ȳ_R)^2
]
```

其中：

- `j`：选择哪个因子。
- `s`：选择什么阈值。
- `ȳ_L, ȳ_R`：左右叶子的平均标签。

所以决策树本质上在学习：

> 什么因子、什么条件，可以把未来收益表现不同的股票区分开。

### 3.2 单棵决策树有什么问题？

一棵树如果不断生长，可能把训练数据切得非常细。

例如：

```text
第1层：ROE
第2层：PE
第3层：Momentum
第4层：Volatility
...
第15层：AmountRatio
```

最后每个叶子只有极少量股票。

训练误差可能很小，但模型学到的可能只是历史噪声。

这就是过拟合。

因此，我们需要一种更稳定的方法。

---

## 四、GBDT：为什么多棵树比一棵树更有用？

GBDT 的英文全称是：

**Gradient Boosting Decision Tree（梯度提升决策树）。**

它不是简单地把很多棵树的预测结果平均。

它的核心思想是：

> 后一棵树学习当前模型还没有解释好的部分。

### 4.1 从第一棵树开始

假设真实收益为：

```text
y_i
```

第一轮模型：

```text
F_0(x)
```

对于平方误差损失，初始化预测常常可以取训练标签的均值。

然后计算残差：

```text
r_i^{(1)} = y_i - F_0(x_i)
```

第二棵树尝试拟合这些残差。

更新：

```text
F_1(x) = F_0(x) + η * h_1(x)
```

其中：

- `h_1(x)`：新训练的树。
- `η`：学习率。

第三棵树继续修正：

```text
F_2(x) = F_1(x) + η * h_2(x)
```

最终：

```text
F_M(x) = F_0(x) + η * Σ_{m=1}^{M} h_m(x)
```

这里使用的是平方误差下的直观解释。

对于其他损失函数，GBDT 学习的是损失函数的负梯度方向，而不一定是简单的预测残差。

### 4.2 交互式理解 Boosting

```text
初始预测 F0
    ↓
计算残差 / 负梯度
    ↓
训练树 h1
    ↓
F1 = F0 + η * h1
    ↓
继续计算残差
    ↓
训练树 h2
    ↓
F2 = F1 + η * h2
    ↓
...
    ↓
最终模型 FM
```

这里最重要的不是记住公式，而是理解：

> GBDT 是一种逐步纠错的加法模型。

---

## 五、LightGBM 与普通 GBDT 有什么区别？

LightGBM 是一种高效的梯度提升树实现。

它针对大规模数据训练进行了优化。

对于我们的 A 股数据：

```text
数千只股票
×
数百至数千个交易日
×
多个因子
```

训练样本可能达到几十万甚至数百万条。

LightGBM 在这类表格数据上非常值得尝试。

### 5.1 Histogram：直方图算法

传统树模型寻找分裂点时，可能需要考虑大量候选数值。

LightGBM 会把连续特征离散化为有限数量的区间（Bin）。

例如 PE：

```text
0～10
10～20
20～30
30～50
50以上
```

实际分箱由算法根据数据构建，并不一定使用上述固定区间。

这样可以减少候选分裂点数量，提高训练效率。

### 5.2 Leaf-wise：按叶子生长

传统的 Level-wise 策略倾向于按层扩展树。

LightGBM 使用 Leaf-wise 策略，优先扩展当前能够带来较大损失下降的叶子。

```text
Level-wise：
按层均匀扩展

Leaf-wise：
优先扩展损失下降最大的叶子
```

这种策略通常可以更快降低训练损失，但如果缺少约束，也容易生成过于复杂的树。

因此，LightGBM 中几个参数非常重要。

---

## 六、LightGBM 的关键超参数

| 参数 | 作用 | 今天的初始值 |
|------|------|--------------|
| `n_estimators` | 最大树数量 | 500 |
| `learning_rate` | 每棵树的更新幅度 | 0.03 |
| `num_leaves` | 单棵树最大叶子数量 | 15 |
| `max_depth` | 最大深度 | 5 |
| `min_child_samples` | 叶子最少样本数 | 50 |
| `reg_alpha` | L1 正则化 | 0.1 |
| `reg_lambda` | L2 正则化 | 1.0 |
| `colsample_bytree` | 每棵树使用的特征比例 | 0.9 |
| `random_state` | 随机种子 | 42 |

这些是教学阶段的起始参数，不是针对你的真实 A 股数据优化过的最优参数。

尤其是：

- 数据只有少量股票时，`min_child_samples=50` 可能让树难以有效分裂。
- 数据达到数十万行时，可以进一步比较更大的 `min_child_samples`。
- 因子数量较少时，特征采样未必带来明显收益。

因此，参数需要结合实际训练样本数量进行研究，而不是机械照搬。

---

## 七、Early Stopping：什么时候应该停止训练？

这是今天非常重要的工程知识点。

假设我们设置：

```python
n_estimators = 500
```

但训练到第 80 棵树时，验证集误差已经达到最低点。

继续增加树可能出现：

```text
训练误差：继续下降
验证误差：开始上升
```

这意味着模型可能开始过拟合。

Early Stopping 的思想是：

> 如果验证集评价指标连续若干轮没有改善，就停止增加树。

例如：

```python
early_stopping_rounds = 30
```

注意，LightGBM 内部使用的验证指标不一定与我们最终关心的 RankIC 相同。

今天先采用：

- 训练目标：回归平方误差。
- Early Stopping 指标：Validation L2。
- 模型最终评价：MSE、MAE、R²、IC、RankIC。

这是一个清晰的基线方案。

后续我们可以进一步研究直接面向排序的目标函数。

---

## 八、正式工程实践

### 8.1 安装 LightGBM

在你现有的 `quant_ml` 虚拟环境中执行：

```bash
python -m pip install lightgbm
```

检查安装：

```bash
python -c "import lightgbm; print(lightgbm.__version__)"
```

在 Apple Silicon macOS 上，优先使用当前 Python 环境可获得的官方兼容安装包。

不要为了今天的课程重新创建虚拟环境。

### 8.2 【正式工程代码】src/models/lightgbm_model.py

新增：

```python
from __future__ import annotations

import lightgbm as lgb


def create_lightgbm_model(
    n_estimators: int = 500,
    learning_rate: float = 0.03,
    num_leaves: int = 15,
    max_depth: int = 5,
    min_child_samples: int = 50,
    random_state: int = 42,
) -> lgb.LGBMRegressor:
    """
    创建 LightGBM 回归模型。

    用于预测未来 20 期收益率。
    """

    if n_estimators <= 0:
        raise ValueError(
            "n_estimators 必须大于 0"
        )

    if not 0 < learning_rate <= 1:
        raise ValueError(
            "learning_rate 必须在 (0, 1] 之间"
        )

    if num_leaves < 2:
        raise ValueError(
            "num_leaves 必须至少为 2"
        )

    return lgb.LGBMRegressor(
        objective="regression",
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        max_depth=max_depth,
        min_child_samples=min_child_samples,
        reg_alpha=0.1,
        reg_lambda=1.0,
        colsample_bytree=0.9,
        random_state=random_state,
        n_jobs=-1,
        verbosity=-1,
        importance_type="gain",
    )


def train_lightgbm_model(
    model: lgb.LGBMRegressor,
    X_train,
    y_train,
    X_validation,
    y_validation,
    early_stopping_rounds: int = 30,
) -> lgb.LGBMRegressor:
    """
    使用 Train 训练，Validation 进行 Early Stopping。
    """

    if early_stopping_rounds <= 0:
        raise ValueError(
            "early_stopping_rounds 必须大于 0"
        )

    model.fit(
        X_train,
        y_train,
        eval_set=[
            (X_validation, y_validation),
        ],
        eval_metric="l2",
        callbacks=[
            lgb.early_stopping(
                stopping_rounds=early_stopping_rounds,
                verbose=False,
            ),
            lgb.log_evaluation(period=0),
        ],
    )

    return model
```

这里有一个重要设计：

我们把模型创建和模型训练分成两个函数。

以后比较不同模型时，只需要替换模型模块，不必重新编写整个评价流程。

---

## 九、复用 Day27 的评价模块

Day27 已经建立：

`src/evaluation.py`

其中包含：

```python
calculate_regression_metrics()
calculate_daily_ic()
summarize_daily_ic()
```

今天继续复用它们。

这意味着：

> Linear Regression 和 LightGBM 使用同一套评价口径。

这是模型横向比较的前提。

另外，我们必须保持：

- 相同的标签定义。
- 相同的时间切分。
- 相同的股票池。
- 相同的评价指标。
- 尽可能相同的有效评价样本。

否则两个模型的结果不具备直接可比性。

---

## 十、正式工程代码：训练入口

### 10.1 scripts/train_lightgbm.py

**【工程入口代码】**

这份代码会读取 Day26 的数据，训练 LightGBM，保存模型、预测结果、特征重要性和评价报告。

考虑到你已经自行修复了财务因子和样本数量问题，我们不会重新定义数据采集流程。

特征列表仍然以 Day27 的七个因子为基准；如果你已经修改了正式特征配置，请让两份训练脚本使用同一份配置。

```python
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.models.lightgbm_model import (
    create_lightgbm_model,
    train_lightgbm_model,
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

LABEL_COLUMN = "label_return_20d"

# 与 Day27 保持一致。
# 如果你已建立统一特征配置，请改为从配置导入。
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


def validate_dataset(df, name):

    required = (
        FEATURE_COLUMNS
        + [
            "symbol",
            "trade_date",
            LABEL_COLUMN,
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

    if LABEL_COLUMN in FEATURE_COLUMNS:
        raise ValueError(
            "标签不能作为模型特征"
        )

    if len(set(FEATURE_COLUMNS)) != len(
        FEATURE_COLUMNS
    ):
        raise ValueError(
            "特征列表存在重复字段"
        )


def prepare_xy(df):

    X = df[FEATURE_COLUMNS].copy()

    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    # LightGBM 能够处理特征 NaN。
    # 不在这里进行全历史均值填充。
    for col in FEATURE_COLUMNS:
        X[col] = pd.to_numeric(
            X[col],
            errors="raise",
        )

    y = pd.to_numeric(
        df[LABEL_COLUMN],
        errors="raise",
    )

    valid = (
        y.notna()
        & np.isfinite(y.to_numpy(dtype=float))
    )

    X = X.loc[valid].reset_index(drop=True)

    y = y.loc[valid].reset_index(drop=True)

    metadata = df.loc[
        valid,
        ["symbol", "trade_date"],
    ].reset_index(drop=True)

    return X, y, metadata


def evaluate(
    model,
    X,
    y,
    metadata,
    dataset_name,
):

    prediction = model.predict(
        X,
        num_iteration=model.best_iteration_,
    )

    result = metadata.copy()

    result["prediction"] = prediction

    result[LABEL_COLUMN] = y.to_numpy()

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
        min_stocks=2,
    )

    ic_metrics = summarize_daily_ic(
        daily_ic
    )

    metrics = {
        "dataset": dataset_name,
        "model": "lightgbm",
        "samples": len(result),
        **regression_metrics,
        **ic_metrics,
    }

    return result, metrics


def main():

    for directory in [
        MODEL_DIR,
        PREDICTION_DIR,
        REPORT_DIR,
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    train, validation, test = (
        load_datasets()
    )

    for name, df in [
        ("train", train),
        ("validation", validation),
        ("test", test),
    ]:
        validate_dataset(df, name)

    X_train, y_train, _ = prepare_xy(train)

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
                f"{name} 数据集没有有效标签样本"
            )

    print("\n数据规模：")

    print("Train:", len(X_train))
    print("Validation:", len(X_val))
    print("Test:", len(X_test))

    model = create_lightgbm_model()

    print("\n开始训练 LightGBM...")

    model = train_lightgbm_model(
        model,
        X_train,
        y_train,
        X_val,
        y_val,
        early_stopping_rounds=30,
    )

    print(
        "最佳迭代次数：",
        model.best_iteration_,
    )

    # 评价验证集和测试集
    val_prediction, val_metrics = evaluate(
        model,
        X_val,
        y_val,
        meta_val,
        "validation",
    )

    test_prediction, test_metrics = evaluate(
        model,
        X_test,
        y_test,
        meta_test,
        "test",
    )

    metrics = pd.DataFrame([
        val_metrics,
        test_metrics,
    ])

    print("\n模型评价：")

    print(
        metrics.to_string(index=False)
    )

    # 保存模型及特征定义
    joblib.dump(
        {
            "model": model,
            "model_name": "lightgbm",
            "feature_columns": FEATURE_COLUMNS,
            "label_column": LABEL_COLUMN,
            "best_iteration": model.best_iteration_,
        },
        MODEL_DIR / "lightgbm_model.joblib",
    )

    val_prediction.to_parquet(
        PREDICTION_DIR
        / "lightgbm_validation.parquet",
        index=False,
    )

    test_prediction.to_parquet(
        PREDICTION_DIR
        / "lightgbm_test.parquet",
        index=False,
    )

    metrics.to_csv(
        REPORT_DIR / "lightgbm_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 特征重要性：Gain
    importance = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance_gain": (
            model.feature_importances_
        ),
    })

    importance = importance.sort_values(
        "importance_gain",
        ascending=False,
    )

    importance.to_csv(
        REPORT_DIR
        / "lightgbm_feature_importance.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 训练过程中的验证误差
    history = model.evals_result_

    history_rows = []

    for dataset_name, metrics_dict in (
        history.items()
    ):
        for metric_name, values in (
            metrics_dict.items()
        ):
            for iteration, value in enumerate(
                values,
                start=1,
            ):
                history_rows.append({
                    "dataset": dataset_name,
                    "metric": metric_name,
                    "iteration": iteration,
                    "value": value,
                })

    pd.DataFrame(
        history_rows,
        columns=[
            "dataset",
            "metric",
            "iteration",
            "value",
        ],
    ).to_csv(
        REPORT_DIR
        / "lightgbm_training_history.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n特征重要性：")

    print(
        importance.to_string(index=False)
    )

    print("\n训练完成。")


if __name__ == "__main__":
    main()
```

### 10.2 为什么这里把 min_stocks 设置为 2？

这是为了避免重复之前课程中的问题：教学阶段的股票数量与评价函数的最小样本限制不一致。

但这里必须明确：

> 2 只股票只是让相关系数在非恒定数据情况下可以计算，并不意味着这样的 RankIC 具有可靠统计意义。

尤其是 Spearman RankIC，当一天只有两只股票且没有并列值时，结果通常只能是 +1 或 -1。

因此：

- 少量股票：适合验证程序能否正常工作。
- 较大股票池：适合开展正式截面 IC 研究。
- 正式研究：还应报告每日有效股票数、IC 的均值、标准差和稳定性。

如果你的 Day27 已经统一调整了评价门槛，今天最好直接复用相同配置，而不是让两个模型采用不同的有效日期标准。

---

## 十一、运行 LightGBM

在项目根目录执行：

```bash
python -m scripts.train_lightgbm
```

预期流程：

```text
读取训练集
    ↓
读取验证集
    ↓
读取测试集
    ↓
检查因子字段
    ↓
训练 LightGBM
    ↓
Early Stopping
    ↓
计算 Validation 指标
    ↓
计算 Test 指标
    ↓
保存模型
    ↓
保存预测结果
    ↓
保存特征重要性
```

训练成功后，查看：

```text
reports/lightgbm_metrics.csv
```

以及：

```text
reports/lightgbm_feature_importance.csv
```

---

## 十二、如何比较 Linear Regression 与 LightGBM？

我们已经有 Day27 的结果：

```text
reports/linear_metrics.csv
```

今天新增：

```text
reports/lightgbm_metrics.csv
```

可以进行横向比较。

### 12.1 【教学实验】模型评价对比

```python
import pandas as pd


linear = pd.read_csv(
    "reports/linear_metrics.csv"
)

lightgbm = pd.read_csv(
    "reports/lightgbm_metrics.csv"
)

columns = [
    "dataset",
    "model",
    "mse",
    "mae",
    "r2",
    "ic_mean",
    "rank_ic_mean",
]

comparison = pd.concat(
    [
        linear[columns],
        lightgbm[columns],
    ],
    ignore_index=True,
)

print(
    comparison.to_string(index=False)
)
```

如果两者使用的评价样本不同，应该先对齐 `symbol + trade_date` 再重新计算指标，不能只比较两个 CSV 里的数字。

**示例结果（非真实数据）**

| 模型 | Validation RankIC | Test RankIC | Test R² |
|------|-------------------|-------------|---------|
| Linear Regression | 0.025 | 0.018 | -0.012 |
| LightGBM | 0.051 | 0.036 | -0.006 |

假如你真实运行后得到类似结果，可以初步认为 LightGBM 在这次测试期内有更强的截面排序能力。

但如果：

```text
Validation RankIC = 0.08
Test RankIC = -0.02
```

那就要高度关注过拟合、市场环境变化或样本不稳定的问题。

不能因为验证集效果很好，就认为模型已经成功。

---

## 十三、特征重要性：模型到底关注什么？

LightGBM 的重要性可以从多个角度衡量。

今天先学习两种。

### 13.1 Split Importance

统计某个因子被用于树节点分裂的次数。

例如：

```text
momentum_20：120 次
roe：80 次
pe：40 次
```

这说明 Momentum20 被使用得更频繁。

但不代表它一定带来最大的预测改进。

### 13.2 Gain Importance

统计某个因子参与分裂时带来的目标函数改善量。

例如：

| 因子 | 假设 Gain |
|------|-----------|
| Momentum20 | 420 |
| ROE | 310 |
| Volatility20 | 220 |
| PE | 160 |
| PB | 90 |

这表示模型在训练过程中，Momentum20 相关分裂累计带来了较大的损失改善。

但要注意：

> Gain Importance 不等于因子具有稳定的样本外预测能力，也不代表因果关系。

高度相关的因子可能互相替代，重要性也可能随训练窗口变化。

后续我们会研究更加严谨的特征重要性分析。

---

## 十四、可视化特征重要性

**【教学实验】**

```python
import pandas as pd
import matplotlib.pyplot as plt


df = pd.read_csv(
    "reports/lightgbm_feature_importance.csv"
)

df = df.sort_values(
    "importance_gain",
)

plt.figure(figsize=(10, 6))

plt.barh(
    df["feature"],
    df["importance_gain"],
)

plt.title(
    "LightGBM Feature Importance"
)

plt.xlabel(
    "Total Gain"
)

plt.tight_layout()

plt.show()
```

观察哪些因子排在前面。

你还可以与 Day27 的线性回归系数比较：

线性模型：

哪个因子的线性系数较大？

LightGBM：

哪个因子对树的分裂贡献较大？

两种重要性的含义不同，不能直接拿数值大小比较。

---

## 十五、自动化测试

**【自动化测试】** `tests/test_lightgbm_model.py`

我们用小型人工数据验证模型是否能正常训练、预测，并且确实能够学习一个简单的非线性关系。

```python
import numpy as np

from src.models.lightgbm_model import (
    create_lightgbm_model,
    train_lightgbm_model,
)


def test_lightgbm_training():

    rng = np.random.default_rng(42)

    X = rng.normal(
        size=(400, 3)
    )

    # 人工构造非线性标签
    y = (
        0.5 * X[:, 0] ** 2
        + 0.3 * X[:, 1]
        - 0.2 * X[:, 2]
    )

    X_train = X[:300]
    y_train = y[:300]

    X_validation = X[300:]
    y_validation = y[300:]

    model = create_lightgbm_model(
        n_estimators=100,
        min_child_samples=5,
    )

    model = train_lightgbm_model(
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

    assert model.best_iteration_ > 0


def test_lightgbm_importance():

    rng = np.random.default_rng(7)

    X = rng.normal(
        size=(200, 3)
    )

    y = (
        X[:, 0] ** 2
        + X[:, 1]
    )

    model = create_lightgbm_model(
        n_estimators=30,
        min_child_samples=5,
    )

    model.fit(X, y)

    importance = (
        model.feature_importances_
    )

    assert len(importance) == 3

    assert np.isfinite(
        importance
    ).all()
```

运行：

```bash
pytest -q tests/test_lightgbm_model.py
```

测试成功后，再运行完整工程：

```bash
python -m scripts.train_lightgbm
```

---

## 十六、今天的一个重要问题：LightGBM 需要 Z-Score 吗？

你应该注意到了。

我们今天继续使用：

```text
pe_zscore
pb_zscore
roe_zscore
```

但 LightGBM 是树模型。

树模型主要依赖特征排序和阈值划分。

因此，通常不像线性模型或神经网络那样依赖特征尺度。

例如：

```text
PE = 10、20、30
```

和：

```text
PE_Z = -1、0、1
```

对于同一批样本，如果是统一的严格单调变换，树的候选排序划分通常不会发生本质变化。

但是，我们 Day25 的处理是：

按交易日进行截面 Z-Score。

这并不是对整个数据集施加同一个变换。

不同交易日使用不同的均值和标准差。

因此：

原始 PE

与：

截面 PE_Z

表达的信息并不完全相同。

例如：

- 原始 PE 表示绝对估值水平。
- 截面 PE_Z 表示相对于当日股票池的估值位置。

这就产生了一个很有价值的实验问题：

> LightGBM 使用原始因子更好，还是使用截面标准化因子更好？

我们今天先保持与 Day27 一致，使用标准化因子，确保初步比较的输入一致。

之后可以设计消融实验，比较 Raw Features 与 Z-Score Features。

---

## 十七、今天还需要理解：为什么不能用 Test 做 Early Stopping？

假设我们这样写：

```python
model.fit(
    X_train,
    y_train,
    eval_set=[
        (X_test, y_test),
    ],
)
```

然后使用 Early Stopping。

这样虽然没有直接使用测试集更新树的参数，但我们已经利用测试集选择了最佳迭代轮数。

这意味着测试集参与了模型选择。

因此，这是不正确的。

今天的代码严格采用：

```python
model.fit(
    X_train,
    y_train,
    eval_set=[
        (X_validation, y_validation),
    ],
)
```

然后：

```python
model.predict(X_test)
```

这是我们必须坚持的工程规范。

还有一个更细的研究问题：我们今天同时用验证集做 Early Stopping 和模型评价，因此验证集结果也会受到选择过程影响。它适合调参，不应该被当成完全独立的最终泛化能力估计。

最终独立评价仍然依赖测试集。

---

## 十八、今日练习题

### 理论题

**题1：** 为什么线性回归可能无法捕捉 PE、ROE、Momentum 之间复杂的交互关系？

**题2：** 决策树如何根据股票因子划分样本？

**题3：** GBDT 中后一棵树主要学习什么？

**题4：** LightGBM 的 Leaf-wise 策略为什么可能更容易过拟合？

**题5：** Early Stopping 为什么只能使用 Validation，不能使用 Test？

**题6：** Gain Importance 能否直接证明一个因子具有真实的经济预测能力？

### 编程题

**题7：** 调整树复杂度。

分别使用：

```python
num_leaves = 7
num_leaves = 15
num_leaves = 31
```

比较验证集 RankIC 和最佳迭代轮数。

**题8：** 调整学习率。

比较：

```python
learning_rate = 0.01
learning_rate = 0.03
learning_rate = 0.10
```

观察 Early Stopping 的变化。

**题9：** 分析特征重要性。

读取：

```text
reports/lightgbm_feature_importance.csv
```

输出最重要的三个因子，并思考它们的经济含义。

**题10：** 比较 Linear Regression 与 LightGBM。

要求比较相同测试日期和股票样本上的：

- MSE
- MAE
- R²
- IC Mean
- RankIC Mean

重点回答：LightGBM 是否真的优于线性模型？

---

## 十九、练习参考答案

### 理论题答案

| 题目 | 参考答案 |
|------|----------|
| 1 | 线性回归默认特征以固定系数加权，不能自动学习阈值效应和复杂交互 |
| 2 | 通过选择特征及分裂阈值，使划分后的损失降低 |
| 3 | 当前模型损失函数的负梯度方向；平方误差下可直观理解为拟合残差 |
| 4 | 优先扩展损失下降最大的叶子，可能形成较深、较复杂的局部结构 |
| 5 | 因为最佳迭代轮数属于模型选择，使用 Test 会污染最终评价 |
| 6 | 不能；Gain 反映训练中的分裂贡献，不代表因果关系或稳定样本外有效性 |

### 编程题答案

**题7 和题8** 可以采用以下形式：

```python
for num_leaves in [7, 15, 31]:

    model = create_lightgbm_model(
        num_leaves=num_leaves,
    )

    model = train_lightgbm_model(
        model,
        X_train,
        y_train,
        X_val,
        y_val,
    )

    prediction = model.predict(
        X_val
    )

    print(
        "num_leaves:",
        num_leaves,
        "best_iteration:",
        model.best_iteration_,
    )
```

注意，这段代码只展示参数循环。要比较 RankIC，还需要把预测值与股票、日期及真实标签组成 DataFrame，再调用 Day27 的 `calculate_daily_ic()`。

**题9：**

```python
import pandas as pd

df = pd.read_csv(
    "reports/lightgbm_feature_importance.csv"
)

print(
    df.nlargest(
        3,
        "importance_gain",
    )
)
```

**题10：**

先保证两种模型的预测结果在 `symbol + trade_date` 上对齐，然后用相同的有效样本重新计算评价指标。

不要只比较两个报告中的 RankIC 数字，而忽略评价样本是否一致。

---

## 二十、Day28 总结

今天，我们从线性模型进入了非线性机器学习。

| 对比维度 | Linear Regression | LightGBM |
|----------|-------------------|----------|
| 模型结构 | 线性加权 | 多棵梯度提升树 |
| 非线性关系 | 需要手动构造 | 可以自动学习 |
| 特征交互 | 需要显式加入 | 可以通过树分裂学习 |
| 标准化要求 | 通常较重要 | 通常不强制 |
| 可解释性 | 系数直观 | 需要特征重要性等工具 |
| 过拟合风险 | 相对容易控制 | 需要控制树复杂度 |
| 训练速度 | 通常很快 | 依数据规模与参数而定 |
| 最终优劣 | 由样本外结果决定 | 由样本外结果决定 |

### 今天最重要的一句话

> 更复杂的模型可以学习更复杂的市场关系，但它同样可以更有效地记住市场噪声。真正的模型进步，必须体现在严格样本外评价上。

---

## 下一课：Day29——CatBoost：另一种强大的梯度提升树模型

我们将继续研究 CatBoost，重点学习有序提升、类别特征处理、过拟合控制，并让它与 Linear Regression、Ridge、LightGBM 在相同数据上进行比较。

到了 Day29 结束时，我们将拥有三个不同类型的量化预测模型，为后续的 IC、RankIC、因子分层、Top-K 组合和回测研究建立基础。

---

## Day28 小结

今天我们从线性模型进入非线性树模型：

1. 理解线性模型难以自动学习阈值效应与因子交互
2. 掌握决策树分裂与 GBDT 逐步纠错的加法模型
3. 学习 LightGBM 的 Histogram 与 Leaf-wise
4. 用验证集 Early Stopping，禁止用 Test 选轮数
5. 复用 Day27 评价模块，保证与线性模型可比
6. 实现 `lightgbm_model.py`、训练入口与自动化测试
7. 分析 Gain Importance，并与线性系数对照（含义不同）

Day28 最重要的一句话：

**更复杂的模型可以学习更复杂的市场关系，但它同样可以更有效地记住市场噪声。真正的模型进步，必须体现在严格样本外评价上。**

下一课：**Day29 — CatBoost：另一种强大的梯度提升树模型**
