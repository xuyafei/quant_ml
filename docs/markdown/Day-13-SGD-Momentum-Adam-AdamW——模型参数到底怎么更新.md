# Day 13：SGD、Momentum、Adam、AdamW——模型参数到底怎么更新？

前 12 天，我们已经建立了完整训练链：

```text
Dataset
   ↓
DataLoader
   ↓
Batch
   ↓
Forward
   ↓
Loss
   ↓
Backward
   ↓
Gradient
   ↓
Optimizer
   ↓
参数更新
```

但是一直有一个东西被我们当成黑盒：

```python
optimizer.step()
```

它到底怎么根据 Gradient 修改参数？

为什么有：

- SGD
- Momentum
- Adam
- AdamW

这么多优化器？

为什么前面训练情感分类模型我们一直用 Adam，而现代 Transformer / LLM 训练中又经常看到 AdamW？

这就是 Day13 的核心。

今天仍然坚持：

```text
原理 → 手算 → PyTorch → 对照实验 → 金融情感模型实战
```

---

## 一、Optimizer 到底负责什么？

Day11 已经知道：

```python
loss.backward()
```

只负责：

计算梯度。

例如模型某个参数：

```text
w = 2.0
```

Backward 后：

```text
w.grad = 0.5
```

这意味着：

当前参数往增加方向走，会让 Loss 增加；为了降低 Loss，应该往相反方向调整。

但：

```python
loss.backward()
```

不会修改：

```text
w = 2.0
```

真正修改的是：

```python
optimizer.step()
```

---

## 二、最基本的优化思想：梯度下降

假设 Loss 是：

```text
L(w) = (w - 3)^2
```

显然最优位置：

```text
w = 3
```

因为：

```text
L(3) = 0
```

假设初始：

```text
w = 0
```

梯度：

```text
dL/dw = 2(w - 3)
```

当：

```text
w = 0
```

梯度：

```text
-6
```

我们希望往梯度的反方向走：

```text
w_new = w - η · gradient
```

其中：

```text
η
```

就是：

**Learning Rate**

---

## 三、Learning Rate 是什么？

假设：

```text
w = 0
gradient = -6
lr = 0.1
```

更新：

```text
w_new
=
0 - 0.1 × (-6)
=
0.6
```

于是：

```text
0
↓
0.6
↓
...
↓
3
```

逐渐接近最优点。

所以：

> Learning Rate 决定每次参数更新迈多大一步。

---

## 四、Learning Rate 太大会怎样？

假设最优点：

```text
3
```

但是：

```text
lr = 1
```

可能：

```text
0
↓
6
↓
0
↓
6
↓
...
```

在最优点两边反复震荡。

甚至：

```text
Loss 越来越大
```

最终：

**Divergence**

---

## 五、Learning Rate 太小呢？

例如：

```text
lr = 0.000001
```

那么：

```text
0
↓
0.000006
↓
0.000012
↓
...
```

可能需要极其漫长的训练。

所以：

```text
LR 太大
→ 不稳定 / 发散

LR 太小
→ 收敛太慢
```

这也是为什么 Learning Rate 是神经网络训练最重要的超参数之一。

Day15 我们还会专门学习：

**Learning Rate Scheduler**

---

## 六、第一个 Optimizer：SGD

SGD：

**Stochastic Gradient Descent**

随机梯度下降。

核心更新：

```text
θ_{t+1} = θ_t - η g_t
```

其中：

```text
θ = 参数
η = Learning Rate
g = Gradient
```

程序员版本：

```python
parameter = (
    parameter
    -
    learning_rate
    *
    gradient
)
```

非常直接。

---

## 七、为什么叫“随机”梯度下降？

如果我们使用整个 Dataset：

```text
100万条数据
↓
计算一次梯度
↓
更新一次
```

更接近：

**Batch Gradient Descent**

但实际训练：

```text
100万条数据
↓
随机取 Batch
↓
计算梯度
↓
更新
↓
再取 Batch
```

所以梯度：

不是整个 Dataset 的精确梯度

而是：

Mini-Batch 对整体梯度的估计

因此带有一定随机性。

现代深度学习中说 SGD，通常就是在这种 mini-batch 场景中使用。

---

## 八、今天第一个实践：自己实现 SGD

创建：

`day13_manual_sgd.py`

```python
# ============================================================
# 目标：
#
# Loss = (w - 3)^2
#
# 最优：
#
# w = 3
# ============================================================


w = 0.0

learning_rate = 0.1


for step in range(20):

    # --------------------------------------------------------
    # Forward
    # --------------------------------------------------------

    loss = (
        w - 3
    ) ** 2


    # --------------------------------------------------------
    # Gradient
    #
    # d/dw (w - 3)^2
    #
    # =
    #
    # 2(w - 3)
    # --------------------------------------------------------

    gradient = (
        2
        *
        (w - 3)
    )


    # --------------------------------------------------------
    # SGD Update
    # --------------------------------------------------------

    w = (
        w
        -
        learning_rate
        *
        gradient
    )


    print(
        f"Step={step:2d} "
        f"w={w:.6f} "
        f"Loss={loss:.6f}"
    )
```

运行后应该看到：

```text
w
0
↓
0.6
↓
1.08
↓
1.464
↓
...
↓
接近 3
```

而：

```text
Loss
```

越来越接近：

```text
0
```

这就是最原始的 Optimizer。

---

## 九、SGD 有什么问题？

真实神经网络的 Loss Surface 不会这么漂亮。

可能像：

```text
           ╲
            ╲
        ╲    ╲
         ╲   ╱
          ╲ ╱
           ╲
            ╲
```

不同方向：

坡度不同

梯度噪声不同

SGD 每次只看：

当前 Gradient。

所以可能：

```text
左
↓
右
↓
左
↓
右
↓
不断震荡
```

于是产生第二个重要优化思想：

**Momentum**

---

## 十、Momentum 是什么？

Momentum：

动量。

可以类比一个球从山坡滚下来。

普通 SGD：

```text
每一步
只看当前位置的坡度
```

Momentum：

```text
不仅看现在的坡度
还记得之前往哪里走
```

所以：

```text
过去方向
+
当前 Gradient
↓
新的更新方向
```

---

## 十一、Momentum 的核心思想

可以写成：

```text
v_t = β v_{t-1} + g_t
```

然后：

```text
θ_{t+1} = θ_t - η v_t
```

这里：

```text
v
=
Velocity / 动量

β
=
过去信息保留程度
```

常见：

```text
β = 0.9
```

直觉：

```text
90% 过去趋势
+
当前 Gradient
```

---

## 十二、Momentum 为什么有效？

假设：

真正应该一直向右走

但 Gradient：

```text
右
右
左
右
右
左
右
```

SGD：

跟着每次梯度左右晃

Momentum：

```text
过去连续向右
↓
形成惯性
↓
偶尔一次向左
不会立刻改变整体方向
```

所以通常：

```text
减少震荡
+
加快某些方向的收敛
```

---

## 十三、PyTorch 中的 SGD + Momentum

普通 SGD：

```python
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)
```

加入 Momentum：

```python
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9
)
```

是不是非常简单？

但现在你知道：

```python
momentum=0.9
```

背后不是一个随便的参数。

它意味着优化器开始拥有：

过去梯度方向的“记忆”。

---

## 十四、Adam 为什么出现？

Momentum 解决了一部分问题。

但还有另一个问题。

假设模型有两个参数：

```text
w1
w2
```

它们的 Gradient：

```text
w1 gradient = 100

w2 gradient = 0.001
```

如果所有参数都使用完全一样的 Learning Rate：

```text
lr = 0.01
```

那么：

```text
w1 更新很大
w2 更新很小
```

不同参数的梯度尺度可能差别巨大。

于是我们希望：

每个参数能够拥有自适应的更新尺度。

这就是 Adam 的核心思想之一。

---

## 十五、Adam 是什么？

Adam：

**Adaptive Moment Estimation**

可以粗略理解成：

```text
Momentum
+
Adaptive Learning Rate
```

Adam 会维护两类统计：

```text
一阶矩
≈
梯度平均方向

二阶矩
≈
梯度平方的平均
```

通常写：

```text
m
=
First Moment

v
=
Second Moment
```

---

## 十六、Adam 的第一部分：Momentum

Adam：

```text
m_t = β1 · m_{t-1} + (1 - β1) · g_t
```

它记录：

梯度平均方向

类似 Momentum。

常见：

```text
β1 = 0.9
```

---

## 十七、Adam 的第二部分：Gradient Scale

Adam 同时记录：

```text
v_t = β2 · v_{t-1} + (1 - β2) · g_t²
```

即：

梯度平方的移动平均

常见：

```text
β2 = 0.999
```

它能帮助判断：

```text
这个参数过去梯度通常很大？

还是很小？
```

然后自适应调整更新尺度。

---

## 十八、Adam 的直觉

不用死记完整公式。

今天最重要的是理解：

```text
SGD
=
当前梯度

Momentum
=
当前梯度
+
历史方向

Adam
=
历史方向
+
不同参数自适应步长
```

这三个层次一定要建立起来。

---

## 十九、为什么 Adam 在深度学习里这么常见？

因为它通常：

- 收敛较快
- 对 Learning Rate 相对不那么敏感
- 适合复杂神经网络
- 对不同尺度参数适应性较好

所以：

Transformer

NLP

很多深度学习任务

里都非常常见。

我们 Day11 / Day12 的情感分类模型就使用：

```python
torch.optim.Adam(...)
```

---

## 二十、PyTorch Adam

```python
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)
```

默认重要参数大致包括：

```text
beta1 = 0.9
beta2 = 0.999
```

所以以前我们只写：

```python
Adam(...)
```

实际上背后维护了比 SGD 更多的状态。

---

## 二十一、那 AdamW 又是什么？

现在进入今天最重要的第四个优化器：

**AdamW**

如果以后你看 Transformer / LLM 训练代码，会非常经常看到：

```python
torch.optim.AdamW(...)
```

而不是：

```python
torch.optim.Adam(...)
```

为什么？

核心涉及：

**Weight Decay**

---

## 二十二、什么是 Weight Decay？

模型训练可能把参数学得越来越大。

例如：

```text
weight:

1
↓
5
↓
20
↓
100
```

我们有时候希望：

不要让参数无约束地变得特别大。

一种经典思想就是：

对大权重进行惩罚

这和：

**Regularization**

有关。

Day14 会专门学习过拟合和正则化。

今天先知道：

**Weight Decay**

是一种常见的正则化 / 参数收缩机制。

---

## 二十三、Adam 和 AdamW 最大区别在哪里？

这里很多教程会简单说：

```text
AdamW = Adam + Weight Decay
```

这句话方向没错，但不够准确。

Adam 也可以设置：

```python
weight_decay=...
```

关键差异在于：

> AdamW 把 Weight Decay 与 Adam 的梯度自适应更新解耦。

也就是：

**Decoupled Weight Decay**

这也是名字：

AdamW

里的：

W

所强调的东西。

---

## 二十四、为什么要解耦？

传统 L2 Regularization 可以理解为把：

```text
λw
```

加入 Gradient。

但 Adam 会对 Gradient 做：

一阶矩

二阶矩

自适应缩放

于是 L2 惩罚项也会受到 Adam 自适应机制影响。

AdamW 则把：

梯度优化

和：

权重衰减

分开处理。

粗略理解：

```text
Adam：

Gradient
+
L2
↓
一起进入 Adam 自适应更新


AdamW：

Gradient
↓
Adam 更新

同时

Weight
↓
单独 Decay
```

这使 weight decay 的含义更加直接。

---

## 二十五、AdamW 的直觉公式

可以粗略理解成：

```text
Parameter Update
=
Adam Update
+
独立的 Weight Decay
```

例如：

```text
w_new
=
w
-
AdamStep
-
lr × weight_decay × w
```

实际实现有更多细节，但今天理解到这里就足够。

---

## 二十六、为什么 Transformer 经常使用 AdamW？

因为 Transformer：

- 参数多
- 模型深
- 容易过拟合
- 训练复杂

AdamW 同时具有：

```text
Adam 的自适应优化能力
+
更合理的 Weight Decay
```

因此成为 Transformer 训练非常常见的选择。

等 Day18 训练自己的 MiniGPT，我们也会优先考虑：

```python
torch.optim.AdamW
```

到那时你不会再把它当成一个莫名其妙的 API。

---

## 二十七、四种优化器放在一起

| Optimizer | 核心思想 | 特点 |
|-----------|----------|------|
| SGD | 当前 Gradient | 简单、直接 |
| SGD + Momentum | Gradient + 历史方向 | 减少震荡 |
| Adam | Momentum + 自适应尺度 | 收敛通常较快 |
| AdamW | Adam + 解耦 Weight Decay | Transformer 常见 |

可以记成：

```text
SGD
 │
 ↓
Momentum
 │
 ↓
Adam
 │
 ↓
AdamW
```

不是说后一个永远比前一个“高级且更好”，而是我们逐渐增加了不同的优化机制。

---

## 二十八、今天真正的核心实践

我们不用四个不同数据集。

就用同一个金融情感分类模型：

```text
同样的数据
同样的模型
同样的初始化
```

分别训练：

```text
SGD

SGD + Momentum

Adam

AdamW
```

然后比较：

**Loss Curve**

这样最有意义。

## 二十九、完整实验程序

创建：

`day13_optimizer_compare.py`

完整代码：

```python
import torch
import torch.nn as nn

from torch.utils.data import (
    Dataset,
    DataLoader
)

import matplotlib.pyplot as plt


# ============================================================
# 1. 固定随机种子
# ============================================================

torch.manual_seed(42)


# ============================================================
# 2. 金融情感数据
# ============================================================

samples = [

    # Positive
    ("公司业绩大幅增长", 1),
    ("净利润同比增长", 1),
    ("公司获得重大订单", 1),
    ("营业收入创新高", 1),
    ("公司上调全年业绩预期", 1),
    ("主营业务持续增长", 1),
    ("公司盈利能力明显改善", 1),
    ("产品销售收入快速增长", 1),

    # Negative
    ("公司业绩大幅下降", 0),
    ("净利润同比下滑", 0),
    ("公司出现重大亏损", 0),
    ("营业收入明显下降", 0),
    ("公司下调全年业绩预期", 0),
    ("主营业务持续恶化", 0),
    ("公司盈利能力明显下降", 0),
    ("产品销售收入大幅下滑", 0),
]


# ============================================================
# 3. Vocabulary
# ============================================================

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


vocab = {
    PAD_TOKEN: 0,
    UNK_TOKEN: 1
}


for text, label in samples:

    for char in text:

        if char not in vocab:

            vocab[char] = len(vocab)


MAX_LEN = 16


# ============================================================
# 4. Encoder
# ============================================================

def encode(text):

    ids = []

    # --------------------------------------------------------
    # 中文字符 -> Token ID
    # --------------------------------------------------------

    for char in text:

        token_id = vocab.get(
            char,
            vocab[UNK_TOKEN]
        )

        ids.append(
            token_id
        )


    # --------------------------------------------------------
    # Truncation
    # --------------------------------------------------------

    ids = ids[:MAX_LEN]


    # --------------------------------------------------------
    # Padding
    # --------------------------------------------------------

    while len(ids) < MAX_LEN:

        ids.append(
            vocab[PAD_TOKEN]
        )


    return ids


# ============================================================
# 5. Dataset
# ============================================================

class SentimentDataset(Dataset):

    def __init__(
        self,
        samples
    ):

        self.samples = samples


    def __len__(self):

        return len(
            self.samples
        )


    def __getitem__(
        self,
        index
    ):

        text, label = (
            self.samples[index]
        )


        token_ids = torch.tensor(

            encode(text),

            dtype=torch.long
        )


        label = torch.tensor(

            label,

            dtype=torch.long
        )


        return (
            token_ids,
            label
        )


# ============================================================
# 6. Model
# ============================================================

class SentimentModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embed_dim=32
    ):

        super().__init__()


        # Token Embedding

        self.embedding = nn.Embedding(

            vocab_size,

            embed_dim,

            padding_idx=0
        )


        # 二分类：
        #
        # 0 = Negative
        # 1 = Positive

        self.classifier = nn.Linear(

            embed_dim,

            2
        )


    def forward(self, x):

        # x:
        #
        # [B, T]


        # ----------------------------------------------------
        # Embedding
        # ----------------------------------------------------

        embeddings = self.embedding(
            x
        )

        # [B, T, C]


        # ----------------------------------------------------
        # PAD Mask
        # ----------------------------------------------------

        mask = (
            x != 0
        ).unsqueeze(-1)


        # ----------------------------------------------------
        # 清除 Padding
        # ----------------------------------------------------

        embeddings = (
            embeddings
            *
            mask
        )


        # ----------------------------------------------------
        # Sum
        # ----------------------------------------------------

        summed = embeddings.sum(
            dim=1
        )


        # ----------------------------------------------------
        # 有效 Token 数量
        # ----------------------------------------------------

        lengths = mask.sum(
            dim=1
        ).clamp(
            min=1
        )


        # ----------------------------------------------------
        # Mean Pooling
        # ----------------------------------------------------

        pooled = (
            summed
            /
            lengths
        )


        # ----------------------------------------------------
        # Classification
        # ----------------------------------------------------

        logits = self.classifier(
            pooled
        )


        return logits


# ============================================================
# 7. 创建 Dataset
# ============================================================

dataset = SentimentDataset(
    samples
)


# ============================================================
# 8. Training Function
# ============================================================
#
# optimizer_name：
#
# "sgd"
# "momentum"
# "adam"
# "adamw"
#

def train_model(
    optimizer_name,
    epochs=100
):


    # ========================================================
    # 每次重新固定随机种子
    # ========================================================
    #
    # 非常重要！
    #
    # 这样四个模型尽量从相同初始化开始，
    # 比较优化器才更公平。
    #

    torch.manual_seed(42)


    # ========================================================
    # 创建新的模型
    # ========================================================

    model = SentimentModel(

        vocab_size=len(vocab),

        embed_dim=32
    )


    # ========================================================
    # 创建新的 DataLoader
    # ========================================================
    #
    # 这里为了让优化器对比更直观，
    # 使用固定顺序。
    #
    # 如果 shuffle=True，
    # 不同随机 Batch 顺序也会影响 Loss Curve。
    #

    loader = DataLoader(

        dataset,

        batch_size=4,

        shuffle=False
    )


    # ========================================================
    # Loss
    # ========================================================

    criterion = (
        nn.CrossEntropyLoss()
    )


    # ========================================================
    # 根据名字创建 Optimizer
    # ========================================================

    if optimizer_name == "sgd":

        optimizer = torch.optim.SGD(

            model.parameters(),

            lr=0.1
        )


    elif optimizer_name == "momentum":

        optimizer = torch.optim.SGD(

            model.parameters(),

            lr=0.1,

            momentum=0.9
        )


    elif optimizer_name == "adam":

        optimizer = torch.optim.Adam(

            model.parameters(),

            lr=0.01
        )


    elif optimizer_name == "adamw":

        optimizer = torch.optim.AdamW(

            model.parameters(),

            lr=0.01,

            weight_decay=0.01
        )


    else:

        raise ValueError(
            f"Unknown optimizer: "
            f"{optimizer_name}"
        )


    # ========================================================
    # 保存 Loss Curve
    # ========================================================

    loss_history = []


    # ========================================================
    # Training
    # ========================================================

    for epoch in range(epochs):


        model.train()


        total_loss = 0.0

        total_samples = 0


        # ====================================================
        # Mini-Batch
        # ====================================================

        for batch_x, batch_y in loader:


            # -----------------------------------------------
            # Clear Gradient
            # -----------------------------------------------

            optimizer.zero_grad()


            # -----------------------------------------------
            # Forward
            # -----------------------------------------------

            logits = model(
                batch_x
            )


            # -----------------------------------------------
            # Loss
            # -----------------------------------------------

            loss = criterion(
                logits,
                batch_y
            )


            # -----------------------------------------------
            # Backward
            # -----------------------------------------------

            loss.backward()


            # -----------------------------------------------
            # Update
            # -----------------------------------------------

            optimizer.step()


            # -----------------------------------------------
            # 统计 Loss
            # -----------------------------------------------

            batch_size = (
                batch_x.size(0)
            )


            total_loss += (
                loss.item()
                *
                batch_size
            )


            total_samples += (
                batch_size
            )


        # ====================================================
        # Epoch Average Loss
        # ====================================================

        average_loss = (

            total_loss
            /
            total_samples
        )


        loss_history.append(
            average_loss
        )


    # ========================================================
    # 返回训练后的模型 + Loss
    # ========================================================

    return (
        model,
        loss_history
    )


# ============================================================
# 9. 分别训练四个模型
# ============================================================

sgd_model, sgd_loss = train_model(
    "sgd"
)


momentum_model, momentum_loss = train_model(
    "momentum"
)


adam_model, adam_loss = train_model(
    "adam"
)


adamw_model, adamw_loss = train_model(
    "adamw"
)


# ============================================================
# 10. 输出最终 Loss
# ============================================================

print(
    "Final Loss:"
)


print(
    f"SGD      : "
    f"{sgd_loss[-1]:.6f}"
)


print(
    f"Momentum : "
    f"{momentum_loss[-1]:.6f}"
)


print(
    f"Adam     : "
    f"{adam_loss[-1]:.6f}"
)


print(
    f"AdamW    : "
    f"{adamw_loss[-1]:.6f}"
)


# ============================================================
# 11. 绘制 Loss Curve
# ============================================================

plt.figure(
    figsize=(10, 6)
)


plt.plot(
    sgd_loss,
    label="SGD"
)


plt.plot(
    momentum_loss,
    label="SGD + Momentum"
)


plt.plot(
    adam_loss,
    label="Adam"
)


plt.plot(
    adamw_loss,
    label="AdamW"
)


plt.xlabel(
    "Epoch"
)


plt.ylabel(
    "Loss"
)


plt.title(
    "Optimizer Comparison"
)


plt.legend()


plt.grid(
    True,
    alpha=0.3
)


plt.tight_layout()


plt.show()
```

到这里，`day13_optimizer_compare.py` 完整。

## 三十、这个实验最重要的不是“谁赢了”

运行：

```bash
python day13_optimizer_compare.py
```

你会得到四条 Loss Curve。

但不要得出：

```text
AdamW 一定比 Adam 好。
```

或者：

```text
Adam 一定比 SGD 好。
```

因为我们这里只有：

- 16 条数据
- 一个极小模型
- 不同 Optimizer 还用了不同 LR
- 没有 Validation Set

所以这不是科学 benchmark。

真正要观察的是：

```text
不同 Optimizer
        ↓
相同模型训练
        ↓
参数更新轨迹不同
        ↓
Loss Curve 不同
```

这才是今天实验的目的。

---

## 三十一、为什么四个 Optimizer 的 Learning Rate 不一样？

你可能注意到了：

```text
SGD:
lr=0.1
```

而：

```text
Adam:
lr=0.01
```

为什么不全部：

```text
lr = 0.01
```

因为：

> 不同 Optimizer 的 Learning Rate 数值不能简单横向等价。

例如：

```text
SGD lr=0.1
```

和：

```text
Adam lr=0.1
```

行为可能完全不同。

所以现实中：

```text
Optimizer
+
Learning Rate
```

应该作为一个整体调参。

---

## 三十二、真正公平的 Optimizer 比较其实很难

如果要科学比较：

SGD

Adam

AdamW

应该分别给它们寻找：

- 合适 Learning Rate
- 合适 Momentum
- 合适 Weight Decay
- 合适 Scheduler

然后：

- 相同数据
- 相同模型
- 相同初始化
- 相同 Train / Validation
- 相同训练预算

最后比较：

- Validation Loss
- Accuracy
- 训练速度
- 泛化

而不是：

谁 100 Epoch 后的 Training Loss 最低

这一点以后做模型实验一定要有意识。

---

## 三十三、今天再做一个非常有价值的实验：Learning Rate

把 SGD：

```text
lr=0.1
```

分别改成：

```text
lr=1.0
lr=0.1
lr=0.01
lr=0.001
```

观察 Loss Curve。

你很可能看到：

```text
LR 太大
→ 震荡甚至发散

LR 适中
→ 快速下降

LR 太小
→ 下降非常慢
```

这个实验会让你真正理解：

> Learning Rate 不是“随便填个 0.001”。

---

## 三十四、Optimizer 里到底保存了什么？

SGD：

主要根据当前 Gradient

Momentum：

除了模型参数，还要保存：

**Velocity**

Adam：

还要保存：

```text
m
第一阶矩

v
第二阶矩
```

所以 Adam 的 Optimizer State 会占额外内存。

这件事情训练大模型时非常重要。

---

## 三十五、为什么训练大模型特别吃显存？

很多人会以为：

```text
模型参数 10GB
→
训练只需要 10GB
```

完全不是。

训练还需要：

```text
模型参数
+
Gradient
+
Activation
+
Optimizer State
```

如果使用 Adam：

还要保存 m

还要保存 v

所以：

> 训练模型的显存需求远大于只做推理。

这也是为什么你自己的 Mac 可以比较轻松地：

运行某些模型

但不意味着可以：

从零训练同规模模型

后面 MiniGPT 很小，所以我们可以自己训练。

---

## 三十六、AdamW 的 Weight Decay 应该作用于所有参数吗？

这是一个稍微进阶但非常值得知道的问题。

实际 Transformer 训练中，经常不会对所有参数都做 Weight Decay。

例如常见做法是：

```text
Linear Weight
→ Weight Decay

Bias
→ 不 Decay

LayerNorm 参数
→ 通常不 Decay
```

因此实际工程代码有时会：

```python
optimizer_grouped_parameters = [
    {
        "params": decay_params,
        "weight_decay": 0.01
    },
    {
        "params": no_decay_params,
        "weight_decay": 0.0
    }
]
```

今天不用实现。

等 MiniGPT 阶段如果需要，我们再正式做。

现在只建立意识：

`AdamW(weight_decay=...)` 在真实大型模型里还可能进一步进行参数分组。

---

## 三十七、Optimizer 和量化有什么关系？

第二阶段我们会训练：

```text
PE
PB
ROE
Momentum
Volatility
...
↓
模型
↓
未来 20 日收益率
```

如果使用：

- LinearRegression
- LightGBM
- CatBoost

这些模型各自有自己的优化机制，不一定使用 PyTorch Adam。

但如果以后使用：

- MLP
- LSTM
- Transformer
- GNN

做量化模型：

```text
Loss
↓
Backward
↓
Optimizer
```

又完全回到今天的知识。

例如：

```text
因子
↓
MLP
↓
Future Return
↓
MSELoss
↓
AdamW
↓
更新模型
```

所以 Optimizer 是：

深度学习量化模型和语言模型共同的基础知识。

---

## 三十八、一个非常重要的模型训练思维

以后如果模型训练效果不好，不要马上：

- 增加模型层数
- 换 Transformer
- 加参数

应该先检查：

```text
数据有没有问题？

Label 有没有问题？

Loss 是否合理？

Learning Rate 是否合理？

Optimizer 是否合适？

Batch Size 是否合理？

有没有 Overfitting？

Gradient 是否正常？
```

很多模型训练失败，并不是：

“模型不够高级”。

而是整个训练系统中的某个环节出了问题。

---

## 三十九、Day13 今日作业

### 理论题 1

`loss.backward()` 和 Optimizer 分别负责什么？

### 理论题 2

SGD 最核心的参数更新公式是什么？

### 理论题 3

Learning Rate 太大和太小分别有什么问题？

### 理论题 4

Momentum 相比普通 SGD 增加了什么？

### 理论题 5

Adam 相比 Momentum 又增加了什么核心能力？

### 理论题 6

Adam 中一阶矩和二阶矩大致分别表示什么？

### 理论题 7

Adam 与 AdamW 最重要的区别是什么？

### 理论题 8

为什么 Adam 通常比普通 SGD 占用更多训练内存？

### 理论题 9

为什么不能只根据 Training Loss 判断哪个 Optimizer 最好？

### 理论题 10

为什么不同 Optimizer 不能简单使用完全相同的 Learning Rate 后直接比较？

---

## 四十、作业参考答案

### 1

`loss.backward()`

负责：

根据 Loss 计算模型参数的 Gradient。

`optimizer.step()`

负责：

根据 Gradient 和优化算法真正修改参数。

所以：

```text
Backward
=
告诉你往哪里走

Optimizer
=
决定怎么走，并真正迈一步
```

### 2

SGD 最基本：

```text
θ_new = θ - η g
```

其中：

```text
θ = 参数
η = Learning Rate
g = Gradient
```

即：

```text
参数
=
参数
-
学习率 × 梯度
```

### 3

Learning Rate 太大：

- 震荡
- 不稳定
- 甚至发散

太小：

- 收敛很慢
- 训练时间过长

所以需要找到合适范围。

### 4

Momentum 增加：

历史梯度方向的累积信息。

因此不会完全被当前一次 noisy gradient 牵着走。

可以减少某些方向的震荡，并加快稳定方向的移动。

### 5

Adam 在 Momentum 类思想基础上，又利用梯度平方等统计信息：

针对不同参数自适应调整更新尺度。

可以粗略记：

```text
Adam
=
Momentum
+
Adaptive Step Size
```

### 6

一阶矩：

```text
m
≈
梯度的移动平均
≈
方向
```

二阶矩：

```text
v
≈
梯度平方的移动平均
≈
梯度尺度
```

Adam 综合二者决定参数更新。

### 7

AdamW 的关键是：

把 Weight Decay 与 Adam 的梯度自适应更新解耦。

因此：

```text
AdamW
≠
简单粗暴理解成“Adam 多了一个参数”
```

而是：

```text
Adaptive Optimization
+
Decoupled Weight Decay
```

### 8

因为 SGD 主要需要：

```text
Parameter
Gradient
```

而 Adam 还要为参数维护：

```text
First Moment m
Second Moment v
```

因此 Optimizer State 更多，占用额外内存。

### 9

Training Loss 很低可能只是：

Overfitting

真正应该考虑：

- Validation Loss
- 泛化能力
- 训练稳定性
- 训练成本
- 最终任务指标

尤其未来量化里：

MSE 最低

也不一定代表：

RankIC 最高

策略收益最好

### 10

因为不同 Optimizer 的更新机制不同。

同一个：

```text
lr = 0.1
```

在 SGD 和 Adam 中的实际训练行为完全可能不同。

所以公平比较需要：

分别为不同 Optimizer 调整合理的超参数。

---

## 四十一、今日实践任务

今天建议你至少真正运行两个实验。

### 实验 1：手写 SGD

运行：

`day13_manual_sgd.py`

重点观察：

```text
w
0
↓
0.6
↓
1.08
↓
1.464
↓
...
↓
3
```

以及：

```text
Loss
9
↓
5.76
↓
3.6864
↓
...
↓
0
```

这个实验的意义是让你真正理解：

`optimizer.step()`

背后的最基本思想并不神秘：

```text
Parameter
=
Parameter
-
Learning Rate × Gradient
```

### 实验 2：四种 Optimizer 对比

运行：

`day13_optimizer_compare.py`

比较：

- SGD
- SGD + Momentum
- Adam
- AdamW

的 Loss Curve。

重点观察的不是“谁最后第一”，而是：

1. 谁下降得更快？
2. 谁前期比较慢？
3. 谁的曲线更稳定？
4. Momentum 和普通 SGD 有什么区别？
5. Adam 和 SGD 的训练轨迹有什么区别？
6. Adam 和 AdamW 在这个小模型上差异大不大？

尤其最后一个问题很重要。

你可能发现：

Adam

和

AdamW

在这个只有 16 条数据的小模型上看起来区别不大。

这是完全正常的。

因为 AdamW 的价值不是：

“任何模型训练 10 秒就明显碾压 Adam”。

它的优势更多体现在合理的正则化设计和更复杂训练环境中。

---

## 四十二、实验 3：Learning Rate 对比

这是今天我非常建议额外做的实验。

拿 SGD：

```python
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.1
)
```

分别测试：

```text
1.0
0.1
0.01
0.001
```

记录 Loss。

你甚至可以写成：

```python
learning_rates = [
    1.0,
    0.1,
    0.01,
    0.001
]
```

然后分别训练。

最终画：

```text
Loss
│
│  lr=1.0
│  /\/\/\
│
│\
│ \        lr=0.1
│  \____
│
│   \_____ lr=0.01
│
│     \    lr=0.001
│      \
└──────────────── Epoch
```

实际曲线不一定和这个示意完全一样。

你真正要建立的是一个意识：

> Optimizer 很重要，但 Learning Rate 往往更加重要。

同一个 Adam：

```text
lr = 1
```

可能直接训练失败。

而：

```text
lr = 0.001
```

可能非常稳定。

所以以后看到：

```python
optimizer = AdamW(
    model.parameters(),
    lr=3e-4
)
```

不要只关注：

AdamW

还要看：

`3e-4`

是多少。

---

## 四十三、一个建议：打印 Optimizer State

这个实验很适合你这种程序员。

例如 Adam：

```python
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)
```

训练一个 Step 后：

```python
print(
    optimizer.state_dict()
)
```

你会看到：

```text
state
param_groups
```

`state` 里面会有 Adam 为参数维护的内部状态。

你会真正意识到：

Optimizer

不是一个：

`step()` 函数

那么简单。

它本身也是一个有状态对象：

```text
Optimizer
│
├── Learning Rate
├── Parameter Groups
├── Momentum State
├── First Moment
├── Second Moment
├── Weight Decay
└── Step Count
```

这也是以后保存训练 Checkpoint 时，为什么经常不仅保存：

```python
model.state_dict()
```

还要保存：

```python
optimizer.state_dict()
```

因为如果你想从中断位置继续训练：

Optimizer 自己的状态也很重要。

这一点后面 MiniGPT 训练时我们还会真正实践。

---

## 四十四、把 Day10～Day13 串起来

这四天实际上组成了一个完整的训练系统：

```text
                    Dataset
                       ↓
                   DataLoader
                       ↓
                     Batch
                       ↓
                     Model
                       ↓
                    Logits
                       ↓
                    Target
                       ↓
              Cross Entropy
                       ↓
                     Loss
                       ↓
                 backward()
                       ↓
                   Gradient
                       ↓
                   Optimizer
              ┌────────┼────────┐
              ↓        ↓        ↓
             SGD     Adam     AdamW
              │        │        │
              └────────┼────────┘
                       ↓
                Parameter Update
                       ↓
                  Next Batch
```

对应课程：

**Day10**

Loss 是什么？

**Day11**

Backward 和 Training Loop 是什么？

**Day12**

数据怎么一批一批送进模型？

**Day13**

Gradient 到底怎么变成参数更新？

现在你已经基本看懂了：

神经网络训练系统的核心闭环。

---

## 四十五、但是我们还有一个危险的问题

假设：

```text
Training Loss

0.7
↓
0.3
↓
0.1
↓
0.01
↓
0.0001
```

是不是：

Loss 越低越好？

不一定。

模型可能已经把：

16 条训练数据

全部背下来了。

于是：

```text
Training Accuracy
=
100%
```

但给一句没见过的：

```text
受需求疲软影响，公司盈利承压
```

模型：

完全不会

这就是：

**Overfitting**

所以接下来 Day14 非常关键。

我们第一次不再只关注：

Training Loss

而要同时观察：

```text
Training Loss

Validation Loss
```

可能出现：

```text
Loss
│
│\
│ \                 Validation
│  \              __/￣￣￣￣
│   \          ___/
│    \      __/
│     \____/
│
│      \________________ Training
│
└──────────────────────── Epoch
```

这张图以后会成为你训练模型最重要的诊断工具之一。

---

## Day 13 最重要的一句话

> Gradient 告诉模型参数应该往哪个方向变化，而 Optimizer 决定如何利用当前和历史 Gradient 真正更新参数。

四个优化器可以压缩成：

```text
SGD
=
当前梯度


Momentum
=
当前梯度
+
历史方向


Adam
=
历史方向
+
自适应更新尺度


AdamW
=
Adam
+
解耦 Weight Decay
```

而整个训练过程现在可以浓缩成：

```python
optimizer.zero_grad()

logits = model(x)

loss = criterion(
    logits,
    y
)

loss.backward()

optimizer.step()
```

这五步以后无论你训练：

- MLP
- CNN
- LSTM
- Transformer
- MiniGPT
- 量化神经网络
- GNN

都会反复出现。

Day13 到这里完整结束。

---

## 预告：Day 14

下一课按照正式计划进入：

**Day14：Overfitting、Validation Set、Regularization 与 Dropout**

我们会故意制造一个过拟合的金融情感模型，第一次同时画：

```text
Train Loss
VS
Validation Loss
```

然后加入：

- Dropout
- Weight Decay
- Early Stopping

观察它们怎样影响泛化能力。

这一天也会第一次真正解释一个机器学习里非常重要的问题：

> 为什么 Training Loss 越低，模型反而可能越差？

