# Day 10：Logits、Softmax、Cross Entropy 与 Loss——模型到底是怎么“知道自己错了”的？

前 9 天，我们主要解决的是：

> 模型怎么完成一次预测？

现在链路已经非常完整：

```text
文本
 ↓
Tokenizer
 ↓
Token IDs
 ↓
Token Embedding
+
Position Embedding
 ↓
Transformer Blocks
 ↓
LM Head
 ↓
Logits
 ↓
下一个 Token
```

但这里有一个根本问题还没有解决：

> 模型刚初始化的时候参数几乎是随机的，它凭什么慢慢学会“正确答案”？

答案就是今天的：

```text
Logits
   ↓
Softmax
   ↓
Probability
   ↓
Cross Entropy
   ↓
Loss
   ↓
Backward
   ↓
模型学习
```

今天非常重要，因为从 Day10 开始，我们正式从：

模型结构

进入：

模型训练。

---

## 一、先从最简单的问题开始

假设我们只有三个 Token：

- 上涨
- 下跌
- 震荡

词表：

| Token | ID |
|-------|----|
| 上涨 | 0 |
| 下跌 | 1 |
| 震荡 | 2 |

现在输入：

> 公司净利润同比增长100%，股价可能

正确答案假设是：

上涨

也就是：

```text
target = 0
```

但是模型刚开始不会。

它可能输出：

| Token | 分数 |
|-------|------|
| 上涨 | 1.2 |
| 下跌 | 3.5 |
| 震荡 | 0.8 |

这三个数字就是：

**Logits**

---

## 二、Logits 到底是什么？

Logits 是：

模型对每一个候选类别/Token 给出的原始分数。

例如：

| Token | Logit |
|-------|-------|
| 上涨 | 1.2 |
| 下跌 | 3.5 |
| 震荡 | 0.8 |

注意：

它们不是概率。

因为：

```text
1.2 + 3.5 + 0.8 ≠ 1
```

甚至 Logit 可以是：

-10 / 3.7 / 20.5

都没问题。

所以：

```text
Logits ≠ Probability
```

---

## 三、Logits 从哪里来的？

还记得 Day8 的：

```text
Transformer
↓
LM Head
↓
Logits
```

假设：

```text
Embedding Dim = 768
Vocabulary Size = 50000
```

Transformer 最后的 Hidden State：

768 维

经过：

```python
lm_head = nn.Linear(
    768,
    50000
)
```

得到：

50000 个数字

也就是：

每一个 Vocabulary Token 都有一个 Logit

所以：

```text
Hidden State
[768]
↓
LM Head
↓
Logits
[50000]
```

---

## 四、怎么把 Logits 变成概率？

使用：

**Softmax**

假设：

| Token | Logit |
|-------|-------|
| 上涨 | 1.2 |
| 下跌 | 3.5 |
| 震荡 | 0.8 |

Softmax 会把它们转换成：

| Token | 概率 |
|-------|------|
| 上涨 | 约 0.085 |
| 下跌 | 约 0.858 |
| 震荡 | 约 0.057 |

满足：

```text
0.085 + 0.858 + 0.057 = 1
```

于是我们就得到：

| Token | 概率 |
|-------|------|
| 上涨 | 8.5% |
| 下跌 | 85.8% |
| 震荡 | 5.7% |

模型现在明显认为：

下跌最可能。

但正确答案其实是：

上涨

模型错得很严重。

---

## 五、Softmax 的公式

Softmax：

```text
p_i = e^(z_i) / Σ_j e^(z_j)
```

其中：

`z_i` = 某个 Token 的 Logit

今天不需要背公式，但必须理解它做了两件事：

```text
任意实数 Logits
↓
全部转换为正数
↓
归一化
↓
总和 = 1
```

最终形成概率分布。

---

## 六、我们手算一次 Softmax

假设：

```text
Logits:
上涨 = 1
下跌 = 2
震荡 = 3
```

第一步：

```text
e¹ ≈ 2.718
e² ≈ 7.389
e³ ≈ 20.086
```

总和：

```text
2.718 + 7.389 + 20.086 = 30.193
```

于是：

```text
上涨：2.718 / 30.193 ≈ 0.090
下跌：7.389 / 30.193 ≈ 0.245
震荡：20.086 / 30.193 ≈ 0.665
```

所以：

```text
[1, 2, 3]
↓
Softmax
↓
[0.090, 0.245, 0.665]
```

模型认为：

震荡最可能。

---

## 七、今日第一个实践：自己计算 Softmax

创建：`day10_softmax.py`

```python
# ============================================================
# Day10 实验1：Softmax 把 Logits 变成概率
# ============================================================

import torch
import torch.nn.functional as F


# 三个候选 Token 的原始分数
logits = torch.tensor([
    1.0,   # Token 0
    2.0,   # Token 1
    3.0,   # Token 2
])


# dim=0：在这一组分数上做 Softmax
probabilities = F.softmax(
    logits,
    dim=0
)


print("Logits:")
print(logits)

print("\nProbabilities:")
print(probabilities)

print("\nSum:")
print(
    probabilities.sum()
)   # 应该接近 1.0
```

运行：

```bash
python day10_softmax.py
```

应该看到类似：

```text
tensor([0.0900, 0.2447, 0.6652])
```

以及：

```text
Sum: tensor(1.)
```

---

## 八、一个非常重要的问题：Softmax 怎么体现“相对竞争”？

比较：

`[1, 2, 3]`

和：

`[10, 11, 12]`

它们 Softmax 是什么？

你可以实验：

```python
a = torch.tensor([
    1.0,
    2.0,
    3.0
])

b = torch.tensor([
    10.0,
    11.0,
    12.0
])


print(
    F.softmax(a, dim=0)
)

print(
    F.softmax(b, dim=0)
)
```

你会发现：

结果几乎一样。

为什么？

因为 Softmax 更关心：

Logit 之间的相对差距。

而不是绝对大小。

```text
1 → 2 → 3   差距：1, 1
10 → 11 → 12 差距：1, 1
```

---

## 九、模型知道概率以后，怎么知道自己“错多少”？

现在进入今天真正的核心。

假设：

正确答案：上涨

模型预测：

| Token | 概率 |
|-------|------|
| 上涨 | 0.90 |
| 下跌 | 0.05 |
| 震荡 | 0.05 |

这个模型：

非常好

但另一个模型：

| Token | 概率 |
|-------|------|
| 上涨 | 0.10 |
| 下跌 | 0.80 |
| 震荡 | 0.10 |

明显很差。

我们需要一个数字衡量：

模型到底错得有多严重？

这个数字就是：

**Loss**

---

## 十、分类任务最常见的 Loss：Cross Entropy

语言模型本质上可以看成一个超级大的分类问题。

假设 Vocabulary：

50000 Token

模型每次都在回答：

这 50000 个 Token 中，下一个到底是哪一个？

所以：

Next Token Prediction

本质可以理解为：

50000 分类问题

因此 GPT 训练大量使用：

**Cross Entropy Loss**

---

## 十一、Cross Entropy 的直觉

如果正确答案是：

上涨

模型给正确答案概率：

0.9

应该：

Loss 很小

如果给：

0.5

Loss：中等

如果只给：

0.01

应该：

Loss 很大

Cross Entropy 正好实现这种效果。

---

## 十二、单个正确类别时的公式

对于正确类别：

```text
Loss = -log(p_correct)
```

也就是：

只关心模型给“正确答案”分配了多少概率。

---

## 十三、手算一次

假设正确答案概率：

0.9

那么：

```text
Loss = -log(0.9) ≈ 0.105
```

很小。

如果：

`p = 0.5`

那么：

```text
Loss = -log(0.5) ≈ 0.693
```

如果：

`p = 0.1`

那么：

```text
Loss = -log(0.1) ≈ 2.303
```

所以：

| 正确答案概率 | Loss |
|--------------|------|
| 0.99 | 0.010 |
| 0.90 | 0.105 |
| 0.50 | 0.693 |
| 0.10 | 2.303 |
| 0.01 | 4.605 |

你应该看到一个非常漂亮的关系：

```text
正确答案概率 ↑
        ↓
      Loss ↓
```

反过来：

```text
模型越确信错误答案
        ↓
      Loss 越大
```

---

## 十四、为什么用 log？

一个很重要的原因是：

当模型对正确答案非常没有信心时，惩罚会迅速增加。

例如：

```text
p = 0.1
Loss = 2.303
```

而：

```text
p = 0.001
Loss ≈ 6.908
```

也就是说：

你可以不确定，但如果你非常自信地犯错，就会受到很大的惩罚。

这对训练非常合适。

---

## 十五、今日第二个实践：手算 Cross Entropy

创建：`day10_cross_entropy_manual.py`

```python
# ============================================================
# Day10 实验2：手算 Cross Entropy
# Loss = -log(正确答案的概率)
# ============================================================

import torch
import torch.nn.functional as F


# -------------------------
# Logits：三个候选 Token 的原始分数
# -------------------------

logits = torch.tensor([
    1.0,   # Token 0
    2.0,   # Token 1
    3.0,   # Token 2（分数最高）
])


# -------------------------
# Softmax → 概率
# -------------------------

probs = F.softmax(
    logits,
    dim=0
)


print("Probabilities:")
print(probs)


# -------------------------
# 假设正确答案是 Token 0
# -------------------------

target = 0


# 取出正确答案对应的概率
correct_prob = probs[
    target
]


print("\nCorrect Probability:")
print(correct_prob)


# -------------------------
# Cross Entropy：-log(p_correct)
# -------------------------

loss = -torch.log(
    correct_prob
)


print("\nLoss:")
print(loss)
```

这里正确答案是：

Token 0

但是模型最喜欢：

Token 2

所以 Loss 会比较大。

---

## 十六、换一个正确答案试试

改：

```python
target = 2
```

因为模型：

Token2 probability ≈ 0.665

所以 Loss 会明显下降。

这说明：

```text
预测越接近正确答案
↓
Loss越小
```

---

## 十七、PyTorch 实际上不用我们自己 Softmax

真正训练时通常不会这样写：

```python
probs = softmax(logits)
loss = -log(...)
```

而直接：

```python
loss = F.cross_entropy(
    logits,
    target
)
```

为什么？

因为 PyTorch 的 Cross Entropy 会直接接收：

Raw Logits

并在内部以数值更稳定的方式完成相应计算。

所以非常重要：

> CrossEntropyLoss 输入通常应该是 Logits，不要先手动 Softmax。

---

## 十八、今日第三个实践：PyTorch CrossEntropyLoss

创建：`day10_cross_entropy.py`

```python
# ============================================================
# Day10 实验3：直接用 F.cross_entropy
# 注意：传入的是 Logits，不要先 Softmax
# ============================================================

import torch
import torch.nn.functional as F


# Shape: [Batch, Classes] = [1, 3]
logits = torch.tensor([
    [1.0, 2.0, 3.0]
])


# Shape: [Batch] = [1]
# 表示第 0 个样本的正确答案是类别 0
target = torch.tensor([
    0
])


loss = F.cross_entropy(
    logits,
    target
)


print(
    "Loss:",
    loss.item()
)
```

注意 Shape：

```text
logits: [Batch, Classes] = [1, 3]
target: [Batch]          = [1]
```

---

## 十九、为什么 Target 不是 One-Hot？

你可能以前见过：

```text
上涨 = [1, 0, 0]
```

这种：

One-Hot

但 PyTorch 的普通分类 CrossEntropyLoss 通常可以直接使用：

```python
target = 0
```

表示：

正确类别 ID = 0

例如：

| Token | ID |
|-------|----|
| 上涨 | 0 |
| 下跌 | 1 |
| 震荡 | 2 |

target：

```python
torch.tensor([0])
```

即可。

这和语言模型特别契合。

因为 Tokenizer 本来就已经产生：

Token ID

---

## 二十、现在进入 GPT

假设一句话：

> 我 喜欢 学习 AI

Token IDs：

```text
[10, 20, 30, 40]
```

我们希望：

```text
输入： [10, 20, 30]
目标： [20, 30, 40]
```

也就是：

```text
位置1：10 → 20
位置2：10,20 → 30
位置3：10,20,30 → 40
```

---

## 二十一、GPT 输出的 Shape

假设：

```text
Batch = 2
Sequence = 4
Vocabulary = 10000
```

LM Head 输出：

```text
logits.shape = [2, 4, 10000]
```

什么意思？

对于：

- 2 个样本
- 每个样本 4 个位置
- 每个位置预测 10000 个 Token

所以：

```text
[B, T, V]
```

其中：

- B = Batch
- T = Sequence
- V = Vocabulary

这个 Shape 以后必须非常熟悉。

---

## 二十二、Target Shape 是什么？

目标：

```text
target.shape = [B, T]
```

例如：

`[2, 4]`

每个位置只需要告诉模型：

正确 Token ID 是多少

所以：

```text
Logits: [B, T, V]
Target: [B, T]
```

---

## 二十三、PyTorch CrossEntropy 怎么处理 GPT Shape？

这是非常重要的工程细节。

我们通常把：

`[B, T, V]`

reshape 成：

`[B*T, V]`

Target：

`[B, T]`

reshape：

`[B*T]`

然后：

```python
loss = F.cross_entropy(
    logits.view(-1, vocab_size),
    targets.view(-1)
)
```

这行代码以后你写 MiniGPT 会经常看到。

---

## 二十四、举一个具体例子

假设：

```text
Batch = 2
Sequence = 3
Vocabulary = 5
```

Logits：

`[2, 3, 5]`

意思是：

2 个样本 × 3 个位置 = 6 次预测

每次：

5 分类

reshape：

`[6, 5]`

Target：

`[2, 3]`

reshape：

`[6]`

于是 Cross Entropy 实际上是在做：

6 个独立的 5 分类任务

然后把 Loss 平均。

---

## 二十五、今日第四个实践：模拟 GPT Loss

创建：`day10_gpt_loss.py`

```python
# ============================================================
# Day10 实验4：模拟 GPT 的 [B,T,V] Loss
# 核心：flatten 后再做 Cross Entropy
# ============================================================

import torch
import torch.nn.functional as F


torch.manual_seed(42)


batch_size = 2
seq_len = 3
vocab_size = 5


# 模拟 GPT 输出 Logits: [B, T, V]
logits = torch.randn(
    batch_size,
    seq_len,
    vocab_size
)


# 模拟正确 Token ID: [B, T]
targets = torch.tensor([
    [1, 2, 3],
    [2, 4, 1]
])


print(
    "Original Logits:",
    logits.shape
)

print(
    "Targets:",
    targets.shape
)


# -------------------------
# Flatten：把所有位置展平成一次分类任务列表
# [B, T, V] → [B*T, V]
# [B, T]    → [B*T]
# -------------------------

flat_logits = logits.view(
    -1,
    vocab_size
)

flat_targets = targets.view(
    -1
)


print(
    "\nFlat Logits:",
    flat_logits.shape
)

print(
    "Flat Targets:",
    flat_targets.shape
)


# -------------------------
# Cross Entropy Loss
# -------------------------

loss = F.cross_entropy(
    flat_logits,
    flat_targets
)


print(
    "\nLoss:",
    loss.item()
)
```

应该看到：

```text
Original Logits: [2, 3, 5]
Targets: [2, 3]
Flat Logits: [6, 5]
Flat Targets: [6]
Loss: ...
```

具体 Loss 每次由随机初始化决定。

---

## 二十六、现在把 Day9 的 GPT Backbone 接上 LM Head

Day9 我们做到：

```text
Token IDs
↓
Token + Position Embedding
↓
Transformer Blocks
↓
Final Norm
↓
[B, T, C]
```

今天增加：

LM Head

Day9 的模型最后输出：

`[B, T, C]`

例如：

`[2, 16, 64]`

但是语言模型需要预测整个 Vocabulary。

假设：

`vocab_size = 10000`

所以需要：

```python
self.lm_head = nn.Linear(
    embed_dim,
    vocab_size
)
```

于是：

```text
[B, T, C]
    ↓
LM Head
    ↓
[B, T, V]
```

例如：

```text
[2, 16, 64]
↓
Linear(64, 10000)
↓
[2, 16, 10000]
```

这 10000 个值就是每个位置针对整个词表的 Logits。

---

## 二十七、写一个完整的语言模型 Forward

今天我们不正式组装 Day16 的 MiniGPT，而是用一个简化模型专门理解 Loss。

创建：`day10_language_model_loss.py`

```python
# ============================================================
# Day10 实验5：简化语言模型
# Embedding + LM Head + Cross Entropy
# 为了专注理解 Loss，暂时省略 Transformer Blocks
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleLanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        max_seq_len,
        embed_dim
    ):
        super().__init__()

        self.vocab_size = vocab_size

        self.token_embedding = nn.Embedding(
            vocab_size,
            embed_dim
        )

        self.position_embedding = nn.Embedding(
            max_seq_len,
            embed_dim
        )

        # Hidden → Vocabulary Logits
        self.lm_head = nn.Linear(
            embed_dim,
            vocab_size
        )


    def forward(
        self,
        token_ids,
        targets=None
    ):

        B, T = token_ids.shape

        positions = torch.arange(
            T,
            device=token_ids.device
        )

        # Token Embedding
        token_vectors = self.token_embedding(
            token_ids
        )

        # Position Embedding
        position_vectors = self.position_embedding(
            positions
        )

        # Transformer 输入：What + Where
        x = (
            token_vectors
            +
            position_vectors
        )

        # 为了专门学习 Loss，今天暂时省略 Transformer Blocks

        # Language Model Head → Logits [B, T, V]
        logits = self.lm_head(
            x
        )

        loss = None

        if targets is not None:

            # [B, T, V] → [B*T, V]
            # [B, T]    → [B*T]
            loss = F.cross_entropy(
                logits.reshape(
                    -1,
                    self.vocab_size
                ),
                targets.reshape(-1)
            )

        return logits, loss
```

---

## 二十八、测试模型

继续：

```python
torch.manual_seed(42)


model = SimpleLanguageModel(
    vocab_size=100,
    max_seq_len=16,
    embed_dim=32
)


inputs = torch.tensor([
    [10, 20, 30, 40],
    [20, 30, 40, 50]
])


# 目标相对输入向右错一位
targets = torch.tensor([
    [20, 30, 40, 50],
    [30, 40, 50, 60]
])


logits, loss = model(
    inputs,
    targets
)


print("Input Shape:", inputs.shape)
print("Target Shape:", targets.shape)
print("Logits Shape:", logits.shape)
print("Loss:", loss.item())
```

你应该看到：

```text
Input Shape: torch.Size([2, 4])
Target Shape: torch.Size([2, 4])
Logits Shape: torch.Size([2, 4, 100])
Loss: 某个数值
```

---

## 二十九、现在一定要理解这个 Loss 在算什么

输入第一行：

`[10, 20, 30, 40]`

目标：

`[20, 30, 40, 50]`

实际上模型完成：

```text
位置0：看到 10 → 预测 20
位置1：看到 10,20 → 预测 30
位置2：看到 10,20,30 → 预测 40
位置3：看到 10,20,30,40 → 预测 50
```

不过我们今天这个 SimpleLanguageModel 没有 Transformer，所以它实际上还不能利用完整的前文关系。

这里只是为了把：

```text
Embedding
↓
LM Head
↓
Logits
↓
Cross Entropy
↓
Loss
```

这条链真正跑通。

Day16 加入 Transformer 后，模型才会完整利用上下文。

---

## 三十、一个非常重要的区别：Loss 和 Accuracy

很多初学者会问：

为什么不用“预测对几个”直接训练？

例如：

真实：上涨

预测：下跌

Accuracy：0

但：

模型A：上涨 49%，下跌 51% —— 预测错了

模型B：上涨 1%，下跌 99% —— 也预测错了

如果只看 Accuracy：

模型A = 0，模型B = 0

完全一样。

但显然：

模型A 已经非常接近正确答案。

而模型B 错得非常自信。

Cross Entropy 可以区分这种差异：

- 模型A：Loss 较小
- 模型B：Loss 很大

所以：

> Loss 不只是告诉模型“对还是错”，还告诉模型“错得有多严重”。

---

## 三十一、Loss 为什么可以训练模型？

这是今天真正最核心的问题。

我们有：

`Loss = 4.8`

然后：

```python
loss.backward()
```

PyTorch 会计算：

`∂Loss / ∂Parameter`

也就是：

每个模型参数改变一点，会让 Loss 怎么变化？

例如：

- Token Embedding weight
- Position Embedding weight
- LM Head weight

都会得到：

Gradient

然后：

```python
optimizer.step()
```

根据梯度修改参数。

于是：

```text
第一次：正确Token概率 10% → Loss 2.30
训练以后：正确Token概率 30% → Loss 1.20
继续：正确Token概率 60% → Loss 0.51
继续：正确Token概率 90% → Loss 0.105
```

模型就是这样一点一点“学会”的。

---

## 三十二、把整个训练闭环画出来

现在我们第一次真正拥有完整闭环：

```text
             Training Data
                  │
                  ↓
               Inputs
                  │
                  ↓
                Model
                  │
                  ↓
               Logits
                  │
                  ↓
           Cross Entropy
            ↑           ↑
         Logits       Targets
                  │
                  ↓
                Loss
                  │
                  ↓
             backward()
                  │
                  ↓
              Gradient
                  │
                  ↓
          optimizer.step()
                  │
                  ↓
            更新模型参数
                  │
                  └──────────────┐
                                 ↓
                           下一轮 Forward
```

这就是：

**Training Loop**

Day11 我们会正式把这个循环完整写出来。

---

## 三十三、今日实践升级版：观察一次梯度

创建：`day10_gradient.py`

```python
# ============================================================
# Day10 实验6：观察 Loss → Backward → Gradient
# 今天只算梯度，不更新参数（没有 optimizer.step）
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


torch.manual_seed(42)


# 4 维输入 → 3 分类
model = nn.Linear(
    4,
    3
)


x = torch.tensor([
    [1.0, 2.0, 3.0, 4.0]
])


# 正确答案是类别 1
target = torch.tensor([
    1
])


# Forward
logits = model(x)


print("Logits:")
print(logits)


# Loss
loss = F.cross_entropy(
    logits,
    target
)


print("\nLoss:")
print(loss.item())


# Backward：计算梯度，写入 parameter.grad
loss.backward()


print("\nWeight Gradient:")
print(
    model.weight.grad
)


print("\nBias Gradient:")
print(
    model.bias.grad
)
```

这里暂时没有：

`optimizer.step()`

因为今天只观察：

Loss 是怎么产生 Gradient 的。

Day11 再正式更新参数。

---

## 三十四、建议你 Debug 观察

在 VSCode 里打断点：

```python
logits = model(x)
```

观察：

`logits`

然后：

```python
loss = F.cross_entropy(...)
```

观察：

`loss`

执行：

```python
loss.backward()
```

之前：

```text
model.weight.grad = None
```

执行以后：

```text
model.weight.grad = Tensor(...)
```

这个实验特别重要。

因为它让你第一次真正看到：

```text
Loss → Backward → Gradient
```

不是抽象理论，而是真实存在于 PyTorch Tensor 里的数值。

---

## 三十五、Cross Entropy 与量化模型

这和我们后面的量化阶段有什么关系？

假设以后预测：

未来20日：上涨 / 震荡 / 下跌

模型：

```text
PE
PB
ROE
Momentum
Volatility
    ↓
Neural Network
    ↓
3个Logits
```

例如：

| Token | Logit |
|-------|-------|
| 上涨 | 2.8 |
| 震荡 | 1.3 |
| 下跌 | -0.4 |

如果这是一个分类模型，同样可以：

```text
Logits
↓
Cross Entropy
↓
Loss
↓
Backward
```

所以今天学的东西不仅属于 GPT。

它属于：

分类神经网络的通用训练机制。

---

## 三十六、但我们后面的量化模型也可能不用 Cross Entropy

例如我们第二阶段的核心任务是预测：

未来20日收益率

假设：

真实收益率：+8.7%

模型预测：+6.2%

这不是分类，而是：

**Regression**

那么可能使用：

- MSE
- MAE
- Huber Loss

等等。

所以：

```text
任务类型
       │
       ├── Classification
       │       ↓
       │ Cross Entropy
       │
       └── Regression
               ↓
          MSE / MAE...
```

我们 Day2 的房价预测使用：

`nn.MSELoss()`

现在你应该能把 Day2 和 Day10 连起来了。

---

## 三十七、Loss 本质上是在定义“什么叫好模型”

这是一个非常重要的模型思维。

模型本身不知道：

什么是好 / 什么是坏

你通过：

**Loss Function**

告诉它。

比如语言模型：

正确预测下一个 Token = 好

所以用 Cross Entropy

量化回归：

预测收益接近真实收益 = 好

可以用 MSE

排序模型可能更关注：

股票排序是否正确

那就可能设计排序相关目标。

所以：

> Loss Function 实际上定义了模型努力的方向。

这个思想以后做量化 AI 会非常重要。

因为金融里：

预测收益率最准确

并不一定等于：

最终策略赚钱最多

这会涉及：

- IC
- RankIC
- 排序
- 换手率
- 交易成本
- 风险

所以量化模型的“训练目标”和“最终投资目标”之间必须仔细设计。

这是第二阶段我们会深入讨论的问题。

---

## 三十八、Day10 今日作业

### 理论题

1. Logits 是什么？是不是概率？
2. Softmax 做了什么？
3. 为什么 `[1,2,3]` 和 `[10,11,12]` 的 Softmax 结果相同？
4. Cross Entropy 在做什么？
5. 如果正确答案概率从 0.1 提高到 0.9，Loss 会怎么变化？
6. 为什么 PyTorch 的 CrossEntropyLoss 前面通常不要手动调用 Softmax？
7. GPT 的 Logits Shape 为什么是 `[B,T,V]`？
8. GPT 的 Target 为什么是 `[B,T]`？
9. 为什么计算语言模型 Loss 时经常把 `[B,T,V]` 变成 `[B*T,V]`？
10. Loss 和 Accuracy 最大的区别是什么？
11. `loss.backward()` 做了什么？
12. 为什么说“Loss Function 定义了模型学习的方向”？

---

## 三十九、作业参考答案

### 1. Logits是什么？

Logits 是模型输出的：

未经归一化的原始预测分数。

可以是正数、负数、任意实数。

所以：

```text
Logits ≠ Probability
```

### 2. Softmax 做什么？

把一组 Logits 转换成概率分布：

```text
任意实数
↓
Softmax
↓
0～1
↓
总和 = 1
```

### 3. 为什么结果相同？

因为：

```text
[10, 11, 12] = [1, 2, 3] + 9
```

Softmax 对所有 Logits 同时加同一个常数不改变最终概率分布。

它主要取决于各 Logit 之间的相对差异。

### 4. Cross Entropy 做什么？

衡量：

模型给正确答案分配的概率是否足够高。

- 正确答案概率越高 → Loss 越低
- 概率越低 → Loss 越高

### 5. 0.1 → 0.9

因为：

```text
Loss = -log(p_correct)
```

所以：

```text
p = 0.1 → Loss ≈ 2.303
p = 0.9 → Loss ≈ 0.105
```

Loss 大幅下降。

### 6. 为什么不要先 Softmax？

因为 PyTorch Cross Entropy 接收的是 Raw Logits，内部会使用数值更稳定的方式完成相应计算。

所以通常：

```python
F.cross_entropy(
    logits,
    targets
)
```

而不是：

```python
probs = F.softmax(logits)
F.cross_entropy(
    probs,
    targets
)
```

### 7. 为什么 `[B,T,V]`？

因为：

- B = 多少个训练样本
- T = 每个样本多少个 Token 位置
- V = 每个位置需要从整个 Vocabulary 中预测下一个 Token

所以：

`[B, T, V]`

### 8. Target为什么 `[B,T]`？

因为每个位置只需要一个正确 Token ID，不需要保存整个 Vocabulary 的预测。

所以每个 Batch × 每个 Token 位置，一个整数即可。

### 9. 为什么 Flatten？

因为 B × T 实际上代表 B*T 次 Token 分类任务，每一次都是 V 分类。

所以：

```text
[B, T, V] → [B*T, V]
[B, T]    → [B*T]
```

方便一次计算所有 Token 的 Cross Entropy。

### 10. Loss 和 Accuracy

Accuracy：只看预测对 / 错

Loss：还看模型到底有多确信

例如两个模型都预测错：

- 模型A：正确答案 49%
- 模型B：正确答案 1%

Accuracy 都是 0，但模型B 的 Loss 会明显更大。

### 11. `loss.backward()` 做什么？

根据计算图进行反向传播，计算 Loss 相对于所有需要训练参数的 Gradient。

结果通常存到：

`parameter.grad`

中。

注意：

```text
backward() = 计算梯度
optimizer.step() = 真正更新参数
```

这两个不能混淆。

这正是 Day11 的重点。

### 12. 为什么 Loss 定义学习方向？

因为优化器最终做的是：

修改参数 → 让 Loss 尽量下降

所以你定义什么产生低 Loss，实际上就是告诉模型什么结果是好的。

模型不会理解“赚钱”“语言正确”“股票上涨”这些人类概念本身。

它只是在寻找能够降低目标函数的参数。

---

## 四十、今天必须真正完成的 4 个实验

建议目录：

```text
day10/
├── day10_softmax.py
├── day10_cross_entropy_manual.py
├── day10_gpt_loss.py
└── day10_gradient.py
```

如果时间有限，最重要的是：

`day10_gpt_loss.py`

和：

`day10_gradient.py`

因为一个让你理解：

```text
[B, T, V] → Cross Entropy → Loss
```

另一个让你真正看到：

```text
Loss → Backward → Gradient
```

---

## 四十一、Day10 完整知识链

今天终于把 GPT 的“预测”和“学习”连接起来了：

```text
                  Token IDs
                     ↓
          Token + Position Embedding
                     ↓
              Transformer
                     ↓
                  LM Head
                     ↓
                   Logits
                 [B,T,V]
                     ↓
              Cross Entropy
                 ↑
                 │
               Target
                [B,T]
                     ↓
                   Loss
                     ↓
              loss.backward()
                     ↓
                 Gradient
                     ↓
             optimizer.step()
                     ↓
                参数更新
                     ↓
              下一次 Forward
                     ↓
               Loss继续下降
```

这张图非常重要。

因为到 Day9 为止，我们学的是：

数据怎么流过模型

而 Day10 第一次回答：

模型怎么从错误中学习

---

## 四十二、把 Day2 和 Day10 连起来

其实 Day2 我们已经写过：

```python
pred = model(X)

loss = criterion(
    pred,
    y
)

optimizer.zero_grad()

loss.backward()

optimizer.step()
```

当时你只是知道：

```text
Forward → Loss → Backward → Update
```

现在回头再看，理解应该完全不一样了。

对于 GPT：

```text
Forward
↓
[B,T,V] Logits
↓
和正确 Token 比较
↓
Cross Entropy
↓
Loss
↓
Backward
↓
每个参数获得 Gradient
↓
Optimizer
↓
更新参数
```

所以 Day2 学到的训练框架并没有改变。

只是模型从简单 MLP 变成了 Transformer Language Model。

---

## 四十三、你现在应该真正理解“训练 GPT”是什么意思

所谓训练 GPT，并不是把一堆文章“存进模型”。

而是不断重复：

```text
给模型一段 Token
        ↓
预测下一个 Token
        ↓
和真实下一个 Token 比较
        ↓
得到 Loss
        ↓
Backward
        ↓
修改几十万/几亿/几十亿个参数
        ↓
再预测
```

例如训练文本：

> 我喜欢学习人工智能

模型一开始可能：

我 → 预测：今天 × → Loss 很大

训练以后：

我 → 预测：喜欢 ✓

再训练大量数据以后，它逐渐学习语法、语义、上下文、语言规律、知识模式、推理模式、代码模式……

这些能力最终以复杂方式分布在模型参数中。

---

## 四十四、Day10 最重要的四个概念

今天如果只能记住四句话，就记这四句。

### ① Logits

模型对所有候选 Token 给出的原始分数。

```text
Logits ≠ Probability
```

### ② Softmax

把一组 Logits 转换成概率分布。

```text
Logits → Softmax → Probability
```

### ③ Cross Entropy

衡量模型给正确 Token 的概率是否足够高。

```text
正确Token概率 ↑ → Loss ↓
```

### ④ Backward

根据 Loss 计算每个可训练参数应该如何变化。

但一定注意：

```text
loss.backward() = 计算梯度
optimizer.step() = 真正更新参数
```

这两个不能混淆。

---

## 四十五、Day10 最重要的一句话

> 训练的本质，就是定义一个 Loss，然后不断调整模型参数，让 Loss 下降。

这句话不仅适用于 GPT。

以后第二阶段做量化模型：

```text
PE / PB / ROE / Momentum
↓
模型
↓
未来20日收益预测
↓
Loss
↓
优化参数
```

本质还是一样。

甚至以后你设计自己的 AI 模型，首先应该问的往往不是：

“我要用几层神经网络？”

而是：

“我的任务到底是什么？模型输出什么？什么结果算好？Loss 应该如何定义？”

这是从“会调用模型”走向“会开发模型”非常重要的一步。

---

## Day10 正式结束

目前我们的第一阶段进度：

| Day | 核心内容 | 状态 |
|-----|----------|------|
| 1 | AI / ML / DL / LLM | ✅ |
| 2 | MLP | ✅ |
| 3 | Embedding | ✅ |
| 4 | Tokenizer | ✅ |
| 5 | Attention | ✅ |
| 6 | Self-Attention / Causal Mask | ✅ |
| 7 | Transformer | ✅ |
| 8 | GPT 原理 | ✅ |
| 9 | Position Embedding | ✅ |
| 10 | Logits / Softmax / Cross Entropy / Loss | ✅ |
| 11 | 完整训练流程 | 下一课 |
| 12 | Dataset / DataLoader | |
| 13 | SGD / Adam / AdamW | |
| 14 | Overfitting / Dropout | |
| 15 | LR / Scheduler / Gradient Clipping | |
| 16 | MiniGPT 组装 | |
| 17 | Language Model Dataset | |
| 18 | MiniGPT 训练 | |
| 19 | 文本生成与评估 | |
| 20 | 第一阶段综合项目 | |

下一课 Day11 会把今天最后留下的那个缺口补上：

```text
Forward
↓
Loss
↓
zero_grad()
↓
backward()
↓
optimizer.step()
↓
重复1000次
```

也就是第一次系统地写一个完整 Training Loop。

而且按照我们的计划，Day11 不只讲理论：我们会亲手训练一个 NLP 情感分类小模型，观察 Loss 从高到低、模型参数真正发生变化，并把训练集和测试预测完整跑通。
