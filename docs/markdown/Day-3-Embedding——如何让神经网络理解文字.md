# Day 3 Embedding——如何让神经网络“理解”文字

Day 1 我们建立了 AI 全局地图。

Day 2 第一次真正训练了模型：

```
输入 X
   ↓
神经网络
   ↓
预测 y
   ↓
Loss
   ↓
Backward
   ↓
更新参数
```

从 Day 3 开始，我们正式从普通神经网络走向 Transformer / LLM。

今天非常关键，因为要解决一个根本问题：

**神经网络只能处理数字，那么 GPT 是怎么处理“我爱人工智能”这种文字的？**

答案就是今天的主角：

**Embedding**

今天我们继续坚持：理论 + 手写实验 + PyTorch 实践 + 小模型训练 + 量化联系。

---

## 一、先提出一个问题：神经网络不认识汉字

Day 2 我们可以这样输入：

```python
X = torch.tensor([
    [10.0, 20.0],
    [20.0, 10.0]
])
```

因为：

- PE = 10
- ROE = 20

本来就是数字。

但是如果输入：

> 我喜欢人工智能

怎么办？你不能写：

```python
torch.tensor([
    ["我", "喜欢", "人工智能"]
])
```

神经网络没办法直接计算：

```
"人工智能" × weight
```

所以必须完成：

```
文字
 ↓
数字
 ↓
神经网络
```

---

## 二、最简单的办法：给每个词编号

假设词表只有：

- 我
- 喜欢
- 讨厌
- 人工智能
- 股票
- 量化

我们给它编号：

| Token | ID |
|------|----|
| 我 | 0 |
| 喜欢 | 1 |
| 讨厌 | 2 |
| 人工智能 | 3 |
| 股票 | 4 |
| 量化 | 5 |

于是：

> 我 喜欢 人工智能

变成：

```
0 1 3
```

另一句话：

> 我 喜欢 量化

变成：

```
0 1 5
```

这一步叫：

**Tokenization**

也就是：

```
文本
↓
Token
↓
Token ID
```

---

## 三、GPT 真正处理的其实不是文字

这是今天第一个重要认知。

你给 GPT：

> 我喜欢学习人工智能

模型内部大致经历：

```
"我喜欢学习人工智能"

        ↓ Tokenizer

[Token1, Token2, Token3...]

        ↓

[1543, 2871, 638...]

        ↓ Embedding

[[0.21, -0.38, ...],
 [0.71,  0.12, ...],
 [-0.42, 0.56, ...]]

        ↓

Transformer

        ↓

下一个 Token 的概率
```

所以 GPT 真正计算的是：

**大量向量。**

---

## 四、为什么不能直接拿 ID 训练？

这是一个非常重要的问题。

假设：

- 猫 = 1
- 狗 = 2
- 汽车 = 3

神经网络看到的是：

```
1
2
3
```

很容易产生一种完全错误的数学关系：

```
汽车 > 狗 > 猫
```

甚至：

```
汽车 = 猫 × 3
```

但 Token ID 只是身份证号码。

就像：

- 徐亚飞身份证尾号 = 1234
- 张三身份证尾号 = 5678

并不意味着：

```
张三 = 徐亚飞 × 4.6
```

**ID 本身没有语义。**

所以：

Token ID 不能直接作为真正的语义表示。

我们需要：

**Embedding Vector**

---

## 五、Embedding 到底是什么？

假设我们不用一个数字表示“猫”。

而用：

```
猫 =
[
 0.91,
 0.82,
 0.12,
 0.03
]
```

狗：

```
狗 =
[
 0.88,
 0.79,
 0.15,
 0.05
]
```

汽车：

```
汽车 =
[
 0.05,
 0.02,
 0.81,
 0.92
]
```

你会发现：

- 猫 和 狗：向量很接近
- 猫 和 汽车：差别很大

这就是 Embedding 最核心的思想：

**把离散的符号映射到连续的向量空间。**

---

## 六、从几何空间理解 Embedding

假设只有两个维度：

- 维度1：是不是动物
- 维度2：是不是交通工具

那么：

| 词 | 向量 |
|----|------|
| 猫 | (0.9, 0.1) |
| 狗 | (0.85, 0.1) |
| 汽车 | (0.1, 0.9) |
| 飞机 | (0.1, 0.95) |

空间大概变成：

```
动物 ↑

1.0 | 猫   狗
    |
0.5 |
    |
0.0 |             汽车 飞机
    +----------------------→ 交通工具
```

于是：

- 猫 ↔ 狗：距离比较近
- 汽车 ↔ 飞机：距离也比较近

这就是：

**语义空间**

当然，真实 LLM 的 Embedding 不是二维。

可能是：

- 768
- 1024
- 4096
- 甚至更多维度

而且每一维通常不能简单解释成“动物维度”“情绪维度”。

这是一个重要纠正：

> Embedding 向量有整体语义结构，但单独某一个维度通常没有清晰的人类可解释含义。

这和我们之前学习 PCA 时讨论的“单个主成分/载荷能不能过度解释”，其实有一点相似。

---

## 七、Embedding 在数学上是什么？

假设词表：

- Vocabulary Size = 6
- Embedding Dimension = 3

那么实际上就是一个：

**6 × 3** 的矩阵：

```
            d1      d2      d3

我          0.1     0.3    -0.2
喜欢        0.8     0.2     0.4
讨厌       -0.7     0.1    -0.5
人工智能    0.6     0.9     0.3
股票        0.4     0.7     0.8
量化        0.5     0.8     0.9
```

如果：

```
量化 ID = 5
```

那么：

```
Embedding(5)
```

其实就是：

从 Embedding Matrix 里把第 5 行拿出来。

所以从工程角度：

```
Embedding ≈ 查表
```

但是这个“表”里的数字是可以训练的。

这才是关键。

---

## 八、PyTorch 里的 nn.Embedding

例如：

```python
import torch
import torch.nn as nn

# nn.Embedding = 可学习的“查表”
# num_embeddings：词表大小（有多少个 Token）
# embedding_dim：每个 Token 用几维向量表示
embedding = nn.Embedding(
    num_embeddings=6,   # 6 个词 → 矩阵有 6 行
    embedding_dim=3     # 每个词 3 维 → 矩阵有 3 列
)
# 内部参数 embedding.weight 的 Shape = [6, 3]
```

意思是：

- 词表大小 = 6
- 每个词 = 3维向量

看看内部参数：

```python
print(embedding.weight)
```

一开始你会看到类似：

```python
tensor([
 [ 0.31, -0.71,  0.23],
 [-0.42,  0.18,  0.91],
 ...
])
```

注意：

一开始这些数字是随机的。

模型刚出生的时候：

猫、狗、汽车、股票

它什么都不知道。

---

## 九、Embedding 是训练出来的

这一点非常重要。

假设模型反复看到：

- 猫喜欢吃鱼
- 狗喜欢吃肉
- 猫是动物
- 狗是动物

经过大量训练：

```
Loss
↓
Backward
↓
更新参数
```

Embedding 也会被更新。

慢慢形成：

```
猫 ≈ 狗
```

而：

汽车

会处于不同区域。

所以：

**Embedding 不是我们手工规定的，而是模型通过训练学出来的。**

这和 Day2 完全连接起来了。

Day2：

- Linear.weight
- Linear.bias

Day3：

- Embedding.weight

同样被训练。

---

## 十、今天第一个实践：自己观察 Embedding

创建：`day3_embedding_basic.py`

```python
# ============================================================
# Day3 实验1：观察 Embedding 查表过程
# 目标：Token ID → Embedding Vector，看清楚 Shape 变化
# ============================================================

import torch
import torch.nn as nn


# 固定随机种子，保证每次运行 Embedding 初始值一样，方便对比
torch.manual_seed(42)

# ------------------------------------------------------------
# 1. 手工建立词表：文字 → Token ID
# ------------------------------------------------------------
# 真实大模型里这一步由 Tokenizer 完成
# 这里先用字典模拟，帮助理解「编号」这件事
vocab = {
    "我": 0,
    "喜欢": 1,
    "讨厌": 2,
    "人工智能": 3,
    "股票": 4,
    "量化": 5,
}

# ------------------------------------------------------------
# 2. 创建 Embedding 层
# ------------------------------------------------------------
# num_embeddings = 词表大小 = 6
# embedding_dim  = 每个词的向量维度 = 4
#
# 本质上就是一个可训练矩阵：
#   Shape = [6, 4]
#   第 i 行 = Token ID = i 的向量
embedding = nn.Embedding(
    num_embeddings=len(vocab),
    embedding_dim=4
)

# embedding.weight 就是那张「表」
# 刚创建时，里面的数字是随机的，还没有语义
print("Embedding矩阵：")
print(embedding.weight)
# 预期 Shape: [6, 4]

# ------------------------------------------------------------
# 3. 把一句话转成 Token ID 序列
# ------------------------------------------------------------
# 原句：我 喜欢 量化
# 查词表后变成：[0, 1, 5]
sentence = [
    vocab["我"],      # 0
    vocab["喜欢"],    # 1
    vocab["量化"],    # 5
]

# 神经网络吃的是 Tensor，不是 Python list
x = torch.tensor(sentence)   # Shape: [3]

print("\nToken IDs:")
print(x)

# ------------------------------------------------------------
# 4. Embedding 查表：把每个 ID 换成对应向量
# ------------------------------------------------------------
# embedding(x) 做的事情：
#   拿 ID=0 的行 → 「我」的 4 维向量
#   拿 ID=1 的行 → 「喜欢」的 4 维向量
#   拿 ID=5 的行 → 「量化」的 4 维向量
#
# 输入 Shape: [3]
# 输出 Shape: [3, 4]
# 含义：3 个 Token，每个 Token 是 4 维向量
vectors = embedding(x)

print("\nEmbedding结果：")
print(vectors)

print("\nShape:")
print(vectors.shape)   # torch.Size([3, 4])
```

运行：

```bash
python day3_embedding_basic.py
```

---

## 十一、重点观察 Shape

这里最容易混淆，拆开看：

### 1. 输入 `[0, 1, 5]` 为什么是 3 个 Token？

因为这句话是：

> 我 喜欢 量化

查词表后变成 3 个编号：

| 文字 | Token ID |
|------|----------|
| 我 | 0 |
| 喜欢 | 1 |
| 量化 | 5 |

所以：

```text
[0, 1, 5]
```

里面有 **3 个数字**，就是 **3 个 Token**。

注意：这里的 `0 / 1 / 5` 只是身份证号，本身不是 4 维向量。

### 2. 那「4 维 Embedding」从哪里来？

来自创建 Embedding 时你自己定的参数：

```python
embedding = nn.Embedding(
    num_embeddings=6,   # 词表有 6 个词
    embedding_dim=4     # ← 每个词用 4 个数表示
)
```

也就是说：

- 词表里每个 ID，都对应矩阵里的 **一行**
- 每一行有 **4 个数字**

可以想象成这张表：

```text
ID   向量(4维)
0    [a0, a1, a2, a3]   ← 「我」
1    [b0, b1, b2, b3]   ← 「喜欢」
2    [...]
3    [...]
4    [...]
5    [e0, e1, e2, e3]   ← 「量化」
```

### 3. Embedding 做了什么？

输入：

```text
[0, 1, 5]          Shape = [3]
```

查表后变成：

```text
[
  [a0, a1, a2, a3],   ← ID=0
  [b0, b1, b2, b3],   ← ID=1
  [e0, e1, e2, e3],   ← ID=5
]                  Shape = [3, 4]
```

所以：

```text
输入 [3]     →  3 个 Token ID
输出 [3, 4]  →  3 个 Token，每个变成 4 维向量
```

一句话记住：

> **3** 来自这句话有几个 Token；**4** 来自你设置的 `embedding_dim`。

如果改成：

```python
embedding_dim=8
```

那输出就会变成：

```text
[3, 8]
```

这个 Shape 概念从今天开始一定要特别敏感。

以后 Transformer 里你会经常看到：

```
Batch Size × Sequence Length × Embedding Dimension
```

比如：

```
32 × 128 × 768
```

意思是：

- 32 句话
- 每句话 128 个 Token
- 每个 Token 用 768 维向量表示

---

## 十二、今天第二个实践：计算词之间的相似度

我们先人为构造几个向量：

```python
# ============================================================
# Day3 实验2：用 Cosine Similarity 比较向量相似程度
# 目标：理解「方向越接近，余弦相似度越接近 1」
# ============================================================

import torch
import torch.nn.functional as F

# ------------------------------------------------------------
# 1. 手工构造三个向量（假装它们是 Embedding）
# ------------------------------------------------------------
# 猫、狗：前两维大，第三维小 → 彼此接近
# 汽车：前两维小，第三维大 → 和猫、狗差别大
cat = torch.tensor([0.9, 0.8, 0.1])
dog = torch.tensor([0.85, 0.75, 0.15])
car = torch.tensor([0.1, 0.1, 0.9])

# ------------------------------------------------------------
# 2. 计算余弦相似度
# ------------------------------------------------------------
# F.cosine_similarity 要求输入至少是 2 维：
#   常见写法是 [batch, dim]
# 所以用 unsqueeze(0) 把 [3] 变成 [1, 3]
#
# 返回值范围大约在 [-1, 1]：
#   接近  1 → 方向很像（相似）
#   接近  0 → 几乎无关
#   接近 -1 → 方向相反
cat_dog = F.cosine_similarity(
    cat.unsqueeze(0),
    dog.unsqueeze(0)
)

cat_car = F.cosine_similarity(
    cat.unsqueeze(0),
    car.unsqueeze(0)
)

# .item()：把单元素 Tensor 转成 Python float，方便打印
print("猫 vs 狗:", cat_dog.item())      # 应该接近 1
print("猫 vs 汽车:", cat_car.item())    # 应该明显更低
```

你应该发现：

- 猫 vs 狗 → 接近 1
- 猫 vs 汽车 → 明显更低

这里第一次遇到：

**Cosine Similarity**

公式：

```text
cos(θ) = (A · B) / (||A|| × ||B||)
```

其中：

- `A · B`：向量点积
- `||A||`、`||B||`：向量的长度（模长）

今天不用死磕公式。

你先记住：

- 越接近 1 → 方向越相似 → 通常意味着向量越相似

这东西以后 RAG 会再次出现。

例如用户问：

> 什么是最大回撤？

知识库里有：

> 最大回撤用于衡量净值从历史高点到随后低点的最大跌幅。

Embedding：

```
用户问题
↓
Vector A

文档
↓
Vector B
```

然后计算：

Cosine Similarity

找到最相关文档。

所以今天的 Embedding 会一直贯穿到我们后面的：

```
Transformer
↓
LLM
↓
RAG
↓
Quant Agent
```

---

## 十三、今日实践升级版：训练自己的 Embedding

这才是今天真正值得动手的部分。

我们不只是：

```python
nn.Embedding()
```

然后看看随机数字。

我们训练它。

目标：

让模型学习：

- 股票 ↔ 量化
- 猫 ↔ 狗

关系比较接近。

创建文件：`day3_train_embedding.py`

```python
# ============================================================
# Day3 实验3：训练自己的 Embedding（最重要）
# 目标：让相似词的向量靠近，不相似词的向量远离
# 方法：预测两个词的余弦相似度，用 MSELoss 训练 Embedding.weight
# ============================================================

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


# 固定随机种子，方便复现
torch.manual_seed(42)


# ------------------------
# 1. 词表
# ------------------------
# 先列出所有会出现的词，再做成 word → id 映射
words = [
    "猫",
    "狗",
    "股票",
    "量化",
    "苹果",
    "香蕉"
]

# enumerate(words) → (0,"猫"), (1,"狗"), ...
# 最终：{"猫":0, "狗":1, "股票":2, ...}
word_to_id = {
    word: i
    for i, word in enumerate(words)
}


# ------------------------
# 2. 构造训练数据
# ------------------------
# 每一项：(词1, 词2, 目标相似度)
# 1.0 = 希望它们相似
# 0.0 = 希望它们不相似
#
# 注意：这是人为给的监督信号
# 真实 LLM 不会这样两两标注，但思想类似：
#   通过 Loss 推动 Embedding 形成有意义的空间
pairs = [
    ("猫", "狗", 1.0),
    ("股票", "量化", 1.0),
    ("苹果", "香蕉", 1.0),

    ("猫", "股票", 0.0),
    ("狗", "量化", 0.0),
    ("苹果", "股票", 0.0),
    ("香蕉", "狗", 0.0),
]


# ------------------------
# 3. 模型
# ------------------------
class EmbeddingModel(nn.Module):
    """
    输入：两个词的 Token ID
    输出：这两个词 Embedding 的余弦相似度
    """

    def __init__(self, vocab_size, embedding_dim):

        # 必须调用父类初始化，PyTorch 才能正确注册参数
        super().__init__()

        # 可训练查表：Shape = [vocab_size, embedding_dim]
        # 训练过程中真正被更新的，就是这里的 weight
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

    def forward(self, word1, word2):
        # word1 / word2：Token ID，例如 tensor([0])、tensor([1])

        # 查表得到向量
        # 若输入 Shape=[1]，输出 Shape=[1, embedding_dim]
        v1 = self.embedding(word1)
        v2 = self.embedding(word2)

        # 计算两个向量的余弦相似度
        # 返回值 Shape 通常是 [1]
        similarity = F.cosine_similarity(
            v1,
            v2
        )

        return similarity


# 6 个词，每个词用 4 维向量表示
model = EmbeddingModel(
    vocab_size=len(words),
    embedding_dim=4
)


# ------------------------
# 4. Loss
# ------------------------
# 用 MSE 比较：
#   模型预测的相似度 pred
#   和我们给的目标 target（0 或 1）
# Loss = (pred - target)^2
criterion = nn.MSELoss()


# ------------------------
# 5. Optimizer
# ------------------------
# Adam：自适应学习率，比 SGD 更容易训这类小实验
# model.parameters() 里主要就是 Embedding.weight
optimizer = optim.Adam(
    model.parameters(),
    lr=0.01
)


# ------------------------
# 6. Training
# ------------------------
# 训练 2000 个 epoch：
# 每个 epoch 把所有词对都看一遍
for epoch in range(2000):

    total_loss = 0

    for w1, w2, target in pairs:

        # 文字 → ID → Tensor
        # 写成 [id] 是为了保持 batch 维，Shape=[1]
        id1 = torch.tensor(
            [word_to_id[w1]]
        )

        id2 = torch.tensor(
            [word_to_id[w2]]
        )

        # 目标相似度也要变成 Tensor，才能和 pred 算 Loss
        target_tensor = torch.tensor(
            [target]
        )

        # 前向：得到当前两个词的相似度预测
        pred = model(id1, id2)

        # 计算误差：预测相似度和目标相似度差多少
        loss = criterion(
            pred,
            target_tensor
        )

        # 标准三步：清梯度 → 反向传播 → 更新参数
        optimizer.zero_grad()   # 清空上一步梯度
        loss.backward()         # 算出 Embedding 该怎么改
        optimizer.step()        # 真正更新 Embedding.weight

        total_loss += loss.item()

    # 每 200 轮看一次总损失，正常应逐渐下降
    if epoch % 200 == 0:

        print(
            f"epoch={epoch}, "
            f"loss={total_loss:.6f}"
        )


# ------------------------
# 7. 测试
# ------------------------
def similarity(word1, word2):
    """训练结束后，查看任意两个词的相似度"""

    id1 = torch.tensor(
        [word_to_id[word1]]
    )

    id2 = torch.tensor(
        [word_to_id[word2]]
    )

    # torch.no_grad()：测试时不需要算梯度，更省内存也更快
    with torch.no_grad():

        score = model(
            id1,
            id2
        )

    return score.item()


print("\n训练结果：")

# 相似词：期望接近 1
print(
    "猫 vs 狗:",
    similarity("猫", "狗")
)

print(
    "股票 vs 量化:",
    similarity("股票", "量化")
)

print(
    "苹果 vs 香蕉:",
    similarity("苹果", "香蕉")
)

# 不相似词：期望接近 0（或明显更低）
print(
    "猫 vs 股票:",
    similarity("猫", "股票")
)
```

---

## 十四、这个模型到底训练了什么？

这是今天最重要的一段。

我们的模型：

```
猫
↓
ID = 0
↓
Embedding
↓
Vector A
```

另外：

```
狗
↓
ID = 1
↓
Embedding
↓
Vector B
```

计算：

```
Cosine(A, B)
```

我们告诉模型：

猫和狗应该接近 1

于是：

```
target = 1
```

如果当前模型：

```
pred = 0.2
```

那么：

```
Loss = (1 - 0.2)²
```

然后：

```
loss.backward()
```

计算 Embedding 参数应该如何变化。

再：

```
optimizer.step()
```

更新：

- 猫的 Embedding
- 狗的 Embedding

最后它们逐渐靠近。

所以你今天实际上已经：

**训练了一个最简单的“表示学习模型”。**

---

## 十五、把 Day2 和 Day3 连起来

Day2：

```
房屋面积
↓
Linear
↓
房价
```

训练的是：

- Linear.weight
- Linear.bias

Day3：

```
Token ID
↓
Embedding
↓
Vector
```

训练的是：

- Embedding.weight

以后 Transformer：

```
Token ID
↓
Embedding
↓
Attention
↓
FFN
↓
预测下一个Token
```

训练的则是：

- Embedding 参数
- Attention 参数
- FFN 参数
- 输出层参数

所以不要把：

MLP / Embedding / Attention / Transformer / GPT

看成五个毫无关系的东西。

它其实是在不断搭积木。

---

## 十六、Embedding 和量化有什么关系？

这里非常有意思。

传统量化数据：

- PE = 10
- ROE = 20%
- Momentum = 15%

天然就是数值。

通常不需要 NLP Embedding。

但是如果我们加入：

- 公司公告
- 新闻
- 研报
- 财报文本
- 管理层讲话

问题就出现了。

例如：

> 公司预计2026年度净利润同比增长80%-120%

怎么交给量化模型？

可以：

```
公告文本
    ↓
Embedding Model
    ↓
768维向量
    ↓
文本因子/分类模型
    ↓
利好程度
```

最后形成：

```
PE
PB
ROE
Momentum
公告Embedding
新闻Embedding
        ↓
      模型
        ↓
未来20日收益
```

这就是我们以后做：

**AI + 量化**

非常重要的一条路线。

---

## 十七、一个容易混淆的概念

以后你会同时遇到两种 Embedding。

### 第一种：LLM 内部 Token Embedding

例如：

```
Token ID
↓
Embedding
↓
Transformer
```

这是 GPT 内部的一部分。

### 第二种：文本 Embedding 模型

例如：

```
"什么是RankIC？"
↓
Embedding Model
↓
[0.21, -0.18, 0.37, ...]
```

用于：

- 语义搜索
- RAG
- 聚类
- 推荐
- 相似度计算

两者思想相关，但用途不能简单混为一谈。

后面 RAG 阶段我们会专门研究第二种。

---

## 十八、今日作业

今天不只是看答案，建议你先自己回答，再对照下面。

**题1**

为什么：

- 猫 = 1
- 狗 = 2
- 汽车 = 3

不能直接作为神经网络的语义输入？

**题2**

Embedding 本质上是什么？

**题3**

`nn.Embedding(10000, 768)` 是什么意思？

**题4**

Embedding 是人工设计好的，还是训练出来的？

**题5**

为什么 Cosine Similarity 可以用来比较两个 Embedding？

---

## 十九、作业参考答案

### 1

因为：

1、2、3 只是 Token ID。

数字之间的大小关系没有语义意义。

### 2

Embedding 本质上是：

**将离散符号映射到连续向量空间的可学习参数矩阵。**

工程上可以理解成：

```
Token ID
↓
查 Embedding Matrix
↓
Vector
```

### 3

`nn.Embedding(10000, 768)`

表示：

- Vocabulary Size = 10000
- Embedding Dimension = 768

因此参数矩阵 Shape：

```
[10000, 768]
```

参数数量：

```
10000 × 768 = 7,680,000
```

光这一层就有：

**768 万个可训练参数。**

### 4

通常是训练出来的。

初始化：随机向量

然后：

```
Forward
↓
Loss
↓
Backward
↓
Optimizer
↓
更新Embedding
```

逐渐形成有用的表示。

### 5

因为 Embedding 是高维向量。

Cosine Similarity 衡量两个向量方向的相似程度。

通常：

- 接近 1 → 高度相似
- 接近 0 → 方向近似无关
- 接近 -1 → 方向相反

但要注意：“余弦值高 = 语义相似”成立的前提，是这个 Embedding 模型确实被训练出了有意义的语义空间。

---

## 二十、今天建议你真正完成的三个程序

不要只读代码。

实际建立：

```
AIQuantCourse/

├── day1/
│
├── day2/
│   ├── day2_house_price.py
│   └── day2_quant_mlp.py
│
└── day3/
    ├── day3_embedding_basic.py
    ├── day3_cosine_similarity.py
    └── day3_train_embedding.py
```

今天三个实验：

1. **实验1**：Token ID → Embedding
2. **实验2**：Embedding → Cosine Similarity
3. **实验3**：自己训练 Embedding

其中实验3最重要。

你第一次会真正看到：

```
随机Embedding
       ↓ 训练
具有关系的Embedding
```

这比单纯调用现成 Embedding API 更有学习价值。

---

## Day 3 最重要的一句话

> 神经网络不理解“文字”，它处理的是向量；Embedding 是把离散的 Token 变成可学习的连续向量表示。

把今天和 Day2 串起来：

```
Day2
数字
↓
MLP
↓
预测


Day3
文字
↓
Token
↓
ID
↓
Embedding
↓
向量


Day4+
向量
↓
Attention
↓
Transformer
↓
LLM
```

---

## 预告：Day 4

Day 4 我们会继续往 Transformer 迈一步：

**Tokenizer——一句中文究竟是怎么被 GPT 切成 Token 的。**

那一天我们不仅讲原理，还会实际使用 Hugging Face Tokenizer，观察中文、英文、数字、股票代码是怎么被真正的大模型 Tokenizer 拆开的。
