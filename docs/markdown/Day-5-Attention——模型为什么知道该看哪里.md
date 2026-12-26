# Day 5：Attention——模型为什么知道“该看哪里”

前四天我们已经走完了 LLM 输入链路的一大半：

```
原始文本
↓
Tokenizer          ← Day4
↓
Token IDs
↓
Embedding          ← Day3
↓
向量
↓
Attention          ← 今天
↓
Transformer
```

今天是一个真正的分水岭。

因为从今天开始，我们不只是“把文字变成向量”，而是要让模型学会：

**一句话里，哪些词和哪些词关系更重要。**

这就是 Attention。

---

## 一、先从一个问题开始

看这句话：

> 苹果公司发布了新产品，苹果上涨了3%。

这里有两个“苹果”。

第一个：

> 苹果公司

指 Apple 公司。

第二个：

> 苹果上涨了3%

显然也应该理解成股票/公司，而不是水果价格。

模型为什么知道？

因为模型不会只看：

“苹果”这个词本身

它会看上下文。

例如第二个“苹果”应该更关注：

- 公司
- 发布
- 新产品
- 上涨
- 3%

而不是平均对待所有词。

这就是 Attention 的核心：

**对不同位置分配不同权重。**

---

## 二、Attention 可以理解成“动态加权”

假设一句话：

> 贵州茅台今天发布业绩预告，净利润增长30%

如果模型现在想理解：

`增长`

它可能对不同词关注程度不同：


| Token | Weight |
| ----- | ------ |
| 贵州茅台  | 0.05   |
| 今天    | 0.02   |
| 发布    | 0.05   |
| 业绩    | 0.18   |
| 预告    | 0.10   |
| 净利润   | 0.35   |
| 增长    | 0.20   |
| 30%   | 0.05   |


这些数字就是一种：

**Attention Weight**

模型会更关注：

- 净利润
- 增长
- 业绩

而不是：

今天

---

## 三、传统神经网络的问题

如果我们只是：

```
Embedding
↓
MLP
```

那么模型不知道：

哪个词应该看哪个词

而语言最大的特点就是：

**词的意义取决于上下文。**

比如：

> 银行

放在：

> 我去银行取钱

是金融机构。

但：

> 河流的银行

如果是英文 bank，又可能表示河岸。

所以：

同一个 Token

在不同上下文里应该得到不同的信息。

Attention 就是解决这个问题的。

---

## 四、Attention 的三个核心：Q、K、V

今天必须记住：

- Query
- Key
- Value

简称：

- Q
- K
- V

这三个词第一次看很抽象。

我先用搜索来解释。

---

## 五、用“数据库搜索”理解 QKV

很多人第一次会搞混：

> 数据库里的索引是不是 Query？

**不是。索引是 Key。**

用一张表把三角色分开：


| 角色    | 是什么           | 例子                          |
| ----- | ------------- | --------------------------- |
| Query | 你现在想查什么       | 搜索框输入：贵州茅台                  |
| Key   | 每条记录拿来被匹配的标签  | 代码 600519 / 名称 贵州茅台 / 行业 白酒 |
| Value | 匹配成功后真正取出来的内容 | PE、ROE、股价、市值                |


### 关键澄清

#### 1. Query 只有一个来源：你的输入

你输入「贵州茅台」，这整个查询条件才是 Query。

#### 2. 600519 / 贵州茅台 / 白酒 不是 Query

它们是数据库里那条股票记录的 **Key（索引标签）**，用来回答：

> 这条记录能不能匹配上你的 Query？

#### 3. 为什么 Key 里也会出现「贵州茅台」？

因为名称本身就可以当索引。于是会出现：


| 文字           | 角色    | 含义        |
| ------------ | ----- | --------- |
| 你输入的「贵州茅台」   | Query | 我想找谁      |
| 记录名称里的「贵州茅台」 | Key   | 这条记录如何被找到 |


文字一样，**角色不一样**。

可以想象成：

```text
你（Query）：我要找「贵州茅台」

数据库第1条：
  Key   = [600519, 贵州茅台, 白酒]   ← 用来判断「像不像你要找的」
  Value = [PE, ROE, 股价, 市值]      ← 匹配上以后真正给你的数据

数据库第2条：
  Key   = [000001, 平安银行, 银行]
  Value = [PE, ROE, 股价, 市值]
```

流程：

```text
Query（你输入的贵州茅台）
        ↓
和每条记录的 Key 比较（像不像）
        ↓
第1条很像，第2条不像
        ↓
取出第1条的 Value（PE/ROE/股价/市值）
```

所以：

```text
Query  → 我想找什么
Key    → 每条信息如何被找到
Value  → 找到以后真正拿走什么
```

Attention 本质就是这个过程。

放回 Transformer 里会更清楚：

- 当前正在处理的词 → 生成 **Query**
- 句子里每个词 → 各自有一个 **Key**（用来被匹配）
- 句子里每个词 → 各自有一个 **Value**（匹配上以后贡献信息）

---

## 六、放回一句话里

比如：

> 我 喜欢 学习 人工智能

现在模型处理：

`学习`

这个 Token 会生成一个：

Query

然后拿这个 Query 去跟所有 Token 的：

Key

比较。

例如：

```
学习 Query
   ↓
比较
   ↓

我 Key
喜欢 Key
学习 Key
人工智能 Key
```

得到相似程度：


| Token | Score |
| ----- | ----- |
| 我     | 0.1   |
| 喜欢    | 0.2   |
| 学习    | 0.3   |
| 人工智能  | 0.9   |


于是模型就知道：

`学习`

和：

`人工智能`

关系很强。

---

## 七、为什么还需要 Value

Key 只是用于：

匹配

真正最终取出来的是：

Value

类似：

- Key = 索引
- Value = 内容

所以流程是：

```
Q 和 K 算相似度
↓
得到 Attention Weight
↓
加权 V
↓
得到新的表示
```

---

## 八、Attention 数学公式

这是 Transformer 最核心的公式之一：

```text
Attention(Q, K, V) = softmax( QKᵀ / √dₖ ) V
```

拆开看就是：

```text
1. Q 和 K 做点积：     QKᵀ
2. 除以缩放系数：       / √dₖ
3. Softmax 变成权重：  softmax(...)
4. 加权求和 Value：    × V
```

先不要被公式吓到。

它其实只有 4 步。

---

## 九、第一步：Q 和 K 做点积

假设：

```
Q = [1, 2]
```

两个 Key：

```
K1 = [1, 0]
K2 = [1, 2]
```

计算：

```
Q · K1
=
1×1 + 2×0
=
1

Q · K2
=
1×1 + 2×2
=
5
```

显然：

K2

和 Q 更匹配。

所以：

点积越大 → 相关程度通常越高

---

## 十、第二步：为什么除以 sqrt(dk)

公式里：

```
QKᵀ / sqrt(dk)
```

为什么要除？

因为维度越高，点积的绝对值容易越来越大。

比如：

- 64维
- 128维
- 512维

点积可能非常大。

然后 Softmax 会变得特别极端：

```
[0.999999, 0.000001]
```

所以除以：

`sqrt(dk)`

把数值缩回来。

这叫：

**Scaled Dot-Product Attention**

---

## 十一、第三步：Softmax

例如相似度：

```
[1, 5]
```

经过 Softmax：

```
[0.018, 0.982]
```

于是变成概率形式：

- K1 权重 = 1.8%
- K2 权重 = 98.2%

---

## 十二、第四步：加权 Value

假设：

```
V1 = [10, 20]
V2 = [30, 40]
```

权重：

```
0.018
0.982
```

最终：

```
Output
=
0.018×V1
+
0.982×V2
```

所以结果几乎主要来自：

V2

这就是 Attention。

---

## 十三、用一句话总结 Attention

整个过程：

```
Q
↓
和所有 K 比较
↓
得到分数
↓
Softmax
↓
得到权重
↓
对 V 加权求和
↓
新的 Token 表示
```

一句话：

> Attention 就是在所有信息中，动态决定“我现在应该重点看谁”。

---

## 十四、Q、K、V 从哪里来？

这点特别重要。

很多初学者会以为：

> Embedding 里前几维是 Q，中间是 K，后面是 V？

**不是。**

Q、K、V **不是** Embedding 切出来的三段。

它们是：同一个 Embedding，分别经过 **三次不同的线性变换**，得到的 **三个全新向量**。

---

### 1. 先回答：线性层的算法到底是什么？

Day2 你已经写过：

```python
nn.Linear(1, 1)
```

它做的就是：

```text
y = x * w + b
```

Attention 里的线性层完全一样，只是从「一个数」变成了「一组数」。

通用公式：

```text
输出 = 输入 × 权重矩阵 + 偏置
```

写成：

```text
Y = X @ W + b
```

所以：

```text
Q = X @ Wq + bq
K = X @ Wk + bk
V = X @ Wv + bv
```

（很多实现里 bias 可以关掉，核心仍是矩阵乘法。）

---

### 2. 用具体数字把乘法算一遍

假设某个 Token 的 Embedding 只有 2 维：

```text
X = [1.0, 2.0]
```

再假设 `Wq` 是一个 `2×2` 矩阵：

```text
Wq = [
  [0.5, 1.0],
  [0.2, 0.3]
]
```

那么 `Q = X @ Wq` 这样算：

```text
Q第1个数 = 1.0×0.5 + 2.0×0.2 = 0.5 + 0.4 = 0.9
Q第2个数 = 1.0×1.0 + 2.0×0.3 = 1.0 + 0.6 = 1.6

所以：
Q = [0.9, 1.6]
```

同理：

```text
K = X @ Wk
V = X @ Wv
```

只是换了另一套权重。

对应到代码：

```python
Q = self.q_proj(x)   # 内部就是 X @ Wq (+ bq)
K = self.k_proj(x)   # 内部就是 X @ Wk (+ bk)
V = self.v_proj(x)   # 内部就是 X @ Wv (+ bv)
```

所以线性层没有更神秘的算法：

> **就是加权求和。**

`Wq` 的每一列，都在问：

> 要用 X 的各维，按什么比例混出 Q 的某一维？

---

### 3. 再回答：根据是什么？谁规定 Q 该长什么样？

这里最关键：

**没有人手写「Q 应该等于什么」。**

流程是：

```text
1. 一开始 Wq / Wk / Wv 随机初始化
2. 模型用当前的 Q/K/V 去做 Attention
3. 算出 Loss（比如预测下一个词对不对）
4. loss.backward()
5. 优化器更新 Wq / Wk / Wv
```

也就是：

```text
如果当前这套 Q/K/V 让预测变差
→ Loss 变大
→ 反传告诉 Wq/Wk/Wv 该怎么改
→ 下次生成的 Q/K/V 更有用
```

所以「根据」不是人工公式，而是：

> **训练目标。**

和 Day2 房价模型一样：

- Day2：学 `面积 → 房价` 的 `w, b`
- Day5：学 `Embedding → Q/K/V` 的 `Wq, Wk, Wv`

都是数据驱动学出来的。

---

### 4. 那为什么要变三次，而不是直接用 X？

因为同一个词，在 Attention 里要干三种不同的活：

| 角色 | 问题 | 需要的表示 |
|------|------|------------|
| Query | 我现在想找什么？ | 适合「去匹配别人」的向量 |
| Key | 我怎么被别人找到？ | 适合「被拿来比较」的向量 |
| Value | 匹配上后我提供什么？ | 适合「贡献内容」的向量 |

如果 Q、K、V 都直接等于同一个 `X`：

- 匹配用的信息和内容用的信息绑死了
- 模型表达能力会变弱

分开投影后：

```text
同一个词「学习」
  ├─ Q：我在寻找和我相关的知识对象
  ├─ K：别人可以用什么方式找到我
  └─ V：别人关注我时，我真正给出的信息
```

这些含义不是我们写死的，而是训练后涌现出来的直观理解。

---

### 5. 一句话串起来

```text
Token Embedding X
        │
        ├─ X @ Wq  →  Q   （查询向量）
        ├─ X @ Wk  →  K   （匹配向量）
        └─ X @ Wv  →  V   （内容向量）
```

- **算法**：矩阵乘法（线性层）
- **根据**：Wq/Wk/Wv 由训练学出来，不是人工指定
- **目的**：让同一个词能同时承担「找人 / 被找 / 提供信息」三种角色

---

## 十五、为什么要三个不同矩阵？

因为模型希望从同一个 Token 中抽取不同的信息。

例如：

> 贵州茅台

作为 Query 时，可能强调：

我需要找什么

作为 Key：

我能被什么信息匹配

作为 Value：

我真正携带什么内容

虽然都来自同一个 Embedding，但经过不同矩阵后：

Q / K / V

会有不同表示。

---

## 十六、今天第一个实践：手算 Attention

创建：`day5_attention_manual.py`

代码：

```python
# ============================================================
# Day5 实验1：手算 Attention 四步
# 公式：Attention(Q,K,V) = softmax(QKᵀ / √dk) V
# 目标：把公式每一步用矩阵算出来，看懂 Shape
# ============================================================

import torch
import torch.nn.functional as F
import math


# ------------------------------------------------------------
# 准备一组假数据（假装已经从 Embedding 投影得到）
# ------------------------------------------------------------
# Q：1 个 Query，维度 = 2
# Shape = [1, 2]
Q = torch.tensor([
    [1.0, 2.0]
])

# K：3 个 Key，每个维度 = 2
# Shape = [3, 2]
# 可以理解成：句子里有 3 个 Token，各自有一个 Key
K = torch.tensor([
    [1.0, 0.0],   # Token1 的 Key
    [1.0, 2.0],   # Token2 的 Key（和 Q 最像）
    [0.0, 1.0],   # Token3 的 Key
])

# V：3 个 Value，每个维度 = 2
# Shape = [3, 2]
# 匹配上之后，真正拿出来加权的内容
V = torch.tensor([
    [10.0, 20.0],
    [30.0, 40.0],
    [50.0, 60.0],
])


# ------------------------------------------------------------
# 1. 计算相似度分数：Q @ K.T
# ------------------------------------------------------------
# K.T 把 [3, 2] 变成 [2, 3]
# Q @ K.T → [1, 2] @ [2, 3] = [1, 3]
# 含义：1 个 Query，分别和 3 个 Key 算点积
scores = Q @ K.T

print("原始Scores:")
print(scores)
# 预期类似：[[1, 5, 2]]
# 第二个分数最大 → Q 和第 2 个 Key 最匹配


# ------------------------------------------------------------
# 2. Scale：除以 √dk，防止点积过大
# ------------------------------------------------------------
# dk = Q 最后一维 = 2
dk = Q.shape[-1]

scaled_scores = scores / math.sqrt(dk)

print("\nScaled Scores:")
print(scaled_scores)


# ------------------------------------------------------------
# 3. Softmax：把分数变成概率权重
# ------------------------------------------------------------
# dim=-1：在最后一维（3 个 Key）上做 Softmax
# 结果每一行加起来 = 1
attention_weights = F.softmax(
    scaled_scores,
    dim=-1
)

print("\nAttention Weights:")
print(attention_weights)
# 预期：第 2 个权重最大，接近 1


# ------------------------------------------------------------
# 4. 用权重对 Value 加权求和
# ------------------------------------------------------------
# [1, 3] @ [3, 2] = [1, 2]
# 输出是：3 个 Value 按注意力权重混合后的结果
output = attention_weights @ V

print("\nAttention Output:")
print(output)
# 因为第 2 个权重大，输出会更接近 V2=[30, 40]
```

运行：

```bash
python day5_attention_manual.py
```

---

## 十七、重点看 Shape

这里：

```
Q shape = [1, 2]
K shape = [3, 2]
```

那么：

```
K.T = [2, 3]
```

所以：

```
Q @ K.T
```

结果：

```
[1, 3]
```

代表：

一个 Query

分别和三个 Key 的相似度

然后：

```
AttentionWeights [1,3]
```

乘：

```
V [3,2]
```

最后：

```
Output [1,2]
```

这一段 Shape 一定要自己推一遍。

---

## 十八、真正的 Self-Attention

前面的例子：

一个 Q

去找多个 K。

但 Transformer 不是只处理一个 Token。

假设一句话有：

4 个 Token

Embedding：

```
X shape = [4, 8]
```

每个 Token 都会产生：

Q / K / V

于是：

```
Q [4,8]
K [4,8]
V [4,8]
```

然后：

```
Q @ K.T
```

得到：

```
[4,4]
```

这个矩阵非常重要。

---

## 十九、[4,4] Attention Matrix 是什么？

假设：

> 我 喜欢 量化 投资

Attention Matrix：

```
          我    喜欢   量化   投资

我       .4    .2    .2    .2

喜欢     .1    .2    .4    .3

量化     .05   .1    .3    .55

投资     .05   .1    .55   .3
```

每一行代表：

当前 Token 看其他所有 Token 的权重。

例如：

`量化`

这一行：

投资 0.55

说明“量化”非常关注“投资”。

---

## 二十、为什么叫 Self-Attention

因为：

Q / K / V

全部来自：

同一个输入序列 X

所以叫：

**Self Attention**

自己和自己做 Attention。

---

## 二十一、今天最重要的实践：手写 Self-Attention

创建：`day5_self_attention.py`

完整代码：

```python
# ============================================================
# Day5 实验2：手写完整 Self-Attention
# 流程：X → Linear 得 Q/K/V → QKᵀ → Scale → Softmax → 加权 V
# 重点：看懂每一步 Shape
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# 固定随机种子，方便复现
torch.manual_seed(42)


# --------------------
# 1. 模拟 4 个 Token 的 Embedding
# --------------------
# seq_len=4  ：一句话有 4 个词
# embed_dim=8：每个词用 8 维向量表示
# X Shape = [4, 8]
seq_len = 4
embed_dim = 8


X = torch.randn(
    seq_len,
    embed_dim
)

print("Input X:")
print(X)

print("\nX shape:")
print(X.shape)   # [4, 8]


# --------------------
# 2. 三个线性层：把同一个 X 投影成 Q / K / V
# --------------------
# 回忆 Day5 第十四节：
#   Q = X @ Wq
#   K = X @ Wk
#   V = X @ Wv
#
# bias=False：先关掉偏置，更贴近「纯矩阵乘法」直觉
W_q = nn.Linear(
    embed_dim,
    embed_dim,
    bias=False
)

W_k = nn.Linear(
    embed_dim,
    embed_dim,
    bias=False
)

W_v = nn.Linear(
    embed_dim,
    embed_dim,
    bias=False
)


# 每个都是 [4, 8] → [4, 8]
# 4 个 Token，每个都有自己的 Q/K/V
Q = W_q(X)
K = W_k(X)
V = W_v(X)


print("\nQ shape:", Q.shape)   # [4, 8]
print("K shape:", K.shape)   # [4, 8]
print("V shape:", V.shape)   # [4, 8]


# --------------------
# 3. Attention Score：Q @ K.T
# --------------------
# K.T: [8, 4]
# Q @ K.T: [4, 8] @ [8, 4] = [4, 4]
#
# 这个 [4, 4] 就是 Attention Matrix：
#   第 i 行 = 第 i 个 Token 看其他所有 Token 的相似度
scores = Q @ K.T

# Scale：除以 √d，避免分数过大导致 Softmax 过尖
scores = scores / math.sqrt(embed_dim)


print("\nScores shape:")
print(scores.shape)   # [4, 4]


# --------------------
# 4. Softmax：每一行变成概率分布
# --------------------
# dim=-1：在「看哪些 Token」这一维上归一化
# 所以每一行加起来 = 1
attention_weights = F.softmax(
    scores,
    dim=-1
)


print("\nAttention Weights:")
print(attention_weights)


# --------------------
# 5. 加权 Value：得到上下文表示
# --------------------
# [4, 4] @ [4, 8] = [4, 8]
# 每个 Token 都变成「融合了上下文信息」的新向量
output = attention_weights @ V


print("\nOutput:")
print(output)

print("\nOutput shape:")
print(output.shape)   # [4, 8]
# 输入输出 Shape 相同：Self-Attention 不改变序列长度和维度
```

---

## 二十二、观察一个很重要的现象

执行：

```python
# 检查每一行权重之和是否为 1
# dim=-1：沿着「被关注的 Token」这一维求和
print(
    attention_weights.sum(dim=-1)
)
```

你应该得到：

```
tensor([
1.0000,
1.0000,
1.0000,
1.0000
])
```

为什么？

因为：

Softmax

让每一行变成概率分布。

所以每个 Token：

对其他所有 Token 的关注权重总和 = 1

---

## 二十三、把模型封装起来

我们开始有一点“真正模型”的感觉了。

创建：`day5_attention_model.py`

```python
# ============================================================
# Day5 实验3：把 Self-Attention 封装成 nn.Module
# 以后 TransformerBlock 会直接调用这个类
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SelfAttention(nn.Module):
    """
    最小版 Self-Attention：
    输入 X: [..., T, C]
    输出   : [..., T, C]
    同时返回 attention weights，方便观察
    """

    def __init__(
        self,
        embed_dim
    ):

        # 必须调用父类初始化，参数才能被正确注册
        super().__init__()

        self.embed_dim = embed_dim

        # 三套可训练线性层：同一份 X，投影出三种角色
        # Q：我想找什么
        self.q_proj = nn.Linear(
            embed_dim,
            embed_dim
        )

        # K：我如何被匹配
        self.k_proj = nn.Linear(
            embed_dim,
            embed_dim
        )

        # V：匹配后我提供什么信息
        self.v_proj = nn.Linear(
            embed_dim,
            embed_dim
        )


    def forward(self, x):
        # x Shape 常见两种：
        #   [T, C]       单句
        #   [B, T, C]    带 Batch
        # 下面用 transpose(-2, -1)，两种都能兼容

        # 1) Embedding → Q/K/V
        Q = self.q_proj(x)   # X @ Wq (+ bq)
        K = self.k_proj(x)   # X @ Wk (+ bk)
        V = self.v_proj(x)   # X @ Wv (+ bv)

        # 2) 相似度矩阵
        # transpose(-2, -1)：只转最后两维
        # 例如 [B, T, C] → [B, C, T]
        # 于是 Q @ Kᵀ → [B, T, T]
        scores = (
            Q @ K.transpose(-2, -1)
        )

        # 3) Scale
        scores = scores / math.sqrt(
            self.embed_dim
        )

        # 4) Softmax → Attention Weight
        # dim=-1：每个 Query 对自己看到的所有 Key 归一化
        weights = F.softmax(
            scores,
            dim=-1
        )

        # 5) 加权求和 Value
        output = weights @ V

        # 返回：
        # output  = 融合上下文后的新表示
        # weights = 注意力权重（调试用）
        return output, weights


# --------------------
# 测试：单句输入 [T=4, C=8]
# --------------------
model = SelfAttention(
    embed_dim=8
)

X = torch.randn(
    4,   # 4 个 Token
    8    # 每个 Token 8 维
)

output, weights = model(X)

print("Output:")
print(output)          # Shape: [4, 8]

print("\nAttention:")
print(weights)         # Shape: [4, 4]
```

到这里你已经：

**亲手写出了最小版 Self-Attention 层。**

这一步非常重要。

---

## 二十四、但是现在还缺 Batch

真实训练不可能一句一句来。

一般：

- Batch Size = 32
- Sequence Length = 128
- Embedding Dim = 768

所以输入：

```
X shape = [32, 128, 768]
```

即：

```
Batch × Sequence × Embedding
```

---

## 二十五、我们的代码支持 Batch 吗？

可以。

关键是这里：

```python
# 只交换最后两维，兼容 [T,C] 和 [B,T,C]
# [B, T, C] → [B, C, T]
K.transpose(-2, -1)
```

假设：

```
Q = [32,128,768]
K = [32,128,768]
```

transpose 后：

```
[32,768,128]
```

于是：

```
Q @ Kᵀ
```

得到：

```
[32,128,128]
```

解释：

32 个样本

每个样本：

128个Token × 128个Token

这就是 Attention Matrix。

---

## 二十六、今天实践升级版：Batch Self-Attention

```python
# ------------------------------------------------------------
# 升级：一次喂 2 句话（Batch）
# 输入 Shape: [B, T, C] = [2, 4, 8]
# ------------------------------------------------------------
batch_size = 2   # 2 个样本（两句话）
seq_len = 4      # 每句话 4 个 Token
embed_dim = 8    # 每个 Token 8 维

X = torch.randn(
    batch_size,
    seq_len,
    embed_dim
)

# 复用上面封装好的 SelfAttention
# 因为用了 transpose(-2, -1)，自动支持 Batch
model = SelfAttention(
    embed_dim
)

output, weights = model(X)

print(
    "Input:",
    X.shape
)          # [2, 4, 8]

print(
    "Output:",
    output.shape
)          # [2, 4, 8]  输入输出维度一致

print(
    "Attention:",
    weights.shape
)          # [2, 4, 4]
# 含义：2 句话，每句话都有一个 4×4 的 Attention Matrix
```

应该：

```
Input: [2,4,8]
Output: [2,4,8]
Attention: [2,4,4]
```

一定要理解：

`[2,4,4]`

不是 Embedding。

而是：

2句话，每句话中4个 Token 两两之间的 Attention 权重。

---

## 二十七、Attention 和 Embedding 有什么不同？

Day3：

**Embedding**

告诉模型：

“股票”这个 Token 本身大概是什么

**Attention：**

> 股票今天大幅上涨

会根据：

- 今天
- 大幅
- 上涨

重新形成：

股票的上下文表示

所以可以粗略理解：

- Embedding = 静态基础表示
- Attention = 根据上下文重新组合信息

---

## 二十八、Attention 为什么对量化特别重要

我们未来可能给模型输入：

> 公司发布公告，预计全年营业收入增长10%，但净利润下降35%，主要原因是原材料成本大幅增长。

如果只是简单关键词：

收入增长

可能判断：

利好

但 Attention 可以关注：

- 净利润 → 下降35%
- 成本 → 大幅增长

于是理解：

整体未必是利好

这也是为什么 Transformer 很适合：

- 新闻分析
- 公告分析
- 研报分析
- 情绪因子
- 事件因子

---

## 二十九、Quant Agent 未来会怎么用

以后系统可能：

```
上市公司公告
↓
Tokenizer
↓
Embedding
↓
Transformer
↓
公告语义分析
↓
事件标签

净利润预增
重大合同
股东减持
监管处罚
资产重组

↓
事件因子
↓
量化模型
```

所以我们现在学 Attention，并不是和量化无关。

恰恰是在给以后：

**文本因子 + Quant Agent**

打基础。

---

## 三十、今天暂时不讲 Multi-Head Attention

你可能已经知道 Transformer 里面实际上是：

**Multi-Head Attention**

不是一个 Head。

今天先把：

**Single Head Self-Attention**

真正理解。

下一阶段我们才会把：

Embedding 768维

拆成：

- Head1
- Head2
- Head3
- ...

因为如果今天一下塞：

- MultiHead
- Mask
- Residual
- LayerNorm

很容易变成记代码，而没有真正理解 Attention。

---

## 三十一、今日作业

1. 为什么 Attention 需要 Q、K、V？
2. Q 和 K 点积的作用是什么？
3. 为什么需要 Softmax？
4. 为什么除以 sqrt(dk)？
5. Self-Attention 中为什么叫“Self”？
6. 输入：

```
[Batch=32, Seq=128, Embedding=768]
```

QKᵀ 的 Shape 是多少？

---

## 三十二、作业参考答案

### 第一题

可以理解：

- Query = 我想找什么
- Key = 我有什么特征可以被匹配
- Value = 我真正提供什么信息

利用：

Q 和 K

确定相关程度。

再使用相关程度对：

V

加权。

---

### 第二题

用于：

计算 Query 和 Key 的匹配程度

点积越大，通常意味着两者方向越一致、相关性越强。

---

### 第三题

Softmax 把原始 Score：

```
2.1
5.3
-1.2
```

变成：

```
0.039
0.959
0.002
```

形成：

Attention Weight

并且：

所有权重之和 = 1

这样可以对 Value 做加权组合。

---

### 第四题

高维向量点积容易变大。

如果直接进入 Softmax，会让概率过于极端，造成训练不稳定。

所以：

除以 `sqrt(dk)`

控制数值范围。

---

### 第五题

因为：

Q / K / V

都来自：

同一个输入 X

也就是一个序列“自己关注自己”。

所以：

Self-Attention

### 第六题

输入：

```
Q = [32,128,768]
K = [32,128,768]
```

转置：

```
Kᵀ = [32,768,128]
```

因此：

```
QKᵀ = [32,128,128]
```

也就是：

32个样本，每个样本都有一个 128×128 的 Token 关系矩阵。

---

## 三十三、今天的编程任务

建议你的目录继续保持：

```
AIQuantCourse/

day5/
├── day5_attention_manual.py
├── day5_self_attention.py
└── day5_attention_model.py
```

今天三个实验的关系：

1. **实验1**：手算 Attention → 搞懂公式
2. **实验2**：矩阵实现 Self-Attention → 搞懂 Shape
3. **实验3**：nn.Module 封装 → 开始真正搭模型

第三个实验最重要。

因为从这里开始，我们以后写：

```python
class TransformerBlock(nn.Module):
```

里面就会直接放今天这个：

`SelfAttention`

---

## Day 5 最重要的一句话

> Attention 的本质，是让每个 Token 根据当前上下文，动态决定应该从其他 Token 获取多少信息。

把五天连起来：

```
文字
↓
Tokenizer             Day4
↓
Token IDs
↓
Embedding             Day3
↓
X
├→ Q
├→ K
└→ V
   ↓
QKᵀ
↓
Softmax
↓
Attention Weight      Day5
↓
加权 V
↓
上下文表示
↓
Transformer
```

现在我们其实已经非常接近 Transformer 的核心了。

---

## 预告：Day 6

Day 6：Self-Attention 深入 + Mask + 为什么 GPT 不能偷看未来 Token。

这一天会非常关键，因为普通 Self-Attention 和 GPT 使用的 Causal Self-Attention，差的就是这一层 Mask。