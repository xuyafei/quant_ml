# AI Quant Engineer · Day42

# Embedding：让计算机理解金融文本的语义

## 第三阶段：LLM 应用开发与金融研究助手（Day36–Day50）

**42 / 80 天 · 第三阶段：Day 36–50 · LLM 应用开发**

今天是整个第三阶段非常重要的一节课。从今天开始，我们将逐步进入 RAG 技术体系。

之前我们的量化系统处理的主要是结构化数据，例如 PE、PB、ROE、成交量、动量、波动率。这些数据天然就是数字，可以直接进行数学运算、机器学习和统计分析。

但是，金融市场中还有大量非结构化数据：

* 上市公司公告；
* 上市公司财报；
* 金融新闻；
* 券商研究报告；
* 行业政策；
* 投资者关系活动记录。

如何将这些文字转换成计算机可以计算、比较、检索和学习的数据？

这就是今天要学习的 Embedding（嵌入向量）。

---

## 一、今日课程概览

| 项目 | 内容 |
|------|------|
| 课程名称 | Embedding 文本向量化 |
| 核心理论 | 文本向量、语义空间、余弦相似度 |
| 数学知识 | 向量、内积、L2 范数、距离度量 |
| 模型原理 | Transformer Encoder、Pooling、对比学习 |
| 工程实践 | 金融新闻与公告向量化 |
| 开发环境 | macOS + Python |
| Embedding 模型 | BAAI/bge-small-zh-v1.5 |
| 预计学习时间 | 60～80 分钟 |
| 最终产物 | 可复用的金融文本 Embedding 模块 |

### 1.1 今日学习目标

完成今天的课程后，你应该能够：

1. 理解 Embedding 为什么能够表达文本语义。
2. 理解 Token Embedding 与 Sentence Embedding 的区别。
3. 掌握余弦相似度、欧氏距离和向量归一化的数学原理。
4. 理解 Embedding 模型的基本训练机制。
5. 在本地运行中文 Embedding 模型。
6. 将金融新闻和上市公司公告转换为向量。
7. 保存向量及其对应的金融元数据。
8. 实现基础的金融文本语义匹配。
9. 为 Day43 的 FAISS 向量数据库做好准备。

### 1.2 与前面课程的关系

昨天 Day41 的核心是 Tool Calling，让 LLM 能够调用外部 Python 函数，获取股票行情等结构化数据。

今天则解决另一个问题：如何让系统理解和检索大量非结构化文本。

```text
Day41  Tool Calling   → 获取结构化行情 / 计算结果
Day42  Embedding      → 将非结构化文本变为可计算向量
Day43  Vector DB      → 高效语义检索
Day44+ RAG            → 检索增强生成
```

这两个能力最终都会在 Day50 的金融研究助手中发挥作用。

今天不需要修改 Day41 的工具调用代码，也不依赖昨天的 API 实验是否已经成功运行。

### 1.3 在 RAG 技术体系中的位置

```text
金融文本
   ↓
Embedding（今天）
   ↓
向量矩阵 + 元数据
   ↓
Vector Database / FAISS（Day43）
   ↓
RAG 检索增强（Day44+）
   ↓
金融研究助手（Day50）
```

Embedding 是整个语义检索体系的数学基础。如果向量不能准确表达文本语义，那么后面的向量数据库即使检索速度再快，也无法保证检索质量。

---

## 二、核心理论知识

### 2.1 什么是 Embedding？

Embedding 是一种将离散对象映射到连续向量空间的技术。

数学上可以表示为：

$$
f_\theta(x)=\mathbf{v}\in\mathbb{R}^{d}
$$

其中：

* $x$：输入对象，例如一段文本。
* $f_\theta$：由模型参数 $\theta$ 决定的映射函数。
* $\mathbf{v}$：输出向量。
* $d$：向量维度。
* $\mathbb{R}^{d}$：由实数组成的 $d$ 维向量空间。

例如，我们有一条金融新闻：

> 某上市公司发布年度业绩预告，预计净利润同比增长30%。

Embedding 模型可能将它转换为：

```text
[
    0.0231,
    -0.1823,
    0.3612,
    0.0921,
    -0.4512,
    ...
]
```

假设模型的输出维度是 512，那么整段文字就会被表示为一个包含 512 个浮点数的向量。

这些数字并不是人工定义的，而是模型通过训练学习出来的。

需要特别注意：通常不能简单地认为第一个维度代表利润、第二个维度代表营收、第三个维度代表情绪。语义往往分布在多个维度及其相互关系中。

### 2.2 为什么不直接使用关键词匹配？

假设我们有三条新闻：

| 编号 | 新闻内容 |
|------|----------|
| A | 公司预计年度净利润同比增长30% |
| B | 企业全年盈利水平有望大幅提升 |
| C | 公司董事长因个人原因辞职 |

如果用户搜索：

> 哪些公司盈利能力有所改善？

传统关键词搜索可能无法准确找到 A，因为 A 中没有出现“盈利能力”这个词。

但是从语义上看，A 和 B 都与盈利改善有关，而 C 与之关系较弱。

Embedding 的目标就是让语义相近的文本，在向量空间中的位置也相对接近。

```text
语义空间示意：

  [盈利改善类]  A ●····● B
                    ·
                    ·
  [人事变动类]      C ●
```

### 2.3 文本向量化技术的发展

Embedding 并不是随着 ChatGPT 才出现的技术。

| 技术 | 核心机制 | 语义理解能力 |
|------|----------|--------------|
| One-Hot | 离散编号 | 无 |
| Bag of Words | 词频统计 | 较弱 |
| TF-IDF | 词频与逆文档频率 | 较弱 |
| Word2Vec | 根据上下文学习词向量 | 词级语义 |
| GloVe | 全局词共现统计 | 词级语义 |
| BERT | Transformer 上下文编码 | 上下文语义 |
| Sentence-BERT | 句子级向量训练 | 句子语义 |
| BGE / E5 | 面向检索的向量训练 | 文本语义检索 |

#### One-Hot 的问题

假设词汇表只有五个词：股票、基金、利润、债券、营收。

那么：

$$
股票=[1,0,0,0,0]
$$

$$
基金=[0,1,0,0,0]
$$

$$
利润=[0,0,1,0,0]
$$

任意两个不同词的内积都是 0。

计算机无法通过这种表示理解“股票”和“基金”可能比“股票”和“营收”具有更强的类别相关性。

#### Dense Embedding 的改进

Embedding 使用稠密向量：

$$
股票=[0.8,0.6,0.1]
$$

$$
基金=[0.7,0.5,0.2]
$$

$$
利润=[0.1,0.2,0.9]
$$

这样就可以通过向量的方向和距离表达相似性。

这里的数值仅用于教学，并非真实模型输出。

### 2.4 Token Embedding 与 Sentence Embedding

这是非常容易混淆的两个概念。

我们之前学习 Transformer 时，已经接触过 Token Embedding。

#### Token Embedding

假设输入文本被 Tokenizer 分成 $n$ 个 Token：

$$
x=(t_1,t_2,\ldots,t_n)
$$

模型维护一个 Embedding 矩阵：

$$
E\in\mathbb{R}^{V\times d}
$$

其中：

* $V$：词汇表大小。
* $d$：隐藏层维度。
* $E$：可训练的词嵌入矩阵。

每个 Token 根据自己的 ID，从矩阵中取出对应的向量：

$$
\mathbf{e}_i=E[t_i]
$$

如果有 10 个 Token，每个 Token 的向量维度为 512，那么输入矩阵的形状为：

$$
X\in\mathbb{R}^{10\times 512}
$$

经过 Transformer Encoder 后，模型会得到包含上下文信息的隐藏状态：

$$
H=\operatorname{Encoder}_{\theta}(X)
$$

$$
H\in\mathbb{R}^{n\times d}
$$

#### Sentence Embedding

Sentence Embedding 的目标不是为每个 Token 保留一个独立向量，而是将整个句子转换成一个固定长度的向量。

$$
\mathbf{s}=\operatorname{Pooling}(H)
$$

$$
\mathbf{s}\in\mathbb{R}^{d}
$$

```text
Token 序列 → Transformer Encoder → H (n×d)
                                      ↓
                                  Pooling
                                      ↓
                               Sentence Vector s (d,)
```

### 2.5 Pooling 的数学原理

Transformer 输出的是多个 Token 的隐藏状态。

那么如何将这些 Token 的向量合成为一个文本向量？

常见方法有三种。

#### 方法一：Mean Pooling

平均池化。

$$
\mathbf{s}=\frac{1}{n}\sum_{i=1}^{n}\mathbf{h}_i
$$

其中：

* $n$：Token 数量。
* $\mathbf{h}_i$：第 $i$ 个 Token 的隐藏状态。
* $\mathbf{s}$：最终文本向量。

例如：

$$
h_1=[1,2,3]
$$

$$
h_2=[2,3,4]
$$

$$
h_3=[3,4,5]
$$

则：

$$
s=[2,3,4]
$$

实际批量推理时，需要通过 Attention Mask 排除 Padding Token：

$$
\mathbf{s}=\frac{\sum_{i=1}^{n}m_i\mathbf{h}_i}{\sum_{i=1}^{n}m_i}
$$

其中 $m_i$ 为 0 或 1，表示对应位置是否为有效 Token。

#### 方法二：CLS Pooling

部分 BERT 类模型会在文本开头加入特殊 Token：

```text
[CLS] 公司 净利润 同比 增长 [SEP]
```

直接使用 CLS 对应的最终隐藏状态：

$$
\mathbf{s}=\mathbf{h}_{CLS}
$$

通过专门训练，CLS 向量可以学习整段文本的语义表示。

#### 方法三：Max Pooling

对每个向量维度取最大值：

$$
s_j=\max_i h_{ij}
$$

这种方法保留每个维度中最强的激活值，但可能丢失部分整体语义信息。

| Pooling 方法 | 优点 | 局限 |
|--------------|------|------|
| Mean Pooling | 综合多个 Token 信息 | 可能弱化关键局部信息 |
| CLS Pooling | 计算简单，适合专门训练的模型 | 依赖模型训练方式 |
| Max Pooling | 保留强特征 | 可能对异常激活敏感 |

今天使用的 BGE 中文模型采用 CLS 表示方式。工程中通过 Sentence Transformers 加载模型自带的 Pooling 配置，不需要我们手动实现。

### 2.6 Embedding 模型是如何训练的？

仅仅使用 Transformer 并不能保证输出向量适合语义检索。

关键在于训练目标。

现代文本 Embedding 模型经常使用 Contrastive Learning（对比学习）。

假设我们构造以下训练样本：

| 类型 | 文本 |
|------|------|
| Query | 哪些公司出现盈利改善？ |
| Positive | 公司预计年度净利润增长30% |
| Negative 1 | 公司董事长辞职 |
| Negative 2 | 公司债务出现违约 |

训练目标是：

* 拉近 Query 与 Positive 的向量距离。
* 拉远 Query 与 Negative 的向量距离。

```text
Query ●──── 接近 ────● Positive
  │
  │  拉远
  ├──────────────● Negative 1
  └──────────────● Negative 2
```

一种典型的对比学习损失函数是 InfoNCE：

$$
\mathcal{L}=
-\log
\frac{
\exp(\operatorname{sim}(q,p)/\tau)
}{
\exp(\operatorname{sim}(q,p)/\tau)
+\sum_{j=1}^{K}
\exp(\operatorname{sim}(q,n_j)/\tau)
}
$$

其中：

* $q$：查询文本向量。
* $p$：正样本文本向量。
* $n_j$：第 $j$ 个负样本文本向量。
* $K$：负样本数量。
* $\operatorname{sim}$：相似度函数。
* $\tau$：训练温度参数。
* $\mathcal{L}$：需要最小化的损失。

假设模型当前输出：

| 样本 | 相似度 |
|------|--------|
| Positive | 0.8 |
| Negative 1 | 0.3 |
| Negative 2 | 0.1 |

设温度参数：

$$
\tau=0.1
$$

则：

$$
\mathcal{L}=
-\log
\frac{e^{8}}{e^{8}+e^{3}+e^{1}}
$$

计算结果约为：

$$
\mathcal{L}\approx 0.0076
$$

损失已经比较小，说明模型能够较好地区分正负样本。

#### Hard Negative（困难负样本）

金融领域尤其需要关注困难负样本。

例如：

```text
Query:
净利润大幅增长的公司

Positive:
公司预计净利润同比增长50%

Hard Negative:
公司预计净利润同比下降50%
```

正样本和困难负样本使用了大量相同词汇，但表达的财务方向完全相反。

高质量的训练数据必须让模型学习这种区别。

不过，即使经过训练，通用 Embedding 模型仍可能把增长与下降的新闻映射到相近区域，因为它们讨论的是相同主题。

> 语义相似不代表事实一致，更不代表投资方向一致。

---

## 三、Embedding 的核心数学知识

### 3.1 向量内积（Dot Product）

假设有两个向量：

$$
\mathbf{a}=[a_1,a_2,\ldots,a_d]
$$

$$
\mathbf{b}=[b_1,b_2,\ldots,b_d]
$$

它们的内积为：

$$
\mathbf{a}\cdot\mathbf{b}=\sum_{i=1}^{d}a_ib_i
$$

例如：

$$
a=[1,2,3],\quad b=[2,3,4]
$$

则：

$$
a\cdot b=1\times 2+2\times 3+3\times 4=20
$$

内积同时受到向量方向和向量长度的影响。

因此，如果直接使用未归一化向量的内积作为文本相似度，可能受到向量模长的干扰。

### 3.2 L2 范数

向量的 L2 范数就是向量长度。

$$
\|\mathbf{a}\|_2=\sqrt{\sum_{i=1}^{d}a_i^{2}}
$$

例如：

$$
a=[3,4]
$$

$$
\|a\|_2=\sqrt{3^{2}+4^{2}}=5
$$

### 3.3 Cosine Similarity（余弦相似度）

这是今天最重要的公式。

$$
\cos(\theta)=\frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|_2\|\mathbf{b}\|_2}
$$

其中：

* $\mathbf{a},\mathbf{b}$：两个非零向量。
* $\theta$：两个向量之间的夹角。
* 分子：向量内积。
* 分母：两个向量长度的乘积。

余弦相似度关注向量方向，而不是绝对长度。

余弦相似度的数学取值范围是：

$$
-1\leq\cos(\theta)\leq 1
$$

| 夹角 | 余弦相似度 | 数学含义 |
|------|------------|----------|
| 0° | 1.0 | 方向完全一致 |
| 30° | 0.866 | 方向比较接近 |
| 60° | 0.5 | 正向相似 |
| 90° | 0.0 | 正交 |
| 120° | -0.5 | 负向相似 |
| 180° | -1.0 | 方向完全相反 |

注意：向量正交不代表两个文本一定毫无语义关联，负相似度也不等于负面新闻。这些只是向量空间中的数学关系。

不同 Embedding 模型的相似度分布也不一样，不能统一规定 0.8 就是相关、0.5 就是不相关。

### 3.4 Cosine Distance（余弦距离）

余弦距离通常定义为：

$$
D_{\cos}(a,b)=1-\cos(a,b)
$$

取值范围为：

$$
0\leq D_{\cos}\leq 2
$$

相似度越大，余弦距离越小。

需要注意，这种定义下的余弦距离并不总是满足严格数学度量所要求的三角不等式。

### 3.5 Euclidean Distance（欧氏距离）

欧氏距离就是两个向量之间的直线距离。

$$
D(a,b)=\sqrt{\sum_{i=1}^{d}(a_i-b_i)^{2}}
$$

例如：

$$
a=[1,2],\quad b=[4,6]
$$

$$
D(a,b)=\sqrt{9+16}=5
$$

余弦相似度比较方向，欧氏距离比较空间位置。

```text
余弦相似度：关注方向是否一致
欧氏距离：关注空间位置是否接近
```

例如：

$$
a=[1,2],\quad b=[10,20]
$$

虽然：

$$
\cos(a,b)=1
$$

但它们的欧氏距离为：

$$
D(a,b)=\sqrt{405}\approx 20.1246
$$

这就是为什么文本检索经常使用余弦相似度。

### 3.6 L2 Normalization（向量归一化）

将一个非零向量转换为单位向量：

$$
\hat{\mathbf{a}}=\frac{\mathbf{a}}{\|\mathbf{a}\|_2}
$$

归一化之后：

$$
\|\hat{\mathbf{a}}\|_2=1
$$

例如：

$$
a=[3,4]
$$

$$
\hat{a}=[0.6,0.8]
$$

验证：

$$
\sqrt{0.6^{2}+0.8^{2}}=1
$$

归一化最大的工程价值是：

$$
\cos(a,b)=\hat{a}\cdot\hat{b}
$$

也就是说，两个单位向量的内积就等于余弦相似度。

不需要每次检索时重新计算向量长度。

#### 进一步推导

对于两个单位向量：

$$
\|\hat{a}-\hat{b}\|^{2}
$$

展开：

$$
=\|\hat{a}\|^{2}+\|\hat{b}\|^{2}-2\hat{a}\cdot\hat{b}
$$

因为两个向量的长度都是 1：

$$
\|\hat{a}-\hat{b}\|^{2}=2-2\cos(a,b)
$$

因此，对于归一化向量：

* 最大化内积；
* 最大化余弦相似度；
* 最小化欧氏距离；

三者得到的排序是等价的（忽略浮点误差及并列情况）。

这个结论在明天学习 FAISS 时非常重要。

### 3.7 批量相似度计算

假设我们有 $N$ 条金融新闻，每条新闻的向量维度为 $d$。

将所有向量组成矩阵：

$$
M\in\mathbb{R}^{N\times d}
$$

查询文本向量：

$$
q\in\mathbb{R}^{d}
$$

如果所有向量都已归一化，则：

$$
S=Mq
$$

其中：

$$
S\in\mathbb{R}^{N}
$$

$S$ 中的每个元素就是一条新闻与查询文本的余弦相似度。

对应 NumPy 代码：

```python
scores = document_embeddings @ query_embedding
```

例如：

```text
document_embeddings.shape = (10000, 512)
query_embedding.shape     = (512,)
scores.shape              = (10000,)
```

这一步不需要 LLM 参与。

它本质上就是一次矩阵与向量的乘法。

---

## 四、Embedding 模型的选择

### 4.1 常见模型

| 模型 | 向量维度 | 特点 |
|------|----------|------|
| all-MiniLM-L6-v2 | 384 | 轻量，偏英文 |
| BGE-small-zh-v1.5 | 512 | 轻量中文检索 |
| BGE-base-zh-v1.5 | 768 | 中文检索 |
| BGE-large-zh-v1.5 | 1024 | 更大中文模型 |
| BGE-M3 | 1024 | 多语言、多种检索表示 |
| text-embedding-3-small | 默认 1536 | 云端 Embedding API |
| text-embedding-3-large | 默认 3072 | 云端 Embedding API |

向量维度更大不代表模型在所有任务上的表现一定更好。

模型选择需要考虑语言、领域、推理速度、内存占用和实际检索评估结果。

### 4.2 我们今天为什么选择 BGE-small-zh-v1.5？

结合 macOS Apple Silicon 开发环境，以及我们后续需要处理大量中文上市公司公告、财报和新闻的需求，今天选择：

```text
BAAI/bge-small-zh-v1.5
```

主要原因：

* 支持本地运行。
* 面向中文文本检索。
* 输出 512 维向量。
* 最大序列长度通常为 512 Token。
* 不需要付费 Embedding API。
* 可以批量处理金融文本。
* 方便后续接入 FAISS。
* 对本地开发机器的资源要求相对较低。

之前我们的 LLM 调用已经统一采用 DeepSeek 服务。

但 Embedding 模型和生成式 LLM 是两种不同的组件，不应该因为 DeepSeek 使用 OpenAI 兼容接口，就假定它也提供兼容的 Embedding 服务。

今天我们将两者独立设计。

```text
DeepSeek Chat / Tool Calling   ← 云端生成与工具决策
BGE Embedding（本地）          ← 文本向量化与语义检索
```

这样做可以减少云端调用成本，也有利于后续模块化开发。

---

## 五、今日工程实践

### 5.1 工程目标

今天我们为 `quant_ml` 新增一个独立的金融文本向量化模块。

它需要支持：

1. 加载本地 Embedding 模型。
2. 单条文本向量化。
3. 批量文本向量化。
4. 查询文本与文档文本的区别处理。
5. 向量归一化。
6. 余弦相似度计算。
7. 相似金融文本匹配。
8. 保存向量与文档元数据。
9. 记录模型名称、维度和生成时间。
10. 根据历史信息可得时间过滤文档。

今天只使用 NumPy 进行基础相似度计算，不引入 FAISS，不提前进入 Day43 的向量数据库课程。

### 5.2 新增文件结构

以下均为计划新增的文件，不假定它们已经存在。

```text
quant_ml/
├── src/
│   └── llm/
│       └── embedding/
│           ├── __init__.py
│           ├── encoder.py
│           ├── similarity.py
│           └── financial_corpus.py
│
├── scripts/
│   └── run_embedding_demo.py
│
├── tests/
│   └── test_embedding.py
│
└── data/
    └── embeddings/
        └── day42/
            ├── embeddings.npy
            ├── documents.jsonl
            └── manifest.json
```

最后三个数据文件由程序自动生成，不需要手动创建。

今天不修改已有的行情、因子、机器学习、回测、DeepSeek Client 和 Tool Calling 模块。

如果上述新增路径与你当前工程中的文件发生重名，先不要覆盖。

### 5.3 开发环境与依赖安装

你之前的 `quant_ml` 工程使用的是 Python 3.14.0。由于 PyTorch、Sentence Transformers 等机器学习依赖涉及原生二进制包，需要特别关注 Python 版本兼容性。

为了避免破坏已经正常工作的量化环境，今天可以先使用独立的 Python 3.12 虚拟环境。

进入工程：

```bash
cd /Users/dev/Work/AI/projects/quant_ml
```

检查当前环境：

```bash
python --version
python -m pip --version
```

如果当前环境能够正常安装下面的依赖，可以继续使用现有环境。

```bash
python -m pip install numpy sentence-transformers pytest
```

如果出现 Python 版本不兼容问题，使用你之前已经使用过的 `uv` 创建独立环境：

```bash
uv venv --python 3.12 .venv-embedding
source .venv-embedding/bin/activate
uv pip install numpy sentence-transformers pytest
```

验证依赖：

```bash
python -c "import torch; print(torch.__version__)"
python -c "import sentence_transformers; print(sentence_transformers.__version__)"
python -c "import torch; print(torch.backends.mps.is_available())"
```

今天默认使用 CPU，保证代码简单、便于排查问题。后面可以通过环境变量切换到 Apple Silicon 的 MPS 后端。

创建目录：

```bash
mkdir -p src/llm/embedding
mkdir -p scripts
mkdir -p tests
```

---

## 六、完整工程代码

今天共新增六个 Python 文件，下面分别给出完整内容。

### 文件一：`src/llm/embedding/__init__.py`

这是整个 Embedding 模块对外暴露的公共接口。

```python
"""Financial text embedding package."""

from .encoder import EmbeddingConfig, TextEmbedder
from .similarity import (
    l2_normalize,
    cosine_similarity,
    cosine_similarity_matrix,
    rank_by_similarity,
)
from .financial_corpus import (
    FinancialDocument,
    build_demo_documents,
    filter_available_documents,
    save_embedding_corpus,
)

__all__ = [
    "EmbeddingConfig",
    "TextEmbedder",
    "l2_normalize",
    "cosine_similarity",
    "cosine_similarity_matrix",
    "rank_by_similarity",
    "FinancialDocument",
    "build_demo_documents",
    "filter_available_documents",
    "save_embedding_corpus",
]
```

### 文件二：`src/llm/embedding/encoder.py`

负责模型加载、文本编码、批量向量化以及查询指令处理。

```python
"""Local text embedding encoder."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


DEFAULT_MODEL_NAME = "BAAI/bge-small-zh-v1.5"

DEFAULT_QUERY_PREFIX = (
    "为这个句子生成表示以用于检索相关文章："
)


@dataclass(frozen=True)
class EmbeddingConfig:
    """Configuration for the local embedding model."""

    model_name: str = DEFAULT_MODEL_NAME
    device: str = "cpu"
    batch_size: int = 16
    normalize: bool = True
    max_seq_length: int = 512
    query_prefix: str = DEFAULT_QUERY_PREFIX

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("model_name cannot be empty")

        if not self.device.strip():
            raise ValueError("device cannot be empty")

        if self.batch_size <= 0:
            raise ValueError(
                "batch_size must be greater than zero"
            )

        if self.max_seq_length <= 0:
            raise ValueError(
                "max_seq_length must be greater than zero"
            )

    @classmethod
    def from_env(cls) -> EmbeddingConfig:
        """Create configuration from environment variables."""

        model_name = os.getenv(
            "EMBEDDING_MODEL",
            DEFAULT_MODEL_NAME,
        )

        # The default prefix is specific to our BGE model.
        # Other models may require a different instruction.
        default_prefix = (
            DEFAULT_QUERY_PREFIX
            if model_name == DEFAULT_MODEL_NAME
            else ""
        )

        return cls(
            model_name=model_name,
            device=os.getenv(
                "EMBEDDING_DEVICE",
                "cpu",
            ),
            batch_size=int(
                os.getenv(
                    "EMBEDDING_BATCH_SIZE",
                    "16",
                )
            ),
            max_seq_length=int(
                os.getenv(
                    "EMBEDDING_MAX_LENGTH",
                    "512",
                )
            ),
            query_prefix=os.getenv(
                "EMBEDDING_QUERY_PREFIX",
                default_prefix,
            ),
        )


class TextEmbedder:
    """Encode documents and queries into dense vectors."""

    def __init__(
        self,
        config: EmbeddingConfig | None = None,
        *,
        model: Any | None = None,
    ) -> None:

        self.config = (
            config or EmbeddingConfig.from_env()
        )

        # Dependency injection allows offline unit testing.
        self._model = (
            model
            if model is not None
            else self._load_model()
        )

        dimension = (
            self._model
            .get_sentence_embedding_dimension()
        )

        if dimension is None or int(dimension) <= 0:
            raise RuntimeError(
                "Invalid embedding dimension"
            )

        self._dimension = int(dimension)

        model_limit = getattr(
            self._model,
            "max_seq_length",
            None,
        )

        if model_limit is not None:
            self._model.max_seq_length = min(
                int(model_limit),
                self.config.max_seq_length,
            )
        else:
            self._model.max_seq_length = (
                self.config.max_seq_length
            )

    def _load_model(self) -> Any:
        """Load the SentenceTransformer model."""

        try:
            from sentence_transformers import (
                SentenceTransformer,
            )
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. "
                "Install it with: "
                "pip install sentence-transformers"
            ) from exc

        try:
            return SentenceTransformer(
                self.config.model_name,
                device=self.config.device,
                trust_remote_code=False,
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to load embedding model: "
                f"{self.config.model_name}, "
                f"device={self.config.device}"
            ) from exc

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def max_seq_length(self) -> int:
        return int(self._model.max_seq_length)

    @staticmethod
    def _validate_texts(
        texts: Sequence[str],
    ) -> list[str]:
        """Validate and clean input texts."""

        if isinstance(texts, str):
            raise TypeError(
                "Expected a sequence of strings, "
                "not a single string"
            )

        cleaned: list[str] = []

        for index, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError(
                    f"Text at index {index} "
                    "must be a string"
                )

            value = text.strip()

            if not value:
                raise ValueError(
                    f"Text at index {index} is empty"
                )

            cleaned.append(value)

        return cleaned

    def _encode(
        self,
        texts: Sequence[str],
        *,
        is_query: bool,
    ) -> np.ndarray:
        """Internal batch encoding implementation."""

        cleaned = self._validate_texts(texts)

        if not cleaned:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32,
            )

        if is_query and self.config.query_prefix:
            cleaned = [
                self.config.query_prefix + text
                for text in cleaned
            ]

        try:
            embeddings = self._model.encode(
                cleaned,
                batch_size=self.config.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=(
                    self.config.normalize
                ),
                show_progress_bar=False,
            )
        except Exception as exc:
            raise RuntimeError(
                "Embedding inference failed"
            ) from exc

        vectors = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        expected_shape = (
            len(cleaned),
            self.dimension,
        )

        if vectors.shape != expected_shape:
            raise RuntimeError(
                "Unexpected embedding shape: "
                f"{vectors.shape}, "
                f"expected {expected_shape}"
            )

        if not np.all(np.isfinite(vectors)):
            raise RuntimeError(
                "Embedding contains NaN or Inf"
            )

        norms = np.linalg.norm(
            vectors,
            axis=1,
        )

        if np.any(norms <= 1e-12):
            raise RuntimeError(
                "Embedding contains zero vectors"
            )

        if self.config.normalize:
            if not np.allclose(
                norms,
                1.0,
                atol=1e-4,
            ):
                raise RuntimeError(
                    "Embedding normalization failed"
                )

        return vectors

    def encode_documents(
        self,
        texts: Sequence[str],
    ) -> np.ndarray:
        """Encode a batch of document texts."""

        return self._encode(
            texts,
            is_query=False,
        )

    def encode_queries(
        self,
        texts: Sequence[str],
    ) -> np.ndarray:
        """Encode a batch of search queries."""

        return self._encode(
            texts,
            is_query=True,
        )

    def encode_document(
        self,
        text: str,
    ) -> np.ndarray:
        """Encode a single document."""

        return self.encode_documents([text])[0]

    def encode_query(
        self,
        text: str,
    ) -> np.ndarray:
        """Encode a single query."""

        return self.encode_queries([text])[0]
```

### 文件三：`src/llm/embedding/similarity.py`

负责向量归一化、余弦相似度计算、批量计算和基础排序。

```python
"""Vector similarity utilities."""

from __future__ import annotations

import numpy as np


EPSILON = 1e-12


def _validate_array(
    values: np.ndarray,
) -> np.ndarray:
    """Convert input to a finite float32 array."""

    array = np.asarray(
        values,
        dtype=np.float32,
    )

    if array.ndim not in (1, 2):
        raise ValueError(
            "Expected a 1D or 2D array"
        )

    if array.shape[-1] == 0:
        raise ValueError(
            "Vector dimension cannot be zero"
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            "Vector contains NaN or Inf"
        )

    return array


def l2_normalize(
    vectors: np.ndarray,
) -> np.ndarray:
    """Normalize vectors along their last axis."""

    array = _validate_array(vectors)

    norms = np.linalg.norm(
        array,
        axis=-1,
        keepdims=True,
    )

    if np.any(norms <= EPSILON):
        raise ValueError(
            "Cannot normalize a zero vector"
        )

    return (
        array / norms
    ).astype(np.float32)


def cosine_similarity(
    vector_a: np.ndarray,
    vector_b: np.ndarray,
) -> float:
    """Calculate cosine similarity between two vectors."""

    a = _validate_array(vector_a)
    b = _validate_array(vector_b)

    if a.ndim != 1 or b.ndim != 1:
        raise ValueError(
            "Both inputs must be 1D vectors"
        )

    if a.shape != b.shape:
        raise ValueError(
            "Vector dimensions do not match"
        )

    a = l2_normalize(a)
    b = l2_normalize(b)

    score = np.dot(a, b)

    return float(
        np.clip(score, -1.0, 1.0)
    )


def cosine_similarity_matrix(
    queries: np.ndarray,
    documents: np.ndarray,
) -> np.ndarray:
    """Calculate pairwise cosine similarities.

    Input:
        queries:   (Q, D)
        documents: (N, D)

    Output:
        scores:    (Q, N)
    """

    q = _validate_array(queries)
    d = _validate_array(documents)

    if q.ndim != 2 or d.ndim != 2:
        raise ValueError(
            "Queries and documents must be 2D matrices"
        )

    if q.shape[1] != d.shape[1]:
        raise ValueError(
            "Embedding dimensions do not match"
        )

    q = l2_normalize(q)
    d = l2_normalize(d)

    scores = q @ d.T

    return np.clip(
        scores,
        -1.0,
        1.0,
    ).astype(np.float32)


def rank_by_similarity(
    query: np.ndarray,
    documents: np.ndarray,
    top_k: int = 5,
) -> list[tuple[int, float]]:
    """Rank documents by cosine similarity.

    Returns:
        A list of (document_index, similarity_score).
    """

    if top_k <= 0:
        raise ValueError(
            "top_k must be greater than zero"
        )

    q = _validate_array(query)
    d = _validate_array(documents)

    if q.ndim != 1:
        raise ValueError(
            "Query must be a 1D vector"
        )

    if d.ndim != 2:
        raise ValueError(
            "Documents must be a 2D matrix"
        )

    if q.shape[0] != d.shape[1]:
        raise ValueError(
            "Embedding dimensions do not match"
        )

    if len(d) == 0:
        return []

    scores = cosine_similarity_matrix(
        q.reshape(1, -1),
        d,
    )[0]

    k = min(top_k, len(scores))

    # Stable sorting makes tied results reproducible.
    indices = np.argsort(
        -scores,
        kind="stable",
    )[:k]

    return [
        (
            int(index),
            float(scores[index]),
        )
        for index in indices
    ]
```

### 文件四：`src/llm/embedding/financial_corpus.py`

这个文件负责金融文本数据结构、模拟数据、信息可得时间过滤和向量持久化。

为了不依赖尚未确认的新闻数据文件，我们今天使用明确标记的模拟金融文本。

```python
"""Financial documents and embedding persistence."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np


def _parse_datetime(value: str) -> datetime:
    """Parse an ISO timestamp with timezone information."""

    result = datetime.fromisoformat(value)

    if result.tzinfo is None:
        raise ValueError(
            "Timestamp must contain timezone information"
        )

    if result.utcoffset() is None:
        raise ValueError(
            "Invalid timezone information"
        )

    return result


@dataclass(frozen=True)
class FinancialDocument:
    """A financial text document with point-in-time metadata."""

    document_id: str
    stock_code: str
    title: str
    content: str
    document_type: str
    published_at: str
    available_at: str
    source: str

    def __post_init__(self) -> None:
        fields = {
            "document_id": self.document_id,
            "stock_code": self.stock_code,
            "title": self.title,
            "content": self.content,
            "document_type": self.document_type,
            "source": self.source,
        }

        for name, value in fields.items():
            if not isinstance(value, str):
                raise TypeError(
                    f"{name} must be a string"
                )

            if not value.strip():
                raise ValueError(
                    f"{name} cannot be empty"
                )

        published = _parse_datetime(
            self.published_at
        )

        available = _parse_datetime(
            self.available_at
        )

        if available < published:
            raise ValueError(
                "available_at cannot be earlier "
                "than published_at"
            )

    @property
    def text(self) -> str:
        """Text passed to the embedding model."""

        return (
            f"标题：{self.title}\n"
            f"正文：{self.content}"
        )

    @property
    def content_hash(self) -> str:
        """Stable fingerprint of the encoded text."""

        return hashlib.sha256(
            self.text.encode("utf-8")
        ).hexdigest()


def build_demo_documents() -> list[FinancialDocument]:
    """Create synthetic financial texts for teaching.

    These documents do not describe real companies
    or actual market events.
    """

    records = [
        (
            "DOC001",
            "DEMO001",
            "年度业绩预增公告",
            "公司预计年度净利润同比增长30%至50%，"
            "主要原因是主营业务收入增加及毛利率改善。",
            "announcement",
        ),
        (
            "DOC002",
            "DEMO002",
            "公司盈利水平显著改善",
            "受益于产品销量提升和生产成本下降，"
            "企业全年盈利能力明显增强。",
            "news",
        ),
        (
            "DOC003",
            "DEMO003",
            "年度业绩预减公告",
            "公司预计年度净利润同比下降40%，"
            "主要受到市场需求疲软和原材料成本上涨影响。",
            "announcement",
        ),
        (
            "DOC004",
            "DEMO004",
            "董事长辞职公告",
            "公司董事长因个人原因辞去相关职务，"
            "董事会将按照规定选举新任董事长。",
            "announcement",
        ),
        (
            "DOC005",
            "DEMO005",
            "股份回购计划",
            "公司计划使用自有资金回购部分股份，"
            "回购资金总额预计为人民币两亿元。",
            "announcement",
        ),
        (
            "DOC006",
            "DEMO006",
            "公司债务违约风险提示",
            "公司因流动性紧张未能按期偿还部分债务，"
            "正在与债权人协商债务重组方案。",
            "announcement",
        ),
        (
            "DOC007",
            "DEMO007",
            "新能源汽车行业需求增长",
            "新能源汽车市场销量持续提升，"
            "行业需求增长带动产业链企业订单增加。",
            "news",
        ),
        (
            "DOC008",
            "DEMO008",
            "货币政策调整",
            "相关政策提出保持流动性合理充裕，"
            "进一步降低实体经济融资成本。",
            "news",
        ),
    ]

    documents: list[FinancialDocument] = []

    for index, record in enumerate(records):
        (
            document_id,
            stock_code,
            title,
            content,
            document_type,
        ) = record

        day = index + 1

        documents.append(
            FinancialDocument(
                document_id=document_id,
                stock_code=stock_code,
                title=title,
                content=content,
                document_type=document_type,
                published_at=(
                    f"2025-01-{day:02d}T18:00:00+08:00"
                ),
                available_at=(
                    f"2025-01-{day:02d}T18:05:00+08:00"
                ),
                source="synthetic_demo",
            )
        )

    return documents


def filter_available_documents(
    documents: Sequence[FinancialDocument],
    as_of: datetime,
) -> list[FinancialDocument]:
    """Return documents available at the research timestamp."""

    if (
        as_of.tzinfo is None
        or as_of.utcoffset() is None
    ):
        raise ValueError(
            "as_of must contain timezone information"
        )

    return [
        document
        for document in documents
        if _parse_datetime(
            document.available_at
        ) <= as_of
    ]


def save_embedding_corpus(
    documents: Sequence[FinancialDocument],
    embeddings: np.ndarray,
    output_dir: Path,
    *,
    model_name: str,
    normalized: bool,
    max_seq_length: int,
    query_prefix: str,
) -> Path:
    """Save embeddings, metadata and a corpus manifest."""

    vectors = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    if not model_name.strip():
        raise ValueError(
            "model_name cannot be empty"
        )

    if vectors.ndim != 2:
        raise ValueError(
            "Embeddings must be a 2D matrix"
        )

    if len(documents) != len(vectors):
        raise ValueError(
            "Document count and embedding count differ"
        )

    if len(documents) == 0:
        raise ValueError(
            "Cannot save an empty corpus"
        )

    if vectors.shape[1] == 0:
        raise ValueError(
            "Embedding dimension cannot be zero"
        )

    if not np.all(np.isfinite(vectors)):
        raise ValueError(
            "Embeddings contain NaN or Inf"
        )

    norms = np.linalg.norm(
        vectors,
        axis=1,
    )

    if np.any(norms <= 1e-12):
        raise ValueError(
            "Embeddings contain zero vectors"
        )

    if normalized and not np.allclose(
        norms,
        1.0,
        atol=1e-4,
    ):
        raise ValueError(
            "Expected normalized embeddings"
        )

    document_ids = [
        doc.document_id
        for doc in documents
    ]

    if len(set(document_ids)) != len(document_ids):
        raise ValueError(
            "Duplicate document IDs"
        )

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    vector_path = (
        output_dir / "embeddings.npy"
    )

    document_path = (
        output_dir / "documents.jsonl"
    )

    manifest_path = (
        output_dir / "manifest.json"
    )

    np.save(
        vector_path,
        vectors,
        allow_pickle=False,
    )

    with document_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        for index, document in enumerate(documents):
            record = {
                "embedding_index": index,
                **asdict(document),
                "content_hash": document.content_hash,
            }

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )

    manifest = {
        "schema_version": 1,
        "model_name": model_name,
        "dimension": int(vectors.shape[1]),
        "document_count": len(documents),
        "dtype": str(vectors.dtype),
        "normalized": normalized,
        "max_seq_length": max_seq_length,
        "query_prefix": query_prefix,
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "embedding_file": vector_path.name,
        "document_file": document_path.name,
        "embedding_sha256": hashlib.sha256(
            vector_path.read_bytes()
        ).hexdigest(),
        "document_sha256": hashlib.sha256(
            document_path.read_bytes()
        ).hexdigest(),
    }

    with manifest_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            ensure_ascii=False,
            indent=2,
        )

    return manifest_path
```

### 文件五：`scripts/run_embedding_demo.py`

这是今天的主程序。

```python
"""Day 42: financial text embedding demonstration."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from src.llm.embedding import (
    EmbeddingConfig,
    TextEmbedder,
    build_demo_documents,
    filter_available_documents,
    cosine_similarity,
    cosine_similarity_matrix,
    rank_by_similarity,
    save_embedding_corpus,
)


PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "embeddings"
    / "day42"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Financial text embedding demonstration"
        )
    )

    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Custom financial search query",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--as-of",
        type=str,
        default="2025-01-10T09:30:00+08:00",
        help="Point-in-time research timestamp",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )

    return parser.parse_args()


def run() -> None:
    args = parse_args()

    if args.top_k <= 0:
        raise ValueError(
            "top-k must be greater than zero"
        )

    as_of = datetime.fromisoformat(
        args.as_of
    )

    config = EmbeddingConfig.from_env()

    print("=" * 65)
    print("Day42 Financial Embedding Demo")
    print("=" * 65)

    print(f"Model: {config.model_name}")
    print(f"Device: {config.device}")
    print(f"Batch size: {config.batch_size}")
    print(f"As of: {as_of.isoformat()}")

    documents = build_demo_documents()

    documents = filter_available_documents(
        documents,
        as_of,
    )

    if not documents:
        raise RuntimeError(
            "No documents available at this timestamp"
        )

    print(
        f"Available documents: {len(documents)}"
    )

    print("\nLoading embedding model...")

    embedder = TextEmbedder(config)

    print(
        f"Embedding dimension: "
        f"{embedder.dimension}"
    )

    print(
        f"Max sequence length: "
        f"{embedder.max_seq_length}"
    )

    texts = [
        document.text
        for document in documents
    ]

    print("\nEncoding financial documents...")

    document_vectors = (
        embedder.encode_documents(texts)
    )

    print(
        f"Embedding shape: "
        f"{document_vectors.shape}"
    )

    print(
        f"Embedding dtype: "
        f"{document_vectors.dtype}"
    )

    print(
        f"Vector storage: "
        f"{document_vectors.nbytes} bytes"
    )

    print("\nFirst document:")
    print(documents[0].title)

    print("First 10 embedding values:")

    print(
        np.array2string(
            document_vectors[0][:10],
            precision=6,
        )
    )

    print("\nVector norms:")

    norms = np.linalg.norm(
        document_vectors,
        axis=1,
    )

    print(
        np.round(norms, 6)
    )

    if len(documents) >= 2:
        score = cosine_similarity(
            document_vectors[0],
            document_vectors[1],
        )

        print(
            "\nSimilarity between first "
            "two documents:"
        )

        print(
            f"{documents[0].title} <-> "
            f"{documents[1].title}: "
            f"{score:.6f}"
        )

    similarity_matrix = (
        cosine_similarity_matrix(
            document_vectors,
            document_vectors,
        )
    )

    print("\nDocument similarity matrix:")

    print(
        np.round(
            similarity_matrix,
            3,
        )
    )

    queries = (
        [args.query]
        if args.query is not None
        else [
            "哪些公司盈利能力有所改善？",
            "哪些公司存在债务违约风险？",
            "上市公司高管发生变动",
        ]
    )

    query_vectors = (
        embedder.encode_queries(queries)
    )

    for query, query_vector in zip(
        queries,
        query_vectors,
    ):
        print("\n" + "-" * 65)
        print(f"Query: {query}")

        results = rank_by_similarity(
            query_vector,
            document_vectors,
            top_k=args.top_k,
        )

        for rank, (
            document_index,
            score,
        ) in enumerate(
            results,
            start=1,
        ):
            document = documents[
                document_index
            ]

            print(
                f"\nRank {rank} | "
                f"Score: {score:.6f}"
            )

            print(
                f"Document: "
                f"{document.document_id}"
            )

            print(
                f"Stock: "
                f"{document.stock_code}"
            )

            print(
                f"Title: "
                f"{document.title}"
            )

            print(
                f"Content: "
                f"{document.content}"
            )

    manifest_path = save_embedding_corpus(
        documents,
        document_vectors,
        args.output_dir,
        model_name=config.model_name,
        normalized=config.normalize,
        max_seq_length=(
            embedder.max_seq_length
        ),
        query_prefix=config.query_prefix,
    )

    print("\n" + "=" * 65)
    print("Embedding corpus saved successfully")
    print(f"Output: {args.output_dir}")
    print(f"Manifest: {manifest_path}")
    print("=" * 65)


def main() -> int:
    try:
        run()
        return 0

    except Exception as exc:
        print(
            f"Error: {exc}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
```

### 文件六：`tests/test_embedding.py`

今天的单元测试使用 Fake Model，不需要每次执行 pytest 都下载和加载真实的 BGE 模型。

这也是比较标准的机器学习工程测试方式：将模型推理与业务逻辑测试分离。

```python
"""Unit tests for the embedding module."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from src.llm.embedding import (
    EmbeddingConfig,
    TextEmbedder,
    l2_normalize,
    cosine_similarity,
    cosine_similarity_matrix,
    rank_by_similarity,
    build_demo_documents,
    filter_available_documents,
    save_embedding_corpus,
)


class FakeEmbeddingModel:
    """Deterministic model for offline testing."""

    max_seq_length = 512

    def __init__(self) -> None:
        self.last_texts: list[str] = []

    def get_sentence_embedding_dimension(
        self,
    ) -> int:
        return 3

    def encode(
        self,
        sentences: list[str],
        **kwargs,
    ) -> np.ndarray:

        self.last_texts = list(sentences)

        vectors: list[list[float]] = []

        for sentence in sentences:
            if (
                "盈利" in sentence
                or "利润" in sentence
            ):
                vectors.append(
                    [1.0, 0.0, 0.0]
                )

            elif (
                "债务" in sentence
                or "违约" in sentence
            ):
                vectors.append(
                    [0.0, 1.0, 0.0]
                )

            else:
                vectors.append(
                    [0.0, 0.0, 1.0]
                )

        result = np.asarray(
            vectors,
            dtype=np.float32,
        )

        if kwargs.get(
            "normalize_embeddings",
            False,
        ):
            result = l2_normalize(result)

        return result


@pytest.fixture
def embedder() -> TextEmbedder:
    return TextEmbedder(
        EmbeddingConfig(),
        model=FakeEmbeddingModel(),
    )


def test_l2_normalize() -> None:
    vector = np.array(
        [3.0, 4.0],
        dtype=np.float32,
    )

    normalized = l2_normalize(vector)

    np.testing.assert_allclose(
        normalized,
        [0.6, 0.8],
        atol=1e-6,
    )

    assert np.linalg.norm(
        normalized
    ) == pytest.approx(1.0)


def test_cosine_same_direction() -> None:
    a = np.array([1.0, 2.0])
    b = np.array([10.0, 20.0])

    assert cosine_similarity(
        a, b
    ) == pytest.approx(1.0)


def test_cosine_orthogonal() -> None:
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])

    assert cosine_similarity(
        a, b
    ) == pytest.approx(0.0)


def test_cosine_opposite() -> None:
    a = np.array([1.0, 0.0])
    b = np.array([-1.0, 0.0])

    assert cosine_similarity(
        a, b
    ) == pytest.approx(-1.0)


def test_zero_vector_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="zero vector",
    ):
        l2_normalize(
            np.array([0.0, 0.0])
        )


def test_non_finite_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="NaN or Inf",
    ):
        l2_normalize(
            np.array([1.0, np.nan])
        )


def test_dimension_mismatch() -> None:
    with pytest.raises(
        ValueError,
        match="dimensions",
    ):
        cosine_similarity(
            np.array([1.0, 2.0]),
            np.array([1.0, 2.0, 3.0]),
        )


def test_similarity_matrix() -> None:
    queries = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
    ])

    documents = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
    ])

    scores = cosine_similarity_matrix(
        queries,
        documents,
    )

    expected = np.array([
        [1.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ])

    assert scores.shape == (2, 3)

    np.testing.assert_allclose(
        scores,
        expected,
        atol=1e-6,
    )


def test_rank_by_similarity() -> None:
    query = np.array([1.0, 0.0])

    documents = np.array([
        [0.0, 1.0],
        [1.0, 0.0],
        [-1.0, 0.0],
    ])

    results = rank_by_similarity(
        query,
        documents,
        top_k=2,
    )

    assert results[0][0] == 1

    assert results[0][1] == (
        pytest.approx(1.0)
    )

    assert results[1][0] == 0


def test_empty_documents() -> None:
    results = rank_by_similarity(
        np.array([1.0, 0.0]),
        np.empty((0, 2)),
    )

    assert results == []


def test_batch_encoding(
    embedder: TextEmbedder,
) -> None:

    vectors = embedder.encode_documents([
        "公司盈利增长",
        "公司债务违约",
        "董事长辞职",
    ])

    assert vectors.shape == (3, 3)
    assert vectors.dtype == np.float32

    np.testing.assert_allclose(
        vectors,
        np.eye(3),
    )


def test_empty_text(
    embedder: TextEmbedder,
) -> None:

    with pytest.raises(
        ValueError,
        match="empty",
    ):
        embedder.encode_document("  ")


def test_empty_batch(
    embedder: TextEmbedder,
) -> None:

    result = embedder.encode_documents([])

    assert result.shape == (0, 3)


def test_query_prefix() -> None:
    model = FakeEmbeddingModel()

    embedder = TextEmbedder(
        EmbeddingConfig(),
        model=model,
    )

    embedder.encode_query(
        "公司盈利改善"
    )

    assert model.last_texts[0].startswith(
        embedder.config.query_prefix
    )

    embedder.encode_document(
        "公司盈利改善"
    )

    assert model.last_texts == [
        "公司盈利改善"
    ]


def test_point_in_time_filter() -> None:
    documents = build_demo_documents()

    as_of = datetime.fromisoformat(
        "2025-01-03T18:03:00+08:00"
    )

    available = filter_available_documents(
        documents,
        as_of,
    )

    assert len(available) == 2

    assert [
        doc.document_id
        for doc in available
    ] == [
        "DOC001",
        "DOC002",
    ]


def test_invalid_available_time() -> None:
    document = build_demo_documents()[0]

    with pytest.raises(
        ValueError,
        match="earlier",
    ):
        replace(
            document,
            available_at=(
                "2024-12-31T10:00:00+08:00"
            ),
        )


def test_save_embedding_corpus(
    tmp_path: Path,
    embedder: TextEmbedder,
) -> None:

    documents = build_demo_documents()[:3]

    vectors = embedder.encode_documents([
        document.text
        for document in documents
    ])

    manifest_path = save_embedding_corpus(
        documents,
        vectors,
        tmp_path,
        model_name="fake-model",
        normalized=True,
        max_seq_length=512,
        query_prefix="",
    )

    assert manifest_path.exists()

    loaded_vectors = np.load(
        tmp_path / "embeddings.npy",
        allow_pickle=False,
    )

    np.testing.assert_allclose(
        loaded_vectors,
        vectors,
    )

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    assert manifest["document_count"] == 3
    assert manifest["dimension"] == 3
    assert manifest["normalized"] is True

    lines = (
        tmp_path / "documents.jsonl"
    ).read_text(
        encoding="utf-8"
    ).splitlines()

    assert len(lines) == 3

    first_record = json.loads(lines[0])

    assert first_record[
        "embedding_index"
    ] == 0

    assert first_record[
        "document_id"
    ] == documents[0].document_id


def test_save_count_mismatch(
    tmp_path: Path,
) -> None:

    documents = build_demo_documents()[:2]

    with pytest.raises(
        ValueError,
        match="count",
    ):
        save_embedding_corpus(
            documents,
            np.array([[1.0, 0.0]]),
            tmp_path,
            model_name="fake-model",
            normalized=True,
            max_seq_length=512,
            query_prefix="",
        )
```

至此，今天的六个核心代码文件全部给出。

---

## 七、代码逐步解析

### 7.1 整体工程架构

```text
FinancialDocument / demo corpus
            ↓
     TextEmbedder.encode_*
            ↓
      float32 embeddings
            ↓
  similarity / rank_by_similarity
            ↓
 save_embedding_corpus → npy + jsonl + manifest
```

整体上分为四层：

| 层级 | 模块 | 职责 |
|------|------|------|
| 数据层 | financial_corpus | 金融文本与元数据 |
| 模型层 | encoder | 文本向量化 |
| 算法层 | similarity | 数学计算 |
| 应用层 | run_embedding_demo | 业务流程 |

这种设计避免了将模型推理、金融业务、数学运算和文件读写全部耦合在一个脚本中。

### 7.2 为什么区分 Query 和 Document？

代码中有两个接口：

```python
embedder.encode_documents(texts)
```

以及：

```python
embedder.encode_queries(queries)
```

它们调用的是同一个模型，但查询文本可能需要增加检索指令。

对于今天的 BGE 模型：

原始 Query：

```text
哪些公司盈利能力有所改善？
```

模型实际接收：

```text
为这个句子生成表示以用于检索相关文章：哪些公司盈利能力有所改善？
```

Document 则直接编码：

```text
标题：年度业绩预增公告
正文：公司预计年度净利润同比增长30%至50%……
```

这种方式称为非对称检索（Asymmetric Retrieval）。

因为用户的查询通常很短，而文档相对较长，两者承担的语义角色不同。

不同模型可能要求不同的 Query Prefix，因此我们将它作为配置项，而不是写死在业务逻辑中。

### 7.3 为什么使用 Batch Encoding？

假设我们有 1000 条新闻。

不推荐：

```python
for text in texts:
    vector = embedder.encode_document(text)
```

这种方式会频繁触发模型推理。

推荐：

```python
vectors = embedder.encode_documents(texts)
```

内部通过：

```python
batch_size=16
```

分批进行模型推理。

Transformer 可以利用张量运算并行处理多个输入，提高硬件利用率。

不过 Batch Size 并不是越大越好，过大可能导致内存不足。

### 7.4 为什么使用 float32？

我们的 Embedding 向量使用：

```python
dtype=np.float32
```

每个元素占用 4 字节。

对于 512 维向量：

$$
512\times 4=2048\text{ Bytes}
$$

每条文本向量约占 2 KiB。

```text
以 512 维 float32 为例：
1 条 ≈ 2 KiB
1 万条 ≈ 20 MiB
100 万条 ≈ 2 GiB（仅向量本体）
```

如果我们未来需要存储几百万条金融新闻，向量索引、压缩和内存管理就会成为必须考虑的问题。

### 7.5 为什么需要 FinancialDocument？

我们不能只保存一个文本列表和一个向量矩阵。

例如：

```python
texts = [
    "公司利润增长",
    "公司债务违约",
]
```

虽然可以计算语义相似度，但无法知道这些文本：

* 属于哪只股票；
* 来源于哪份公告；
* 什么时候发布；
* 什么时候被系统获取；
* 是否在历史研究时点已经可用。

因此我们定义了：

```python
@dataclass(frozen=True)
class FinancialDocument:
    ...
```

其中最重要的两个时间字段是：

| 字段 | 含义 |
|------|------|
| published_at | 文档实际发布时间 |
| available_at | 文档对研究系统可用的时间 |

假设一份公告在 18:00 发布，但我们的数据采集系统 18:05 才获取。

那么：

```text
published_at = 18:00
available_at = 18:05
```

在 18:03 进行历史模拟时，不能使用这份公告。

这是我们之前量化回测中一直强调的 Point-in-Time 原则在文本数据领域的延伸。

对于真实研究，还需要考虑文档修订时间、模型训练截止时间、历史数据覆盖范围和实际交易执行时点。

### 7.6 为什么保存三个文件？

#### `embeddings.npy`

保存数值向量矩阵。

```python
vectors = np.load(
    "data/embeddings/day42/embeddings.npy",
    allow_pickle=False,
)
```

预期形状：

```text
(8, 512)
```

#### `documents.jsonl`

保存文档原文和元数据。

每一行对应一条文档：

```json
{
  "embedding_index": 0,
  "document_id": "DOC001",
  "stock_code": "DEMO001",
  "title": "年度业绩预增公告",
  "document_type": "announcement",
  "published_at": "2025-01-01T18:00:00+08:00",
  "available_at": "2025-01-01T18:05:00+08:00",
  "source": "synthetic_demo"
}
```

实际文件还包含正文和内容哈希。

其中：

```text
embedding_index = 0
```

表示这条文档对应向量矩阵中的第 0 行。

#### `manifest.json`

保存整个向量集合的配置信息。

例如：

```json
{
  "schema_version": 1,
  "model_name": "BAAI/bge-small-zh-v1.5",
  "dimension": 512,
  "document_count": 8,
  "dtype": "float32",
  "normalized": true,
  "max_seq_length": 512,
  "embedding_file": "embeddings.npy",
  "document_file": "documents.jsonl"
}
```

实际文件还包含生成时间、查询指令以及文件哈希。

为什么模型名称如此重要？

因为即使两个模型都输出 512 维向量，它们也可能处于完全不同的语义空间。

不同 Embedding 模型生成的向量不能因为维度相同，就直接混合进行语义检索。

生产环境中还应记录模型的具体 revision、依赖版本，并采用原子写入或版本化目录。今天先完成基础持久化，不提前展开 Day49 的完整工程化内容。

---

## 八、运行与测试

### 8.1 第一步：运行单元测试

在 `quant_ml` 根目录下执行：

```bash
python -m pytest tests/test_embedding.py -v
```

预计会收集 18 个测试。

预期输出示例：

```text
collected 18 items

test_l2_normalize PASSED
test_cosine_same_direction PASSED
test_cosine_orthogonal PASSED
test_cosine_opposite PASSED
test_zero_vector_rejected PASSED
test_non_finite_rejected PASSED
test_dimension_mismatch PASSED
test_similarity_matrix PASSED
test_rank_by_similarity PASSED
test_empty_documents PASSED
test_batch_encoding PASSED
test_empty_text PASSED
test_empty_batch PASSED
test_query_prefix PASSED
test_point_in_time_filter PASSED
test_invalid_available_time PASSED
test_save_embedding_corpus PASSED
test_save_count_mismatch PASSED

18 passed
```

这是预期结果，并非已经在你的本地工程中实际运行得到的结果。

这些测试不需要真实模型，也不需要网络或 API Key。

### 8.2 第二步：运行真实模型

```bash
python -m scripts.run_embedding_demo
```

第一次运行需要下载 BGE 模型及其配置文件，因此需要能够访问 Hugging Face 模型仓库。

下载完成后，模型通常会缓存在本地，后续可以复用。

今天不需要配置：

```text
DEEPSEEK_API_KEY
OPENAI_API_KEY
```

也不会产生 DeepSeek API 调用费用。

预期输出示例：

```text
=================================================================
Day42 Financial Embedding Demo
=================================================================
Model: BAAI/bge-small-zh-v1.5
Device: cpu
Batch size: 16
As of: 2025-01-10T09:30:00+08:00
Available documents: 8

Loading embedding model...
Embedding dimension: 512
Max sequence length: 512

Encoding financial documents...
Embedding shape: (8, 512)
Embedding dtype: float32
Vector storage: 16384 bytes

First document:
年度业绩预增公告

First 10 embedding values:
[模型实际计算的浮点数]

Vector norms:
[1. 1. 1. 1. 1. 1. 1. 1.]
```

接下来会输出文档之间的相似度矩阵，以及三组查询的 Top-3 结果。

下面用示意分数说明我们希望观察到的结果，而不是伪造实际模型实验数据。

```text
Query: 哪些公司盈利能力有所改善？
  期望靠前：业绩预增 / 盈利改善类文档

Query: 哪些公司存在债务违约风险？
  期望靠前：债务违约 / 流动性紧张类文档

Query: 上市公司高管发生变动
  期望靠前：董事长辞职类文档
```

实际排名和分数必须以你本地模型输出为准。

### 8.3 第三步：自定义查询

```bash
python -m scripts.run_embedding_demo \
    --query "上市公司股份回购" \
    --top-k 3
```

再尝试：

```bash
python -m scripts.run_embedding_demo \
    --query "公司经营出现重大风险" \
    --top-k 5
```

建议重点观察：

相同文档在不同 Query 下的相似度是否发生变化，以及语义相关但没有使用相同关键词的文档能否被检索出来。

### 8.4 第四步：验证历史时间过滤

```bash
python -m scripts.run_embedding_demo \
    --as-of "2025-01-03T18:03:00+08:00" \
    --output-dir data/embeddings/day42_pit
```

由于第三条文档 18:00 发布，但 18:05 才可用，所以 18:03 时只能使用前两条文档。

预期输出：

```text
Available documents: 2
Embedding shape: (2, 512)
```

这一步对于我们的量化系统非常重要。

### 8.5 第五步：检查持久化文件

```bash
ls -lh data/embeddings/day42/
```

预期生成：

```text
documents.jsonl
embeddings.npy
manifest.json
```

查看 Manifest：

```bash
cat data/embeddings/day42/manifest.json
```

验证向量矩阵：

```bash
python -c "
import numpy as np

x = np.load(
    'data/embeddings/day42/embeddings.npy',
    allow_pickle=False
)

print('Shape:', x.shape)
print('Dtype:', x.dtype)
print('Norms:', np.linalg.norm(x, axis=1))
"
```

### 8.6 可选扩展：使用 Apple Silicon GPU

如果 CPU 版本正常运行，可以尝试：

```bash
export EMBEDDING_DEVICE=mps
python -m scripts.run_embedding_demo
```

如果出现 MPS 算子不支持、内存异常等问题，可以切回 CPU：

```bash
export EMBEDDING_DEVICE=cpu
```

对于今天只有 8 条文本的实验，CPU 完全足够，不必急于进行硬件加速。

### 8.7 常见错误及处理方式

| 错误 | 可能原因 | 处理方式 |
|------|----------|----------|
| ModuleNotFoundError | 依赖未安装 | 检查虚拟环境 |
| No matching distribution | Python 版本或平台不兼容 | 使用 Python 3.12 独立环境 |
| Failed to load embedding model | 网络或模型下载失败 | 检查模型仓库访问 |
| MPS RuntimeError | GPU 算子或设备问题 | 切回 CPU |
| Unexpected embedding shape | 模型输出维度异常 | 检查模型配置 |
| Vector dimensions do not match | 不同维度向量混用 | 统一模型 |
| NaN or Inf | 输入或模型计算异常 | 检查数值有效性 |
| No documents available | 查询时间早于数据可用时间 | 检查 as_of |
| Timestamp must contain timezone | 时间缺少时区 | 使用带时区 ISO 格式 |

---

## 九、Embedding 在量化金融中的应用

这一部分是今天完成核心目标后的应用扩展，不涉及实际交易策略的有效性结论。

### 9.1 金融新闻语义检索

假设我们每天获取 5000 条金融新闻。

用户想研究：

> 哪些上市公司最近面临经营现金流恶化的问题？

传统搜索需要人为构造大量关键词：

```text
现金流下降
经营现金流为负
资金周转困难
回款周期延长
应收账款增加
流动性紧张
```

Embedding 可以帮助召回部分没有直接出现这些关键词，但语义相关的新闻。

后续再通过 LLM 提取具体事实。

### 9.2 公告事件聚类

将大量公告向量化之后，可以尝试使用 K-Means、HDBSCAN 等算法对向量进行聚类。

```text
公告向量空间
  · 业绩预告簇
  · 股权变动簇
  · 债务风险簇
  · 高管变动簇
  · 回购增持簇
```

### 9.3 文本因子研究

这是 Embedding 与我们之前的量化机器学习工程结合的重要方向。

我们之前的因子矩阵主要包含：

$$
X=
\begin{bmatrix}
PE & PB & ROE & Momentum
\end{bmatrix}
$$

未来可以增加文本特征：

$$
X=
\begin{bmatrix}
PE & PB & ROE & Momentum & TextFeature_1 & \cdots & TextFeature_k
\end{bmatrix}
$$

一种研究思路是将公告向量与特定事件主题向量进行比较。

例如：

$$
F_{i,t}^{risk}=\cos(v_{i,t},v_{risk})
$$

其中：

* $i$：股票。
* $t$：研究时间。
* $v_{i,t}$：该股票在 $t$ 时刻已经可用的公告向量。
* $v_{risk}$：债务风险主题的参考向量。
* $F_{i,t}^{risk}$：风险主题相似度特征。

假设某只股票最近有三份公告：

| 公告 | 与债务风险主题的相似度 |
|------|------------------------|
| 公告 A | 0.82 |
| 公告 B | 0.65 |
| 公告 C | 0.43 |

可以构造：

$$
F_{i,t}^{risk}=\max(0.82,0.65,0.43)=0.82
$$

或者使用时间衰减加权：

$$
F_{i,t}=\frac{\sum_{j=1}^{N}w_js_j}{\sum_{j=1}^{N}w_j}
$$

其中：

$$
w_j=e^{-\lambda\Delta t_j}
$$

* $s_j$：第 $j$ 条公告的主题相似度。
* $\Delta t_j$：公告可得时间距离研究时点的时间差。
* $\lambda$：衰减速度。

这样，近期公告对特征的贡献更大。

但这只是一个待验证的候选文本特征，不是已经有效的交易因子。

### 9.4 Embedding 不等于情绪分析

考虑以下两句话：

```text
公司预计净利润同比增长100%。
公司预计净利润同比下降100%。
```

它们可能具有很高的 Embedding 相似度，因为都讨论：

* 公司业绩；
* 净利润；
* 同比变化；
* 业绩预告。

但它们的财务方向完全不同。

| 技术 | 解决的问题 |
|------|------------|
| Embedding | 文本讨论什么，语义是否相关 |
| 情绪分类 | 文本表达的情绪倾向 |
| 事件提取 | 发生了什么事件 |
| 结构化输出 | 具体数值、主体和时间是什么 |
| 量化研究 | 特征是否具有未来收益预测能力 |

未来我们会将这些能力组合起来，而不是直接把 Embedding 相似度当作股票买卖信号。

---

## 十、今日练习题

今天安排五道练习，覆盖数学原理、模型机制、代码实践和量化应用。

### 练习一：余弦相似度计算

已知三个向量：

$$
A=[1,2,2]
$$

$$
B=[2,4,4]
$$

$$
C=[2,-1,0]
$$

请计算：

1. $A$ 的 L2 范数。
2. $A$ 和 $B$ 的余弦相似度。
3. $A$ 和 $C$ 的余弦相似度。
4. 为什么 $A$ 和 $B$ 的欧氏距离不为 0，但余弦相似度为 1？

### 练习二：Embedding 模型与语义理解

假设有三条文本：

```text
A：公司净利润同比增长50%。
B：公司净利润同比下降50%。
C：公司董事长因个人原因辞职。
```

回答：

1. 为什么 A 与 B 可能比 A 与 C 的相似度更高？
2. 是否可以直接使用 A 与 B 的相似度判断投资利好或利空？
3. 如何构造困难负样本改善模型训练？

### 练习三：实现时间衰减的新闻向量

某只股票最近有三条新闻，每条新闻都已经被转换为向量。

请实现：

$$
v=\frac{\sum_i w_i v_i}{\sum_i w_i}
$$

其中：

$$
w_i=e^{-\lambda\Delta t_i}
$$

要求支持：

* 多条新闻向量；
* 新闻距当前时间的天数；
* 时间半衰期；
* 输出归一化后的聚合向量；
* 异常输入检查。

### 练习四：实现向量去重

假设我们的金融新闻采集系统每天获取大量重复或近似重复的新闻。

请实现基于余弦相似度的基础去重程序。

要求：

* 输入 $N$ 条新闻向量；
* 按原始顺序处理；
* 如果当前新闻与任意已保留新闻的相似度达到阈值，则将其标记为重复候选；
* 返回保留索引与重复索引；
* 分析算法复杂度及金融场景中的风险。

### 练习五：金融文本因子设计

假设我们已经拥有过去三年的上市公司公告，并且每条公告都具有：

```text
stock_code
published_at
available_at
content
embedding
```

请设计一个基于债务风险主题的候选文本因子，并说明：

1. 如何定义主题向量？
2. 如何构造股票日频特征？
3. 如何防止未来信息泄漏？
4. 如何验证该特征是否具有收益预测能力？
5. 为什么不能仅根据语义相似度判断该因子有效？

---

## 十一、完整参考答案与解析

### 练习一参考答案

#### 第一问

$$
\|A\|_2=\sqrt{1^{2}+2^{2}+2^{2}}
$$

$$
=\sqrt{9}=3
$$

#### 第二问

$$
A\cdot B=1\times 2+2\times 4+2\times 4
$$

$$
=18
$$

$B$ 的范数：

$$
\|B\|_2=\sqrt{4+16+16}=6
$$

因此：

$$
\cos(A,B)=\frac{18}{3\times 6}=1
$$

#### 第三问

$$
A\cdot C=1\times 2+2\times(-1)+2\times 0
$$

$$
=0
$$

因此：

$$
\cos(A,C)=0
$$

$A$ 和 $C$ 在向量空间中正交。

#### 第四问

因为：

$$
B=2A
$$

它们的方向完全一致，但长度不同。

欧氏距离：

$$
D(A,B)=\sqrt{1+4+4}=3
$$

所以：

$$
\cos(A,B)=1
$$

$$
D(A,B)=3
$$

这再次说明余弦相似度主要衡量向量方向。

### 练习二参考答案

A 和 B 都属于上市公司业绩变化事件，包含相同的财务指标、同比变化和数值表达，因此在主题语义空间中可能非常接近。

但是两者的财务方向完全相反。

不能直接使用它们的余弦相似度判断利好或者利空。

一种困难负样本训练设计如下：

| 样本角色 | 文本 |
|----------|------|
| Query | 公司盈利水平显著改善 |
| Positive | 公司净利润同比增长50% |
| Hard Negative | 公司净利润同比下降50% |
| Easy Negative | 公司董事长辞职 |

通过对比学习，让模型在“盈利改善”这个具体检索任务中区分增长和下降。

不过，如果任务只是检索所有业绩公告，那么 A 和 B 都应该是相关文档。

因此，正负样本的定义必须服从具体业务任务，而不是简单地认为所有语义相反的句子都应该远离。

### 练习三参考答案

#### 数学推导

时间半衰期是指经过一定时间后，新闻的权重下降为原来的一半。

设半衰期为 $H$：

$$
e^{-\lambda H}=\frac{1}{2}
$$

两边取自然对数：

$$
-\lambda H=-\ln 2
$$

得到：

$$
\lambda=\frac{\ln 2}{H}
$$

因此权重也可以写成：

$$
w_i=2^{-\Delta t_i/H}
$$

#### 完整参考代码

可选新增文件：`scripts/exercise_day42_decay.py`

```python
"""Day 42 exercise: time-decayed embeddings."""

from __future__ import annotations

import numpy as np

from src.llm.embedding.similarity import (
    l2_normalize,
)


def aggregate_news_embeddings(
    embeddings: np.ndarray,
    ages_in_days: np.ndarray,
    half_life: float = 7.0,
) -> np.ndarray:
    """Aggregate news embeddings with time decay."""

    vectors = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    ages = np.asarray(
        ages_in_days,
        dtype=np.float64,
    )

    if vectors.ndim != 2:
        raise ValueError(
            "embeddings must be a 2D matrix"
        )

    if (
        len(vectors) == 0
        or vectors.shape[1] == 0
    ):
        raise ValueError(
            "embeddings cannot be empty"
        )

    if ages.ndim != 1:
        raise ValueError(
            "ages must be a 1D array"
        )

    if len(vectors) != len(ages):
        raise ValueError(
            "Embedding count and age count differ"
        )

    if not np.all(np.isfinite(vectors)):
        raise ValueError(
            "Invalid embedding values"
        )

    if not np.all(np.isfinite(ages)):
        raise ValueError(
            "Invalid age values"
        )

    if np.any(ages < 0):
        raise ValueError(
            "News age cannot be negative"
        )

    if (
        not np.isfinite(half_life)
        or half_life <= 0
    ):
        raise ValueError(
            "half_life must be positive and finite"
        )

    vectors = l2_normalize(vectors)

    decay = np.log(2.0) / half_life

    # Subtracting the minimum age prevents
    # all weights from underflowing to zero.
    relative_ages = ages - ages.min()

    weights = np.exp(
        -decay * relative_ages
    )

    weights /= weights.sum()

    aggregated = np.sum(
        vectors * weights[:, None],
        axis=0,
    )

    return l2_normalize(aggregated)


def main() -> None:
    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])

    ages = np.array([
        0.0,
        7.0,
        14.0,
    ])

    result = aggregate_news_embeddings(
        embeddings,
        ages,
        half_life=7.0,
    )

    print(
        "Aggregated embedding:",
        np.round(result, 6),
    )

    print(
        "Vector norm:",
        np.linalg.norm(result),
    )


if __name__ == "__main__":
    main()
```

运行：

```bash
python -m scripts.exercise_day42_decay
```

预期输出：

```text
Aggregated embedding: [0.872872 0.436436 0.218218]
Vector norm: 1.0
```

三条新闻的原始权重分别是：

$$
[1,0.5,0.25]
$$

经过加权和归一化之后，最新新闻对最终向量的贡献最大。

时间复杂度：

$$
O(Nd)
$$

其中 $N$ 是新闻数量，$d$ 是向量维度。

需要注意，聚合向量可能掩盖同一股票同时存在的多个不同事件，因此在真实研究中也可以保留各事件主题的独立特征。

### 练习四参考答案

可选新增文件：`scripts/exercise_day42_dedup.py`

```python
"""Day 42 exercise: semantic duplicate candidates."""

from __future__ import annotations

import numpy as np

from src.llm.embedding.similarity import (
    l2_normalize,
)


def deduplicate_embeddings(
    embeddings: np.ndarray,
    threshold: float = 0.95,
) -> tuple[list[int], list[int]]:
    """Find duplicate candidates by cosine similarity."""

    vectors = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    if vectors.ndim != 2:
        raise ValueError(
            "embeddings must be a 2D matrix"
        )

    if not np.isfinite(threshold):
        raise ValueError(
            "threshold must be finite"
        )

    if not 0.0 <= threshold <= 1.0:
        raise ValueError(
            "threshold must be between 0 and 1"
        )

    if vectors.shape[1] == 0:
        raise ValueError(
            "Embedding dimension cannot be zero"
        )

    if len(vectors) == 0:
        return [], []

    vectors = l2_normalize(vectors)

    kept_indices: list[int] = []
    duplicate_indices: list[int] = []

    for index, vector in enumerate(vectors):
        if not kept_indices:
            kept_indices.append(index)
            continue

        kept_vectors = vectors[
            kept_indices
        ]

        scores = np.clip(
            kept_vectors @ vector,
            -1.0,
            1.0,
        )

        if np.max(scores) >= threshold:
            duplicate_indices.append(index)
        else:
            kept_indices.append(index)

    return (
        kept_indices,
        duplicate_indices,
    )


def main() -> None:
    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.99, 0.01, 0.0],
        [0.0, 1.0, 0.0],
        [0.01, 0.99, 0.0],
        [0.0, 0.0, 1.0],
    ])

    kept, duplicates = (
        deduplicate_embeddings(
            embeddings,
            threshold=0.95,
        )
    )

    print("Kept indices:", kept)

    print(
        "Duplicate candidates:",
        duplicates,
    )


if __name__ == "__main__":
    main()
```

运行：

```bash
python -m scripts.exercise_day42_dedup
```

预期输出：

```text
Kept indices: [0, 2, 4]
Duplicate candidates: [1, 3]
```

#### 时间复杂度

最坏情况下，每条新闻都不重复，需要与之前所有已保留的新闻进行比较。

$$
O(N^{2}d)
$$

当新闻数量达到几十万甚至几百万时，这种算法的计算成本会非常高。

明天学习的向量索引技术可以帮助我们优化相似向量查找。

#### 金融场景中的重要风险

不能仅凭高相似度就永久删除公告。

例如：

```text
公司预计净利润增长30%。
公司将净利润增长预期修正为10%。
```

两条公告可能非常相似，但第二条包含新的重要信息。

真实金融新闻去重还应结合：

* 股票代码；
* 发布时间；
* 原始公告编号；
* 关键财务数值；
* 事件方向；
* 是否属于更正公告。

所以我们的函数返回的是重复候选索引，而不是直接删除原始数据。

### 练习五参考答案

#### 第一步：构建风险主题向量

可以选择多条具有明确债务风险语义的参考文本：

```text
公司未能按期偿还到期债务。
公司出现重大流动性危机。
公司债务违约并启动债务重组。
公司短期偿债能力显著恶化。
```

将它们分别向量化：

$$
r_1,r_2,r_3,r_4
$$

计算平均向量并归一化：

$$
v_{risk}=
\operatorname{Normalize}
\left(
\frac{1}{4}\sum_{j=1}^{4}r_j
\right)
$$

这样可以减少单一参考句子带来的表达偏差。

#### 第二步：计算公告风险主题相似度

对于股票 $i$ 的第 $j$ 条公告：

$$
s_{i,j}=\cos(v_{i,j},v_{risk})
$$

#### 第三步：构造日频特征

选择过去 30 天内已经可用的公告。

定义：

$$
F_{i,t}^{risk}=
\frac{
\sum_{j\in A_{i,t}} w_j s_{i,j}
}{
\sum_{j\in A_{i,t}} w_j
}
$$

其中：

$$
A_{i,t}=
\left\{
j:
t-30d\leq available\_at_j\leq t
\right\}
$$

这个集合保证只使用研究时点之前可获得的公告。

没有公告的股票应该明确标记为缺失，而不是简单认为风险为 0。

还可以增加公告数量特征，用于区分没有风险事件与没有可用数据。

#### 第四步：进行量化验证

假设我们研究未来 5 个交易日收益率：

$$
r_{i,t}^{(5)}=\frac{P_{i,t+5}}{P_{i,t}}-1
$$

这里的价格定义必须与信号可用时间和实际交易执行时点一致；实际研究中还要正确处理分红、拆股等公司行为。

计算每日横截面 RankIC：

$$
RankIC_t=
\operatorname{Spearman}
(F_{i,t}^{risk},r_{i,t}^{(5)})
$$

然后计算：

$$
\overline{RankIC}=
\frac{1}{T}\sum_{t=1}^{T}RankIC_t
$$

以及：

$$
ICIR=
\frac{\operatorname{Mean}(RankIC)}{\operatorname{Std}(RankIC)}
$$

同时进行分组回测、滚动样本外验证、行业和市值暴露分析、交易成本分析，以及与已有财务因子的增量价值比较。

因为 5 日收益标签可能存在重叠，统计显著性和训练验证划分也需要考虑时间相关性及标签窗口重叠问题。

此外，如果使用一个在历史研究时点之后才训练完成的 Embedding 模型，也应考虑模型可能包含未来信息的问题，不能直接把这种实验等同于严格的历史可交易回测。

#### 第五步：得出研究结论

只有当候选特征在严格的样本外验证中表现出稳定、可解释的预测能力，并且考虑交易成本后仍有实际价值，才有资格进一步作为量化策略的候选因子。

Embedding 只是提供了一种将文本转换为数值特征的方法。

它解决了文本可计算的问题，却没有自动解决股票收益可预测的问题。

---

## 十二、今日总结

### 12.1 今日最重要的五个知识点

| 知识点 | 核心结论 |
|--------|----------|
| Embedding | 将离散文本映射到连续向量空间 |
| Sentence Embedding | 将不同长度文本转换为固定维度向量 |
| Contrastive Learning | 通过正负样本训练语义空间 |
| Cosine Similarity | 通过向量方向衡量相似程度 |
| L2 Normalization | 归一化后内积等于余弦相似度 |

### 12.2 今日完成的工程能力

按照今天的代码，我们的 `quant_ml` 将新增以下能力：

| 工程能力 | 实现模块 |
|----------|----------|
| 本地中文 Embedding 模型加载 | encoder.py |
| 单条与批量文本向量化 | encoder.py |
| Query 与 Document 独立编码 | encoder.py |
| 向量归一化 | similarity.py |
| 批量余弦相似度计算 | similarity.py |
| 金融文本相似度排序 | similarity.py |
| 金融文档元数据管理 | financial_corpus.py |
| 历史信息可得时间过滤 | financial_corpus.py |
| 向量与元数据持久化 | financial_corpus.py |
| 离线单元测试 | test_embedding.py |

今天的工程设计选择了独立本地 BGE 模型、CPU 默认推理、模拟金融数据和 NumPy 基础检索。这些选择是为了避免修改现有稳定模块，并为明天的 FAISS 留出清晰的接口。

我尚未检查你当前工程中是否已经存在同名 Embedding 模块，也没有实际运行你的本地 BGE 模型，因此真实模型下载、依赖兼容性、测试结果和检索质量仍需要你在本地验证。

### 12.3 今日最重要的一句话

> Embedding 的本质，是将人类语言中的语义关系映射为数学空间中的几何关系，让原本无法直接计算的知识，变成可以度量、比较、检索和学习的数值向量。

---

## 十三、下一课预告

**Day43：Vector Database（向量数据库）**

今天我们已经解决了如何将金融文本转换为向量的问题。

但是，如果未来我们的金融知识库拥有 100 万条新闻和公告，每次用户提出问题，都要将查询向量与 100 万个向量逐一计算相似度，效率就会成为问题。

明天我们将严格按照原定课程表学习：

| 知识点 | 内容 |
|--------|------|
| Vector Database | 向量数据库的基本原理 |
| Exact Search | 精确最近邻搜索 |
| ANN | 近似最近邻搜索 |
| FAISS | 本地高性能向量检索 |
| IndexFlatIP | 基于内积的精确索引 |
| IndexFlatL2 | 基于欧氏距离的精确索引 |
| IVF | 倒排文件索引原理 |
| HNSW | 分层近邻图原理 |
| Metadata Filter | 股票代码、文档类型、时间过滤 |
| Persistence | 向量索引的保存与加载 |

明天的工程将直接复用今天生成的：

```text
data/embeddings/day42/embeddings.npy
data/embeddings/day42/documents.jsonl
data/embeddings/day42/manifest.json
```

在此基础上，构建 `quant_ml` 的第一个本地金融文本向量数据库。

今天我们让金融文本变得可计算，明天我们将让这些金融知识变得可高效检索。
