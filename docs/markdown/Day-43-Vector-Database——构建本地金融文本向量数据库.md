# AI Quant Engineer · Day43

# Vector Database：构建本地金融文本向量数据库

## 第三阶段：LLM 应用开发与金融研究助手（Day36–Day50）

**43 / 80 天 · 第三阶段：Day 36–50 · LLM 应用开发**

昨天，我们通过 Embedding 解决了一个非常重要的问题：如何将金融新闻、上市公司公告等非结构化文本转换为可以进行数学计算的向量。

但是，能够生成向量，并不意味着已经拥有一个真正可用的金融知识库。

假设未来我们的 `quant_ml` 工程积累了十年的上市公司公告、财报、金融新闻和行业研究报告，共计数百万条文本。

当我们提出一个问题：

> 最近有哪些新能源汽车产业链企业出现经营现金流恶化、债务违约或盈利能力下降的情况？

系统如何从数百万条金融文档中，快速找到最相关的几十条信息，同时保证股票代码、文档类型和历史时间范围都符合要求？

这就是今天要解决的问题。

---

## 一、今日课程概览

| 项目 | 内容 |
|------|------|
| 课程名称 | Vector Database（向量数据库） |
| 核心理论 | 向量索引、最近邻搜索、近似最近邻搜索 |
| 数学知识 | Top-K、内积搜索、距离度量、空间划分 |
| 核心算法 | Flat、IVF、HNSW、PQ |
| 工程框架 | FAISS + NumPy |
| Embedding 模型 | 复用 Day42 的 BGE-small-zh-v1.5 |
| 工程实践 | 构建本地金融文本向量数据库 |
| 预计学习时间 | 60～90 分钟 |
| 最终工程产物 | 支持索引构建、保存、加载、语义检索和元数据过滤的向量数据库模块 |

### 1.1 今日学习目标

完成今天的课程后，你应该能够：

1. 理解向量数据库与传统数据库的区别。
2. 理解精确最近邻搜索与近似最近邻搜索。
3. 掌握 FAISS 的基本架构和使用方法。
4. 理解 IndexFlatIP、IndexFlatL2 的数学原理。
5. 理解 IVF、HNSW、PQ 为什么能够提高检索效率。
6. 将 Day42 的金融文本向量导入 FAISS。
7. 实现股票代码、文档类型、信息可得时间过滤。
8. 实现向量索引的持久化与重新加载。
9. 理解向量检索的性能与准确率之间的权衡。
10. 为 Day44 的 RAG 金融问答系统提供检索接口。

### 1.2 与 Day42 的联系

昨天我们设计了以下工程模块：

```text
src/llm/embedding/
├── __init__.py
├── encoder.py
├── similarity.py
└── financial_corpus.py
```

并设计了三个持久化数据文件：

```text
data/embeddings/day42/
├── embeddings.npy
├── documents.jsonl
└── manifest.json
```

它们分别保存：

| 文件 | 内容 |
|------|------|
| embeddings.npy | 金融文本向量矩阵 |
| documents.jsonl | 文档正文与金融元数据 |
| manifest.json | 模型名称、维度、归一化配置、文件哈希等 |

今天我们直接复用这些模块和数据格式，不重新实现 Embedding 模型，也不修改已经正常工作的代码。

我目前尚未收到你 Day42 的本地运行结果，因此不能确认上述文件已经成功生成。如果还没有生成，今天的单元测试仍然可以独立执行，但真实金融文本索引实验需要先完成 Day42。

### 1.3 在整个 LLM 技术体系中的位置

```text
金融新闻 / 公告 / 财报
          │
          ▼
Day42：Embedding
          │
          ▼
      文本向量
          │
          ▼
Day43：Vector Database  ← 今天
          │
          ▼
     相关金融文档
          │
          ▼
Day44：RAG
          │
          ▼
   LLM 金融分析与问答
          │
          ▼
Day45：检索质量优化
```

Day42 解决知识如何表示，Day43 解决知识如何存储和检索，Day44 解决知识如何参与大模型推理。

---

## 二、核心理论：什么是向量数据库？

### 2.1 从传统数据库说起

你有丰富的软件开发经验，对关系型数据库应该比较熟悉。

假设我们有一张金融公告表：

```sql
CREATE TABLE announcements (
    id INTEGER PRIMARY KEY,
    stock_code VARCHAR(20),
    title TEXT,
    content TEXT,
    published_at TIMESTAMP,
    available_at TIMESTAMP
);
```

如果想查询某只股票的公告，可以执行：

```sql
SELECT *
FROM announcements
WHERE stock_code = '600519.SH';
```

如果想查询包含“债务违约”的公告：

```sql
SELECT *
FROM announcements
WHERE content LIKE '%债务违约%';
```

这些查询都是基于明确的字段条件或者文本匹配。

但是，如果用户输入：

> 哪些企业已经难以按时偿还到期借款？

而数据库中的原文是：

> 公司因流动性不足，未能如期兑付相关债券本息。

两句话可能没有明显相同的关键词，但表达的含义高度相关。

传统字段索引不能直接解决这种语义相似性问题。

向量数据库的基本思路是：先将文本转换为向量，然后根据向量之间的距离或者相似度进行查询。

### 2.2 向量数据库的基本数据结构

一条向量数据库记录通常包含三个部分：

```text
Document ID
    +
Embedding Vector
    +
Metadata
```

例如：

```json
{
    "document_id": "DOC001",
    "embedding": [0.12, -0.35, 0.68],
    "metadata": {
        "stock_code": "DEMO001",
        "document_type": "announcement",
        "title": "年度业绩预增公告",
        "published_at": "2025-01-01T18:00:00+08:00",
        "available_at": "2025-01-01T18:05:00+08:00"
    }
}
```

实际向量通常具有几百到几千个维度，这里只使用三维向量进行示意。

向量数据库的核心能力包括：

| 能力 | 作用 |
|------|------|
| Vector Storage | 存储向量 |
| Vector Index | 构建向量索引 |
| Similarity Search | 相似度检索 |
| Metadata Filtering | 元数据过滤 |
| Persistence | 数据持久化 |
| Insert | 新增数据 |
| Update | 更新数据 |
| Delete | 删除数据 |

今天我们的工程主要实现前五项。

### 2.3 传统数据库与向量数据库的区别

| 对比维度 | 传统关系型数据库 | 向量数据库 |
|----------|------------------|------------|
| 核心数据 | 结构化字段 | 高维向量 |
| 查询方式 | SQL、条件查询 | 相似度查询 |
| 匹配方式 | 精确匹配、范围匹配 | 最近邻匹配 |
| 常见索引 | B+Tree、Hash | Flat、IVF、HNSW、PQ |
| 查询结果 | 满足条件的记录 | 最相似的 Top-K 记录 |
| 查询准确性 | 通常要求精确 | 可以接受近似结果 |
| 金融应用 | 行情、财务指标 | 新闻、公告、研报 |

两种数据库不是替代关系，而是互补关系。

未来我们的金融研究助手可以采用这样的架构：

```text
                    金融研究助手
                          │
             ┌────────────┴────────────┐
             │                         │
       结构化数据系统              文本知识系统
             │                         │
     Parquet / SQL / Python        Vector Database
             │                         │
     股价、PE、PB、ROE           公告、新闻、财报
             │                         │
             └────────────┬────────────┘
                          │
                      DeepSeek
```

---

## 三、最近邻搜索的数学原理

### 3.1 什么是 Nearest Neighbor Search？

假设我们有 $N$ 条金融文档，每条文档经过 Embedding 模型转换为 $d$ 维向量。

整个文档集合表示为：

$$
X=\left\{x_1,x_2,\ldots,x_N\right\}
$$

其中：

$$
x_i\in\mathbb{R}^{d}
$$

用户的查询文本被转换为：

$$
q\in\mathbb{R}^{d}
$$

如果我们使用余弦相似度，那么最近邻搜索就是寻找：

$$
i^*=\arg\max_{i\in\left\{1,\ldots,N\right\}} \operatorname{cos}(q,x_i)
$$

其中：

* $q$：查询向量。
* $x_i$：第 $i$ 条文档的向量。
* $N$：文档数量。
* $d$：向量维度。
* $i^*$：与查询最相似的文档索引。

这称为 1-NN，即寻找一个最近邻。

如果需要寻找最相似的 $K$ 条文档，就称为 K-NN。

### 3.2 Top-K 搜索

假设查询为：

> 哪些上市公司出现债务风险？

系统计算出以下相似度。

| 文档 | 内容 | 示意相似度 |
|------|------|------------|
| A | 公司未能偿还到期债务 | 0.92 |
| B | 公司启动债务重组 | 0.88 |
| C | 公司流动性出现困难 | 0.83 |
| D | 公司年度利润增长 | 0.51 |
| E | 公司董事长辞职 | 0.35 |

如果：

$$
K=3
$$

那么返回：

```text
A、B、C
```

数学上可以表示为：

$$
R_K(q)=\operatorname{TopK}_{x_i\in X}\left(\operatorname{sim}(q,x_i)\right)
$$

注意，Top-K 搜索只能保证返回最相似的 $K$ 条记录，并不保证这 $K$ 条记录都真正相关。

如果整个数据库没有与债务风险有关的文档，系统仍然可能返回 $K$ 条相对最相似、但实际不相关的记录。

因此实际系统通常还需要最小相似度阈值和相关性评估。

### 3.3 复习 Day42 的重要数学结论

昨天我们推导过：

$$
\cos(q,x)=\frac{q\cdot x}{\|q\|\|x\|}
$$

如果查询向量和文档向量都进行了 L2 归一化：

$$
\|q\|=\|x\|=1
$$

那么：

$$
\cos(q,x)=q\cdot x
$$

同时：

$$
\|q-x\|^2=\|q\|^2+\|x\|^2-2q\cdot x
$$

所以：

$$
\|q-x\|^2=2-2\cos(q,x)
$$

因此对于单位向量：

| 搜索目标 | 排序方向 |
|----------|----------|
| Cosine Similarity | 从大到小 |
| Inner Product | 从大到小 |
| Euclidean Distance | 从小到大 |

三者的理论排序是等价的，忽略浮点误差与并列结果。

这也是今天我们选择 FAISS 的 IndexFlatIP 实现余弦相似度检索的原因。

---

## 四、Exact Search 与 Approximate Search

### 4.1 Exact Nearest Neighbor Search

精确最近邻搜索最简单的实现方式，就是将查询向量与数据库中的所有向量逐一比较。

```python
scores = document_embeddings @ query_embedding
indices = np.argsort(-scores)[:top_k]
```

这就是昨天实现的 NumPy 相似度检索。

假设：

$$
N=1{,}000{,}000
$$

$$
d=512
$$

那么一次完整的内积扫描大约需要：

$$
N\times d
$$

即：

$$
1{,}000{,}000\times 512=512{,}000{,}000
$$

约 5.12 亿次乘加操作，不包含结果排序等额外开销。

搜索阶段的主要时间复杂度为：

$$
O(Nd)
$$

如果使用完整排序，排序部分还需要：

$$
O(N\log N)
$$

使用堆或者部分选择算法可以降低 Top-K 选择成本。

精确搜索的优点是不会因为近似索引而遗漏真正的最近邻。

缺点是数据量越大，计算成本越高。

### 4.2 向量存储成本

昨天我们使用 512 维、float32 格式的向量。

每条向量占用：

$$
512\times 4=2048\text{ Bytes}
$$

不同规模的数据存储成本如下：

| 文档数量 | 原始向量内存 |
|----------|--------------|
| 1,000 | 约 1.95 MiB |
| 10,000 | 约 19.53 MiB |
| 100,000 | 约 195.31 MiB |
| 1,000,000 | 约 1.91 GiB |
| 10,000,000 | 约 19.07 GiB |

这还没有包含文档正文、索引结构、元数据和模型权重。

当金融知识库达到百万甚至千万级时，就需要更加高效的搜索方法。

### 4.3 Approximate Nearest Neighbor Search

ANN，即近似最近邻搜索。

它的核心思想是：

不必每次都扫描全部向量，只需要搜索最有可能包含相关结果的部分向量。

例如，数据库中有 100 万条文档。

精确搜索：

```text
100万条向量
     │
全部计算相似度
     │
返回 Top-K
```

近似搜索：

```text
100万条向量
     │
通过索引缩小候选范围
     │
搜索部分候选向量
     │
返回近似 Top-K
```

ANN 的代价是可能遗漏真正的最近邻。

因此需要在以下目标之间进行权衡：

* 查询延迟；
* 检索召回率；
* 内存占用；
* 索引构建时间；
* 数据更新成本。

这是向量数据库工程设计的核心问题。

### 4.4 Recall@K

如何衡量近似搜索的准确程度？

首先使用精确搜索获得真实 Top-K：

$$
G_K(q)
$$

再使用 ANN 获得近似 Top-K：

$$
A_K(q)
$$

定义：

$$
Recall@K=\frac{|G_K(q)\cap A_K(q)|}{K}
$$

假设精确搜索返回：

```text
[1, 5, 8, 12, 20]
```

ANN 返回：

```text
[1, 5, 8, 13, 25]
```

两者共有 3 条记录。

所以：

$$
Recall@5=\frac{3}{5}=0.6
$$

即 60%。

这里需要区分两个概念：

| 指标 | 衡量内容 |
|------|----------|
| ANN Recall@K | 近似索引是否找到了精确最近邻 |
| 业务检索 Recall@K | 是否找到了人工标注的相关金融文档 |

即使 ANN Recall@K 达到 100%，也不能保证金融问答检索质量达到 100%。

因为 Embedding 模型本身也可能无法准确表达用户需要的语义。

---

## 五、FAISS 核心原理

### 5.1 什么是 FAISS？

FAISS 全称：

```text
Facebook AI Similarity Search
```

它是一个主要使用 C++ 实现的高性能向量相似度搜索库，并提供 Python 接口。

对于 C++ 开发者，可以将它理解为一个专门针对高维向量搜索优化的底层算法库。

官方项目：FAISS GitHub。

FAISS 支持多种索引结构、批量搜索、向量聚类、向量压缩以及索引持久化。

不过需要注意：

> FAISS 本身是向量搜索库，而不是一个具备完整数据库事务、权限管理、元数据管理和网络服务能力的向量数据库。

今天我们会通过：

```text
FAISS + Python + JSONL + NumPy
```

构建自己的轻量级本地向量数据库。

### 5.2 常见向量数据库方案

| 技术 | 定位 | 适合场景 |
|------|------|----------|
| FAISS | 向量搜索算法库 | 本地研究、算法开发 |
| Chroma | 向量数据库 | 本地 RAG 应用 |
| Qdrant | 向量数据库服务 | 元数据过滤、服务化检索 |
| Milvus | 分布式向量数据库 | 大规模向量检索 |
| pgvector | PostgreSQL 扩展 | 关系型数据与向量统一管理 |
| LanceDB | 向量数据存储与检索 | 本地及多模态数据应用 |

今天选择 FAISS，主要是因为我们正在学习底层原理，而不是简单地调用一个封装好的数据库接口。

---

## 六、FAISS 的四种核心索引算法

### 6.1 IndexFlatIP

IP 是 Inner Product，即内积。

搜索目标：

$$
\arg\max_i(q\cdot x_i)
$$

基本使用方法：

```python
index = faiss.IndexFlatIP(512)
index.add(document_vectors)
scores, indices = index.search(
    query_vectors,
    5,
)
```

其中：

```text
document_vectors.shape = (N, 512)

query_vectors.shape = (Q, 512)

scores.shape = (Q, 5)

indices.shape = (Q, 5)
```

IndexFlatIP 不需要训练索引。

它对所有向量进行精确内积搜索，并通过底层优化提高计算效率。

如果向量已经归一化，返回的内积分数就等于余弦相似度。

今天的核心工程使用这一索引。

### 6.2 IndexFlatL2

IndexFlatL2 使用平方欧氏距离：

$$
D^{2}(q,x)=\sum_{j=1}^{d}(q_j-x_j)^{2}
$$

注意，FAISS 的 L2 搜索通常返回的是平方欧氏距离，而不是开平方后的欧氏距离。

例如：

$$
q=[1,2]
$$

$$
x=[4,6]
$$

则：

$$
D^{2}(q,x)=9+16=25
$$

FAISS 返回 25，而不是 5。

对于归一化向量，可以通过：

$$
\cos(q,x)=1-\frac{D^{2}(q,x)}{2}
$$

将平方欧氏距离转换为余弦相似度。

### 6.3 IVF：Inverted File Index

IVF，即倒排文件索引。

这是今天最重要的近似搜索算法之一。

#### 第一阶段：聚类

假设我们有 100 万条金融文档向量。

通过 K-Means 将这些向量划分为多个聚类。

例如：

$$
nlist=1000
$$

K-Means 的优化目标为：

$$
\min_{c_1,\ldots,c_K}\sum_{i=1}^{N}\min_{j\in\left\{1,\ldots,K\right\}}\|x_i-c_j\|^{2}
$$

其中：

* $x_i$：第 $i$ 个文档向量。
* $c_j$：第 $j$ 个聚类中心。
* $K$：聚类数量，对应 IVF 中的 nlist。
* $N$：训练样本数量。

训练完成后，每个向量被分配到相应的聚类列表中。

```text
全部金融文档向量
        │
      聚类训练
        │
 ┌──────┼──────┬──────┐
 │      │      │      │
List0  List1  List2  List3 ...
```

这里的聚类编号并不自动代表业绩、债务或者回购等金融主题。

它只是向量空间的数学划分。

#### 第二阶段：查询

当用户输入一个查询向量 $q$ 时，系统先寻找最接近 $q$ 的若干个聚类中心。

假设：

```text
nlist = 1000
nprobe = 10
```

系统只搜索最相关的 10 个聚类列表。

如果向量均匀分布，每个列表平均包含：

$$
\frac{1{,}000{,}000}{1000}=1000
$$

条向量。

那么候选向量数量大约为：

$$
10\times 1000=10{,}000
$$

相对于扫描 100 万条向量，候选范围减少到约 1%。

这只是均匀分布假设下的估算，实际聚类大小和搜索成本会有所不同。

#### IVF 的两个重要参数

| 参数 | 含义 |
|------|------|
| nlist | 聚类中心和倒排列表数量 |
| nprobe | 查询时搜索多少个列表 |

nprobe 越小，查询通常越快，但可能遗漏相关向量。

nprobe 越大，召回率通常越高，但计算成本也越高。

当 IndexIVFFlat 搜索所有列表时，其候选扫描会退化为全量搜索。

#### FAISS 使用方式

```python
quantizer = faiss.IndexFlatIP(dimension)
index = faiss.IndexIVFFlat(
    quantizer,
    dimension,
    nlist,
    faiss.METRIC_INNER_PRODUCT,
)
index.train(training_vectors)
index.add(document_vectors)
index.nprobe = 10
```

这里有一个与 Flat 索引非常重要的区别：

```python
index.train(training_vectors)
```

IVF 必须先训练聚类中心，再添加向量。

训练样本需要足够多且具有代表性。不能只因为系统有 8 条金融公告，就创建一个包含 1000 个聚类中心的 IVF 索引。

### 6.4 HNSW：Hierarchical Navigable Small World

HNSW 是一种基于分层近邻图的搜索算法。

它与 IVF 的思想不同。

IVF 通过聚类缩小搜索范围，而 HNSW 通过图结构在向量空间中进行导航。

可以将其理解为一个多层交通网络。

```text
Layer 2：     A ─────────────── H
              │                 │
Layer 1：     A ─── C ─── F ─── H
              │     │     │     │
Layer 0：     A─B─C─D─E─F─G─H─I─J
```

高层节点较少，连接跨度较大。

底层节点较多，连接更加密集。

#### 搜索过程

第一步，从高层入口节点开始。

第二步，寻找距离查询向量更近的邻居节点。

第三步，在高层无法继续改善时，进入下一层。

第四步，在底层扩大候选搜索范围。

第五步，返回最相似的 $K$ 个节点。

这种方式不需要从头扫描所有向量。

#### HNSW 的重要参数

| 参数 | 含义 | 增大后的典型影响 |
|------|------|------------------|
| M | 图连接数量参数 | 内存增加，搜索质量可能提高 |
| efConstruction | 构建图时的候选搜索范围 | 构建更慢，图质量可能提高 |
| efSearch | 查询时的候选搜索范围 | 查询更慢，召回率可能提高 |

HNSW 在很多实际数据集上能够实现很好的搜索速度与召回率平衡。

但它的实际性能依赖数据分布、图结构和参数配置，不能简单保证所有情况下都是严格的 $O(\log N)$。

FAISS 使用方式：

```python
index = faiss.IndexHNSWFlat(
    dimension,
    32,
    faiss.METRIC_INNER_PRODUCT,
)
index.hnsw.efConstruction = 100
index.hnsw.efSearch = 64
index.add(document_vectors)
```

HNSWFlat 不需要像 IVF 一样先进行 K-Means 训练，但需要在添加向量时构建近邻图。

### 6.5 PQ：Product Quantization

PQ，即乘积量化。

它主要解决向量存储空间过大的问题。

假设我们有一个 512 维向量：

$$
x\in\mathbb{R}^{512}
$$

将其划分为 64 个子向量：

$$
x=(x^{(1)},x^{(2)},\ldots,x^{(64)})
$$

每个子向量维度为：

$$
\frac{512}{64}=8
$$

然后对每组 8 维子向量独立进行聚类。

假设每组有 256 个聚类中心。

因为：

$$
256=2^{8}
$$

所以每个子向量只需要一个 8 位整数，即 1 字节，记录它最接近的聚类中心编号。

原始向量占用：

$$
512\times 4=2048\text{ Bytes}
$$

压缩后：

$$
64\times 1=64\text{ Bytes}
$$

理论上的单条向量编码压缩比例为：

$$
\frac{2048}{64}=32
$$

即 32 倍，不包含码本、ID、索引和其他开销。

| 存储方式 | 100 万条 512 维向量 |
|----------|---------------------|
| float32 原始向量 | 约 1.91 GiB |
| PQ 编码，64 字节/条 | 约 61.04 MiB |

PQ 的代价是压缩后的向量不再能够完全保留原始信息。

因此搜索结果可能产生误差。

实际大型向量系统中经常组合使用：

```text
IVF + PQ
```

IVF 负责缩小搜索范围，PQ 负责降低向量存储和距离计算成本。

### 6.6 四种索引的综合对比

| 索引 | 是否精确 | 是否需要训练 | 内存特点 | 主要用途 |
|------|----------|--------------|----------|----------|
| IndexFlatIP | 是 | 否 | 保存原始向量 | 精确余弦检索 |
| IndexFlatL2 | 是 | 否 | 保存原始向量 | 精确距离检索 |
| IndexIVFFlat | 通常近似 | 是 | 原始向量与倒排结构 | 大规模候选搜索 |
| IndexHNSWFlat | 近似 | 否 | 原始向量与图结构 | 高性能近邻搜索 |
| IndexIVFPQ | 近似 | 是 | 向量压缩 | 大规模低内存检索 |

今天我们先实现 IndexFlatIP。

原因不是它最先进，而是我们目前只有少量模拟金融文档，需要先建立一个正确、可验证的精确检索基准。

未来才能客观评估近似索引是否真正带来了性能收益。

---

## 八、今日工程实践

### 8.1 工程目标

今天为 `quant_ml` 新增一个可复用的本地金融向量数据库。

支持以下接口：

```python
store = FinancialVectorStore.from_embedding_corpus(
    corpus_dir
)

store.save(index_dir)

store = FinancialVectorStore.load(index_dir)

results = store.search(
    query_vector,
    top_k=5,
    filters=SearchFilters(
        stock_codes=("DEMO001",),
        document_types=("announcement",),
        as_of=research_time,
    ),
)
```

明天的 RAG 系统可以直接复用这些接口。

### 8.2 工程目录结构

今天新增五个核心 Python 文件。

```text
quant_ml/
├── src/
│   └── llm/
│       ├── embedding/                 # Day42已有设计
│       │   ├── __init__.py
│       │   ├── encoder.py
│       │   ├── similarity.py
│       │   └── financial_corpus.py
│       │
│       └── vector_store/              # Day43新增
│           ├── __init__.py
│           ├── models.py
│           └── faiss_store.py
│
├── scripts/
│   ├── run_embedding_demo.py          # Day42
│   └── run_vector_store_demo.py       # Day43新增
│
├── tests/
│   ├── test_embedding.py              # Day42
│   └── test_vector_store.py           # Day43新增
│
└── data/
    ├── embeddings/
    │   └── day42/
    │       ├── embeddings.npy
    │       ├── documents.jsonl
    │       └── manifest.json
    │
    └── vector_store/
        └── day43/                     # 自动生成
            ├── index.faiss
            ├── embeddings.npy
            ├── documents.jsonl
            └── manifest.json
```

今天不修改任何 Day42 文件。

如果新增路径已经存在同名文件，请先不要直接覆盖。

### 8.3 安装依赖

进入工程：

```bash
cd /Users/dev/Work/AI/projects/quant_ml
```

如果昨天使用了独立的 Embedding 环境：

```bash
source .venv-embedding/bin/activate
```

安装 FAISS：

```bash
python -m pip install faiss-cpu
```

如果使用 `uv` 管理环境：

```bash
uv pip install faiss-cpu
```

验证：

```bash
python -c "import faiss; print(faiss.__version__)"
python -c "import numpy; print(numpy.__version__)"
```

考虑到你的原始量化工程使用过 Python 3.14，如果遇到 FAISS 二进制包兼容性问题，优先使用昨天建立的 Python 3.12 环境，不要为了今天的课程破坏已有量化环境。

今天使用 CPU 版本 FAISS。

Apple Silicon 的 MPS 可以用于部分 PyTorch 模型推理，但不能因此认为 FAISS 的 CUDA GPU 接口也能在 Mac 上使用。

创建目录：

```bash
mkdir -p src/llm/vector_store
```

---

## 九、完整工程代码

### 文件一：`src/llm/vector_store/__init__.py`

```python
"""Local financial vector store."""

from .models import (
    SearchFilters,
    SearchResult,
    VectorDocument,
)

from .faiss_store import (
    FinancialVectorStore,
    VectorStoreError,
)

__all__ = [
    "SearchFilters",
    "SearchResult",
    "VectorDocument",
    "FinancialVectorStore",
    "VectorStoreError",
]
```

### 文件二：`src/llm/vector_store/models.py`

负责金融文档、过滤条件和检索结果的数据结构。

```python
"""Data models for financial vector search."""

from __future__ import annotations

import hashlib
import math

from dataclasses import dataclass
from datetime import datetime
from typing import Any


def parse_timestamp(value: str) -> datetime:
    """Parse an ISO timestamp with timezone information."""

    if not isinstance(value, str):
        raise TypeError("Timestamp must be a string")

    result = datetime.fromisoformat(value)

    if (
        result.tzinfo is None
        or result.utcoffset() is None
    ):
        raise ValueError(
            "Timestamp must contain timezone information"
        )

    return result


@dataclass(frozen=True)
class VectorDocument:
    """Document metadata aligned with a vector row."""

    embedding_index: int
    document_id: str
    stock_code: str
    title: str
    content: str
    document_type: str
    published_at: str
    available_at: str
    source: str
    content_hash: str

    def __post_init__(self) -> None:

        if (
            type(self.embedding_index) is not int
            or self.embedding_index < 0
        ):
            raise ValueError(
                "embedding_index must be a non-negative integer"
            )

        fields = {
            "document_id": self.document_id,
            "stock_code": self.stock_code,
            "title": self.title,
            "content": self.content,
            "document_type": self.document_type,
            "source": self.source,
            "content_hash": self.content_hash,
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

        published = parse_timestamp(
            self.published_at
        )

        available = parse_timestamp(
            self.available_at
        )

        if available < published:
            raise ValueError(
                "available_at cannot be earlier "
                "than published_at"
            )

        expected_hash = hashlib.sha256(
            self.text.encode("utf-8")
        ).hexdigest()

        if self.content_hash != expected_hash:
            raise ValueError(
                f"Content hash mismatch: "
                f"{self.document_id}"
            )

    @property
    def text(self) -> str:

        return (
            f"标题：{self.title}\n"
            f"正文：{self.content}"
        )

    @property
    def available_datetime(self) -> datetime:

        return parse_timestamp(
            self.available_at
        )

    @classmethod
    def from_dict(
        cls,
        record: dict[str, Any],
    ) -> VectorDocument:

        return cls(**record)


@dataclass(frozen=True)
class SearchFilters:
    """Metadata filters applied before vector search."""

    stock_codes: tuple[str, ...] | None = None

    document_types: tuple[str, ...] | None = None

    available_from: datetime | None = None

    as_of: datetime | None = None

    def __post_init__(self) -> None:

        for name, values in (
            ("stock_codes", self.stock_codes),
            ("document_types", self.document_types),
        ):

            if values is None:
                continue

            if not isinstance(values, tuple):
                raise TypeError(
                    f"{name} must be a tuple"
                )

            for value in values:

                if (
                    not isinstance(value, str)
                    or not value.strip()
                ):
                    raise ValueError(
                        f"Invalid value in {name}"
                    )

        for name, value in (
            ("available_from", self.available_from),
            ("as_of", self.as_of),
        ):

            if value is None:
                continue

            if not isinstance(value, datetime):
                raise TypeError(
                    f"{name} must be a datetime"
                )

            if (
                value.tzinfo is None
                or value.utcoffset() is None
            ):
                raise ValueError(
                    f"{name} must contain timezone information"
                )

        if (
            self.available_from is not None
            and self.as_of is not None
            and self.available_from > self.as_of
        ):
            raise ValueError(
                "available_from cannot be later than as_of"
            )

    @property
    def is_active(self) -> bool:

        return any(
            value is not None
            for value in (
                self.stock_codes,
                self.document_types,
                self.available_from,
                self.as_of,
            )
        )

    def matches(
        self,
        document: VectorDocument,
    ) -> bool:

        if (
            self.stock_codes is not None
            and document.stock_code
            not in self.stock_codes
        ):
            return False

        if (
            self.document_types is not None
            and document.document_type
            not in self.document_types
        ):
            return False

        available = document.available_datetime

        if (
            self.available_from is not None
            and available < self.available_from
        ):
            return False

        if (
            self.as_of is not None
            and available > self.as_of
        ):
            return False

        return True


@dataclass(frozen=True)
class SearchResult:
    """A ranked financial document."""

    rank: int
    score: float
    document: VectorDocument

    def __post_init__(self) -> None:

        if self.rank <= 0:
            raise ValueError(
                "rank must be positive"
            )

        if not math.isfinite(self.score):
            raise ValueError(
                "score must be finite"
            )

        if not -1.0 <= self.score <= 1.0:
            raise ValueError(
                "score must be between -1 and 1"
            )
```

### 文件三：`src/llm/vector_store/faiss_store.py`

这是今天最核心的工程文件。

负责：

* 读取 Day42 向量数据；
* 验证文件完整性；
* 构建 FAISS 索引；
* 执行向量搜索；
* 执行元数据过滤；
* 保存与加载向量数据库；
* 验证 Embedding 模型兼容性。

```python
"""FAISS-based local financial vector store."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import faiss
import numpy as np

from .models import (
    SearchFilters,
    SearchResult,
    VectorDocument,
)


class VectorStoreError(RuntimeError):
    """Base exception for vector store operations."""


def sha256_file(path: Path) -> str:
    """Calculate a file checksum without loading it all."""

    digest = hashlib.sha256()

    with path.open("rb") as file:

        while True:

            block = file.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def verify_file(
    path: Path,
    expected_hash: str,
) -> None:

    if not path.is_file():
        raise VectorStoreError(
            f"Missing file: {path}"
        )

    actual_hash = sha256_file(path)

    if actual_hash != expected_hash:
        raise VectorStoreError(
            f"File checksum mismatch: {path}"
        )


def read_json(path: Path) -> dict[str, Any]:

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        result = json.load(file)

    if not isinstance(result, dict):
        raise VectorStoreError(
            f"Expected JSON object: {path}"
        )

    return result


def read_documents(
    path: Path,
) -> list[VectorDocument]:

    documents: list[VectorDocument] = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1,
        ):

            if not line.strip():
                raise VectorStoreError(
                    f"Empty document line: {line_number}"
                )

            try:

                record = json.loads(line)

                if not isinstance(record, dict):
                    raise ValueError(
                        "Expected document object"
                    )

                document = VectorDocument.from_dict(
                    record
                )

            except (
                ValueError,
                TypeError,
                KeyError,
            ) as exc:

                raise VectorStoreError(
                    f"Invalid document at line "
                    f"{line_number}"
                ) from exc

            documents.append(document)

    return documents


def normalize_matrix(
    vectors: np.ndarray,
) -> np.ndarray:
    """Return finite contiguous float32 unit vectors."""

    matrix = np.asarray(
        vectors,
        dtype=np.float32,
    )

    if matrix.ndim != 2:
        raise ValueError(
            "Expected a 2D vector matrix"
        )

    if matrix.shape[1] == 0:
        raise ValueError(
            "Vector dimension cannot be zero"
        )

    if not np.all(np.isfinite(matrix)):
        raise ValueError(
            "Vectors contain NaN or Inf"
        )

    # Use float64 for norm calculation.
    norms = np.linalg.norm(
        matrix.astype(np.float64),
        axis=1,
        keepdims=True,
    )

    if np.any(norms <= 1e-12):
        raise ValueError(
            "Cannot normalize zero vectors"
        )

    normalized = matrix / norms

    return np.ascontiguousarray(
        normalized,
        dtype=np.float32,
    )


class FinancialVectorStore:
    """Exact cosine search with metadata pre-filtering."""

    SCHEMA_VERSION = 1

    INDEX_TYPE = "IndexFlatIP"

    def __init__(
        self,
        embeddings: np.ndarray,
        documents: Sequence[VectorDocument],
        *,
        model_name: str,
        max_seq_length: int,
        query_prefix: str,
    ) -> None:

        if (
            not isinstance(model_name, str)
            or not model_name.strip()
        ):
            raise ValueError(
                "model_name cannot be empty"
            )

        if (
            type(max_seq_length) is not int
            or max_seq_length <= 0
        ):
            raise ValueError(
                "max_seq_length must be positive"
            )

        if not isinstance(query_prefix, str):
            raise TypeError(
                "query_prefix must be a string"
            )

        vectors = normalize_matrix(
            embeddings
        )

        if len(vectors) == 0:
            raise ValueError(
                "Cannot build an empty vector store"
            )

        if len(vectors) != len(documents):
            raise ValueError(
                "Vector count and document count differ"
            )

        document_ids: set[str] = set()

        for index, document in enumerate(
            documents
        ):

            if not isinstance(
                document,
                VectorDocument,
            ):
                raise TypeError(
                    "Invalid document type"
                )

            if document.embedding_index != index:
                raise ValueError(
                    "Document index does not match "
                    f"vector row: {index}"
                )

            if document.document_id in document_ids:
                raise ValueError(
                    "Duplicate document ID: "
                    f"{document.document_id}"
                )

            document_ids.add(
                document.document_id
            )

        self._vectors = vectors

        self._documents = tuple(documents)

        self._model_name = model_name

        self._max_seq_length = max_seq_length

        self._query_prefix = query_prefix

        self._index = faiss.IndexFlatIP(
            self.dimension
        )

        self._index.add(
            self._vectors
        )

        if self._index.ntotal != len(
            self._documents
        ):
            raise VectorStoreError(
                "FAISS index count mismatch"
            )

    @property
    def dimension(self) -> int:

        return int(
            self._vectors.shape[1]
        )

    @property
    def size(self) -> int:

        return len(self._documents)

    @property
    def model_name(self) -> str:

        return self._model_name

    @property
    def max_seq_length(self) -> int:

        return self._max_seq_length

    @property
    def query_prefix(self) -> str:

        return self._query_prefix

    @property
    def documents(
        self,
    ) -> tuple[VectorDocument, ...]:

        return self._documents

    def validate_encoder(
        self,
        *,
        model_name: str,
        dimension: int,
        max_seq_length: int,
        query_prefix: str,
    ) -> None:
        """Reject incompatible query encoders."""

        expected = (
            self.model_name,
            self.dimension,
            self.max_seq_length,
            self.query_prefix,
        )

        actual = (
            model_name,
            dimension,
            max_seq_length,
            query_prefix,
        )

        if expected != actual:
            raise VectorStoreError(
                "Embedding encoder is incompatible "
                "with the vector store. "
                f"Expected {expected!r}, "
                f"received {actual!r}"
            )

    @classmethod
    def from_embedding_corpus(
        cls,
        corpus_dir: Path,
    ) -> FinancialVectorStore:
        """Import the Day42 embedding corpus."""

        corpus_dir = Path(corpus_dir)

        try:

            manifest = read_json(
                corpus_dir / "manifest.json"
            )

            if manifest["schema_version"] != 1:
                raise VectorStoreError(
                    "Unsupported corpus schema"
                )

            if (
                manifest["embedding_file"]
                != "embeddings.npy"
                or manifest["document_file"]
                != "documents.jsonl"
            ):
                raise VectorStoreError(
                    "Unexpected corpus filenames"
                )

            vector_path = (
                corpus_dir / "embeddings.npy"
            )

            document_path = (
                corpus_dir / "documents.jsonl"
            )

            verify_file(
                vector_path,
                manifest["embedding_sha256"],
            )

            verify_file(
                document_path,
                manifest["document_sha256"],
            )

            vectors = np.load(
                vector_path,
                allow_pickle=False,
            )

            documents = read_documents(
                document_path
            )

            expected_shape = (
                manifest["document_count"],
                manifest["dimension"],
            )

            if vectors.shape != expected_shape:
                raise VectorStoreError(
                    "Corpus vector shape mismatch"
                )

            if len(documents) != expected_shape[0]:
                raise VectorStoreError(
                    "Corpus document count mismatch"
                )

            if (
                str(vectors.dtype)
                != manifest["dtype"]
            ):
                raise VectorStoreError(
                    "Corpus vector dtype mismatch"
                )

            if manifest["normalized"] is True:

                norms = np.linalg.norm(
                    vectors.astype(np.float64),
                    axis=1,
                )

                if not np.allclose(
                    norms,
                    1.0,
                    atol=1e-4,
                ):
                    raise VectorStoreError(
                        "Corpus claims normalized vectors "
                        "but vector norms are invalid"
                    )

            return cls(
                embeddings=vectors,
                documents=documents,
                model_name=manifest["model_name"],
                max_seq_length=manifest[
                    "max_seq_length"
                ],
                query_prefix=manifest[
                    "query_prefix"
                ],
            )

        except VectorStoreError:
            raise

        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            RuntimeError,
        ) as exc:

            raise VectorStoreError(
                f"Failed to load embedding corpus: "
                f"{corpus_dir}"
            ) from exc

    def _candidate_indices(
        self,
        filters: SearchFilters | None,
    ) -> np.ndarray:

        if (
            filters is None
            or not filters.is_active
        ):
            return np.arange(
                self.size,
                dtype=np.int64,
            )

        indices = [
            index
            for index, document
            in enumerate(self._documents)
            if filters.matches(document)
        ]

        return np.asarray(
            indices,
            dtype=np.int64,
        )

    def search(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = 5,
        filters: SearchFilters | None = None,
        min_score: float | None = None,
    ) -> list[SearchResult]:
        """Search the eligible document universe."""

        if (
            type(top_k) is not int
            or top_k <= 0
        ):
            raise ValueError(
                "top_k must be a positive integer"
            )

        if min_score is not None:

            if (
                not math.isfinite(min_score)
                or not -1.0 <= min_score <= 1.0
            ):
                raise ValueError(
                    "min_score must be between -1 and 1"
                )

        query = np.asarray(
            query_vector,
            dtype=np.float32,
        )

        if query.shape != (self.dimension,):
            raise ValueError(
                "Query vector dimension mismatch: "
                f"expected {(self.dimension,)}, "
                f"received {query.shape}"
            )

        query = normalize_matrix(
            query.reshape(1, -1)
        )

        candidates = self._candidate_indices(
            filters
        )

        if len(candidates) == 0:
            return []

        k = min(
            top_k,
            len(candidates),
        )

        if len(candidates) == self.size:

            index = self._index

        else:

            # Exact search over the filtered universe.
            filtered_vectors = np.ascontiguousarray(
                self._vectors[candidates],
                dtype=np.float32,
            )

            index = faiss.IndexFlatIP(
                self.dimension
            )

            index.add(
                filtered_vectors
            )

        scores, local_indices = index.search(
            query,
            k,
        )

        results: list[SearchResult] = []

        for score, local_index in zip(
            scores[0],
            local_indices[0],
        ):

            local_index = int(local_index)

            # FAISS can use -1 for missing results.
            if local_index < 0:
                continue

            if local_index >= len(candidates):
                raise VectorStoreError(
                    "FAISS returned invalid document index"
                )

            global_index = int(
                candidates[local_index]
            )

            similarity = float(
                np.clip(score, -1.0, 1.0)
            )

            if (
                min_score is not None
                and similarity < min_score
            ):
                continue

            results.append(
                SearchResult(
                    rank=len(results) + 1,
                    score=similarity,
                    document=self._documents[
                        global_index
                    ],
                )
            )

        return results

    def save(
        self,
        output_dir: Path,
    ) -> Path:
        """Save a new immutable vector store snapshot."""

        output_dir = Path(output_dir)

        if output_dir.exists():
            raise FileExistsError(
                f"Output directory already exists: "
                f"{output_dir}. "
                "Use a new snapshot directory."
            )

        output_dir.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        staging_dir = Path(
            tempfile.mkdtemp(
                prefix=".vector_store_",
                dir=output_dir.parent,
            )
        )

        try:

            index_path = (
                staging_dir / "index.faiss"
            )

            vector_path = (
                staging_dir / "embeddings.npy"
            )

            document_path = (
                staging_dir / "documents.jsonl"
            )

            manifest_path = (
                staging_dir / "manifest.json"
            )

            faiss.write_index(
                self._index,
                str(index_path),
            )

            np.save(
                vector_path,
                self._vectors,
                allow_pickle=False,
            )

            with document_path.open(
                "w",
                encoding="utf-8",
            ) as file:

                for document in self._documents:

                    file.write(
                        json.dumps(
                            asdict(document),
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

            manifest = {
                "schema_version": self.SCHEMA_VERSION,
                "index_type": self.INDEX_TYPE,
                "metric": "cosine_via_inner_product",
                "model_name": self.model_name,
                "dimension": self.dimension,
                "document_count": self.size,
                "dtype": "float32",
                "normalized": True,
                "max_seq_length": self.max_seq_length,
                "query_prefix": self.query_prefix,
                "faiss_version": getattr(
                    faiss,
                    "__version__",
                    "unknown",
                ),
                "created_at": datetime.now(
                    timezone.utc
                ).isoformat(),
                "files": {
                    "index.faiss": sha256_file(
                        index_path
                    ),
                    "embeddings.npy": sha256_file(
                        vector_path
                    ),
                    "documents.jsonl": sha256_file(
                        document_path
                    ),
                },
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

            if output_dir.exists():
                raise FileExistsError(
                    f"Output directory already exists: "
                    f"{output_dir}"
                )

            staging_dir.rename(
                output_dir
            )

        finally:

            if staging_dir.exists():

                shutil.rmtree(
                    staging_dir,
                    ignore_errors=True,
                )

        return (
            output_dir / "manifest.json"
        )

    @classmethod
    def load(
        cls,
        index_dir: Path,
    ) -> FinancialVectorStore:
        """Load a trusted local vector store snapshot."""

        index_dir = Path(index_dir)

        try:

            manifest = read_json(
                index_dir / "manifest.json"
            )

            if (
                manifest["schema_version"]
                != cls.SCHEMA_VERSION
            ):
                raise VectorStoreError(
                    "Unsupported vector store schema"
                )

            if (
                manifest["index_type"]
                != cls.INDEX_TYPE
            ):
                raise VectorStoreError(
                    "Unsupported FAISS index type"
                )

            if (
                manifest["metric"]
                != "cosine_via_inner_product"
                or manifest["normalized"] is not True
                or manifest["dtype"] != "float32"
            ):
                raise VectorStoreError(
                    "Invalid vector store configuration"
                )

            expected_files = {
                "index.faiss",
                "embeddings.npy",
                "documents.jsonl",
            }

            if set(manifest["files"]) != expected_files:
                raise VectorStoreError(
                    "Unexpected snapshot file list"
                )

            for filename in expected_files:

                verify_file(
                    index_dir / filename,
                    manifest["files"][filename],
                )

            vectors = np.load(
                index_dir / "embeddings.npy",
                allow_pickle=False,
            )

            expected_shape = (
                manifest["document_count"],
                manifest["dimension"],
            )

            if (
                vectors.shape != expected_shape
                or vectors.dtype != np.float32
            ):
                raise VectorStoreError(
                    "Snapshot vector format mismatch"
                )

            norms = np.linalg.norm(
                vectors.astype(np.float64),
                axis=1,
            )

            if not np.allclose(
                norms,
                1.0,
                atol=1e-4,
            ):
                raise VectorStoreError(
                    "Snapshot vectors are not normalized"
                )

            documents = read_documents(
                index_dir / "documents.jsonl"
            )

            if len(documents) != expected_shape[0]:
                raise VectorStoreError(
                    "Snapshot document count mismatch"
                )

            store = cls(
                embeddings=vectors,
                documents=documents,
                model_name=manifest["model_name"],
                max_seq_length=manifest[
                    "max_seq_length"
                ],
                query_prefix=manifest[
                    "query_prefix"
                ],
            )

            # Only deserialize locally trusted FAISS files.
            loaded_index = faiss.read_index(
                str(index_dir / "index.faiss")
            )

            if not isinstance(
                loaded_index,
                faiss.IndexFlatIP,
            ):
                raise VectorStoreError(
                    "Loaded index is not IndexFlatIP"
                )

            if loaded_index.d != store.dimension:
                raise VectorStoreError(
                    "Loaded index dimension mismatch"
                )

            if loaded_index.ntotal != store.size:
                raise VectorStoreError(
                    "Loaded index count mismatch"
                )

            if (
                loaded_index.metric_type
                != faiss.METRIC_INNER_PRODUCT
            ):
                raise VectorStoreError(
                    "Loaded index metric mismatch"
                )

            # Verify index rows still match saved vectors.
            for start in range(
                0,
                store.size,
                4096,
            ):

                count = min(
                    4096,
                    store.size - start,
                )

                reconstructed = (
                    loaded_index.reconstruct_n(
                        start,
                        count,
                    )
                )

                expected = store._vectors[
                    start:start + count
                ]

                if not np.allclose(
                    reconstructed,
                    expected,
                    atol=1e-6,
                    rtol=1e-5,
                ):
                    raise VectorStoreError(
                        "Index vectors do not match "
                        "snapshot vectors"
                    )

            store._index = loaded_index

            return store

        except VectorStoreError:
            raise

        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            RuntimeError,
        ) as exc:

            raise VectorStoreError(
                f"Failed to load vector store: "
                f"{index_dir}"
            ) from exc
```

### 文件四：`scripts/run_vector_store_demo.py`

今天的主程序。

支持两种模式：

```text
build：从 Day42 数据构建向量数据库

search：加载向量数据库并执行金融语义检索
```

```python
"""Day43: build and search a financial vector store."""

from __future__ import annotations

import argparse
import sys

from datetime import datetime
from pathlib import Path

from src.llm.embedding import (
    EmbeddingConfig,
    TextEmbedder,
)

from src.llm.vector_store import (
    FinancialVectorStore,
    SearchFilters,
)


PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]


DEFAULT_CORPUS_DIR = (
    PROJECT_ROOT
    / "data"
    / "embeddings"
    / "day42"
)


DEFAULT_INDEX_DIR = (
    PROJECT_ROOT
    / "data"
    / "vector_store"
    / "day43"
)


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="Financial vector store demo"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    build_parser = subparsers.add_parser(
        "build",
        help="Build a FAISS vector store",
    )

    build_parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=DEFAULT_CORPUS_DIR,
    )

    build_parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
    )

    search_parser = subparsers.add_parser(
        "search",
        help="Search financial documents",
    )

    search_parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
    )

    search_parser.add_argument(
        "--query",
        type=str,
        required=True,
    )

    search_parser.add_argument(
        "--top-k",
        type=int,
        default=3,
    )

    search_parser.add_argument(
        "--stock-code",
        action="append",
        default=None,
    )

    search_parser.add_argument(
        "--document-type",
        action="append",
        choices=[
            "announcement",
            "news",
            "financial_report",
            "research_report",
        ],
        default=None,
    )

    search_parser.add_argument(
        "--as-of",
        type=str,
        default=None,
    )

    search_parser.add_argument(
        "--available-from",
        type=str,
        default=None,
    )

    search_parser.add_argument(
        "--min-score",
        type=float,
        default=None,
    )

    return parser.parse_args()


def build_store(
    args: argparse.Namespace,
) -> None:

    print("=" * 65)
    print("Day43 Build Financial Vector Store")
    print("=" * 65)

    print(
        f"Corpus: {args.corpus_dir}"
    )

    store = (
        FinancialVectorStore
        .from_embedding_corpus(
            args.corpus_dir
        )
    )

    print(
        f"Model: {store.model_name}"
    )

    print(
        f"Dimension: {store.dimension}"
    )

    print(
        f"Document count: {store.size}"
    )

    print(
        f"Index type: {store.INDEX_TYPE}"
    )

    manifest_path = store.save(
        args.index_dir
    )

    print("\nVector store saved successfully")

    print(
        f"Index directory: {args.index_dir}"
    )

    print(
        f"Manifest: {manifest_path}"
    )


def search_store(
    args: argparse.Namespace,
) -> None:

    if not args.query.strip():
        raise ValueError(
            "Query cannot be empty"
        )

    if args.top_k <= 0:
        raise ValueError(
            "top-k must be positive"
        )

    filters = SearchFilters(
        stock_codes=(
            tuple(args.stock_code)
            if args.stock_code is not None
            else None
        ),
        document_types=(
            tuple(args.document_type)
            if args.document_type is not None
            else None
        ),
        available_from=(
            datetime.fromisoformat(
                args.available_from
            )
            if args.available_from
            else None
        ),
        as_of=(
            datetime.fromisoformat(
                args.as_of
            )
            if args.as_of
            else None
        ),
    )

    print("=" * 65)
    print("Day43 Financial Vector Search")
    print("=" * 65)

    store = FinancialVectorStore.load(
        args.index_dir
    )

    print(
        f"Loaded documents: {store.size}"
    )

    print(
        f"Embedding model: {store.model_name}"
    )

    env_config = EmbeddingConfig.from_env()

    # Use the model configuration stored with the index.
    # Only runtime device and batch size come from env.
    config = EmbeddingConfig(
        model_name=store.model_name,
        device=env_config.device,
        batch_size=env_config.batch_size,
        normalize=True,
        max_seq_length=store.max_seq_length,
        query_prefix=store.query_prefix,
    )

    print("\nLoading embedding model...")

    embedder = TextEmbedder(
        config
    )

    store.validate_encoder(
        model_name=config.model_name,
        dimension=embedder.dimension,
        max_seq_length=embedder.max_seq_length,
        query_prefix=config.query_prefix,
    )

    print(
        f"\nQuery: {args.query}"
    )

    print(
        f"Top-K: {args.top_k}"
    )

    print(
        f"Filters: {filters}"
    )

    if filters.as_of is None:

        print(
            "Warning: no historical as_of cutoff. "
            "Do not use this query directly "
            "for point-in-time backtesting."
        )

    query_vector = embedder.encode_query(
        args.query
    )

    results = store.search(
        query_vector,
        top_k=args.top_k,
        filters=filters,
        min_score=args.min_score,
    )

    if not results:

        print(
            "\nNo matching documents."
        )

        return

    print(
        f"\nFound {len(results)} documents."
    )

    for result in results:

        document = result.document

        print("\n" + "-" * 65)

        print(
            f"Rank: {result.rank}"
        )

        print(
            f"Similarity: {result.score:.6f}"
        )

        print(
            f"Document ID: "
            f"{document.document_id}"
        )

        print(
            f"Stock code: "
            f"{document.stock_code}"
        )

        print(
            f"Document type: "
            f"{document.document_type}"
        )

        print(
            f"Title: {document.title}"
        )

        print(
            f"Published at: "
            f"{document.published_at}"
        )

        print(
            f"Available at: "
            f"{document.available_at}"
        )

        print(
            f"Source: {document.source}"
        )

        print(
            f"Content: {document.content}"
        )


def main() -> int:

    try:

        args = parse_args()

        if args.command == "build":

            build_store(args)

        elif args.command == "search":

            search_store(args)

        else:

            raise ValueError(
                f"Unsupported command: "
                f"{args.command}"
            )

        return 0

    except Exception as exc:

        print(
            f"Error: {exc}",
            file=sys.stderr,
        )

        if exc.__cause__ is not None:

            print(
                f"Cause: {exc.__cause__}",
                file=sys.stderr,
            )

        return 1


if __name__ == "__main__":

    raise SystemExit(main())
```

### 文件五：`tests/test_vector_store.py`

今天的测试使用确定性的人工向量，不需要加载 BGE 模型，也不需要网络。

这样可以单独验证向量数据库逻辑是否正确。

原稿在 `test_import_day42_corpus` 末尾被截断，下面补全该测试的合法结束，使其与预期的 28 项测试清单一致。

```python
"""Unit tests for the financial vector store."""

from __future__ import annotations

import json

from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from src.llm.embedding import (
    build_demo_documents,
    save_embedding_corpus,
)

from src.llm.vector_store import (
    FinancialVectorStore,
    SearchFilters,
    VectorDocument,
    VectorStoreError,
)


@pytest.fixture
def documents() -> list[VectorDocument]:

    demo_documents = (
        build_demo_documents()[:4]
    )

    return [
        VectorDocument(
            embedding_index=index,
            **asdict(document),
            content_hash=document.content_hash,
        )
        for index, document
        in enumerate(demo_documents)
    ]


@pytest.fixture
def vectors() -> np.ndarray:

    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


@pytest.fixture
def store(
    documents: list[VectorDocument],
    vectors: np.ndarray,
) -> FinancialVectorStore:

    return FinancialVectorStore(
        embeddings=vectors,
        documents=documents,
        model_name="fake-model",
        max_seq_length=512,
        query_prefix="",
    )


def test_store_creation(
    store: FinancialVectorStore,
) -> None:

    assert store.size == 4

    assert store.dimension == 3

    assert store.model_name == "fake-model"


def test_exact_search(
    store: FinancialVectorStore,
) -> None:

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=2,
    )

    assert len(results) == 2

    assert (
        results[0].document.document_id
        == "DOC001"
    )

    assert (
        results[1].document.document_id
        == "DOC002"
    )

    assert results[0].score == (
        pytest.approx(1.0)
    )

    assert results[1].score == (
        pytest.approx(0.8)
    )


def test_query_normalization(
    store: FinancialVectorStore,
) -> None:

    results = store.search(
        np.array([10.0, 0.0, 0.0]),
        top_k=1,
    )

    assert results[0].score == (
        pytest.approx(1.0)
    )


def test_top_k_larger_than_store(
    store: FinancialVectorStore,
) -> None:

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=100,
    )

    assert len(results) == 4


def test_stock_code_filter(
    store: FinancialVectorStore,
) -> None:

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=3,
        filters=SearchFilters(
            stock_codes=("DEMO002",),
        ),
    )

    assert len(results) == 1

    assert (
        results[0].document.document_id
        == "DOC002"
    )

    assert results[0].score == (
        pytest.approx(0.8)
    )


def test_document_type_filter(
    store: FinancialVectorStore,
) -> None:

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=10,
        filters=SearchFilters(
            document_types=("announcement",),
        ),
    )

    assert len(results) == 3

    assert all(
        result.document.document_type
        == "announcement"
        for result in results
    )


def test_point_in_time_filter(
    store: FinancialVectorStore,
) -> None:

    results = store.search(
        np.array([0.0, 1.0, 0.0]),
        top_k=10,
        filters=SearchFilters(
            as_of=datetime.fromisoformat(
                "2025-01-03T18:03:00+08:00"
            ),
        ),
    )

    assert len(results) == 2

    assert {
        result.document.document_id
        for result in results
    } == {
        "DOC001",
        "DOC002",
    }


def test_combined_filters(
    store: FinancialVectorStore,
) -> None:

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=10,
        filters=SearchFilters(
            stock_codes=(
                "DEMO001",
                "DEMO002",
                "DEMO003",
            ),
            document_types=("announcement",),
            as_of=datetime.fromisoformat(
                "2025-01-03T18:03:00+08:00"
            ),
        ),
    )

    assert len(results) == 1

    assert (
        results[0].document.document_id
        == "DOC001"
    )


def test_available_from_filter(
    store: FinancialVectorStore,
) -> None:

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=10,
        filters=SearchFilters(
            available_from=datetime.fromisoformat(
                "2025-01-03T00:00:00+08:00"
            ),
        ),
    )

    assert {
        result.document.document_id
        for result in results
    } == {
        "DOC003",
        "DOC004",
    }


def test_no_matching_documents(
    store: FinancialVectorStore,
) -> None:

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        filters=SearchFilters(
            stock_codes=("NOT_FOUND",),
        ),
    )

    assert results == []


def test_empty_filter_tuple(
    store: FinancialVectorStore,
) -> None:

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        filters=SearchFilters(
            stock_codes=(),
        ),
    )

    assert results == []


def test_minimum_score(
    store: FinancialVectorStore,
) -> None:

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=4,
        min_score=0.9,
    )

    assert len(results) == 1

    assert (
        results[0].document.document_id
        == "DOC001"
    )


def test_invalid_query_dimension(
    store: FinancialVectorStore,
) -> None:

    with pytest.raises(
        ValueError,
        match="dimension",
    ):

        store.search(
            np.array([1.0, 0.0])
        )


def test_zero_query_vector(
    store: FinancialVectorStore,
) -> None:

    with pytest.raises(
        ValueError,
        match="zero vectors",
    ):

        store.search(
            np.zeros(3)
        )


def test_non_finite_query(
    store: FinancialVectorStore,
) -> None:

    with pytest.raises(
        ValueError,
        match="NaN or Inf",
    ):

        store.search(
            np.array(
                [1.0, np.nan, 0.0]
            )
        )


def test_invalid_top_k(
    store: FinancialVectorStore,
) -> None:

    with pytest.raises(
        ValueError,
        match="top_k",
    ):

        store.search(
            np.array([1.0, 0.0, 0.0]),
            top_k=0,
        )


def test_invalid_score_threshold(
    store: FinancialVectorStore,
) -> None:

    with pytest.raises(
        ValueError,
        match="min_score",
    ):

        store.search(
            np.array([1.0, 0.0, 0.0]),
            min_score=1.5,
        )


def test_naive_datetime_rejected() -> None:

    with pytest.raises(
        ValueError,
        match="timezone",
    ):

        SearchFilters(
            as_of=datetime(
                2025, 1, 1
            )
        )


def test_invalid_time_range() -> None:

    with pytest.raises(
        ValueError,
        match="later",
    ):

        SearchFilters(
            available_from=datetime.fromisoformat(
                "2025-01-05T00:00:00+08:00"
            ),
            as_of=datetime.fromisoformat(
                "2025-01-01T00:00:00+08:00"
            ),
        )


def test_document_index_mismatch(
    documents: list[VectorDocument],
    vectors: np.ndarray,
) -> None:

    invalid_documents = list(
        documents
    )

    invalid_documents[0] = replace(
        invalid_documents[0],
        embedding_index=99,
    )

    with pytest.raises(
        ValueError,
        match="vector row",
    ):

        FinancialVectorStore(
            vectors,
            invalid_documents,
            model_name="fake-model",
            max_seq_length=512,
            query_prefix="",
        )


def test_duplicate_document_id(
    documents: list[VectorDocument],
    vectors: np.ndarray,
) -> None:

    invalid_documents = list(
        documents
    )

    invalid_documents[1] = replace(
        invalid_documents[1],
        document_id=documents[0].document_id,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):

        FinancialVectorStore(
            vectors,
            invalid_documents,
            model_name="fake-model",
            max_seq_length=512,
            query_prefix="",
        )


def test_encoder_mismatch(
    store: FinancialVectorStore,
) -> None:

    with pytest.raises(
        VectorStoreError,
        match="incompatible",
    ):

        store.validate_encoder(
            model_name="different-model",
            dimension=3,
            max_seq_length=512,
            query_prefix="",
        )


def test_encoder_compatible(
    store: FinancialVectorStore,
) -> None:

    store.validate_encoder(
        model_name="fake-model",
        dimension=3,
        max_seq_length=512,
        query_prefix="",
    )


def test_save_and_load(
    store: FinancialVectorStore,
    tmp_path: Path,
) -> None:

    output_dir = (
        tmp_path / "snapshot"
    )

    manifest_path = store.save(
        output_dir
    )

    assert manifest_path.exists()

    assert (
        output_dir / "index.faiss"
    ).exists()

    restored = FinancialVectorStore.load(
        output_dir
    )

    assert restored.size == store.size

    assert restored.dimension == (
        store.dimension
    )

    query = np.array(
        [1.0, 0.0, 0.0]
    )

    before = store.search(
        query,
        top_k=2,
    )

    after = restored.search(
        query,
        top_k=2,
    )

    assert [
        item.document.document_id
        for item in before
    ] == [
        item.document.document_id
        for item in after
    ]

    np.testing.assert_allclose(
        [item.score for item in before],
        [item.score for item in after],
        atol=1e-6,
    )


def test_snapshot_overwrite_rejected(
    store: FinancialVectorStore,
    tmp_path: Path,
) -> None:

    output_dir = (
        tmp_path / "snapshot"
    )

    store.save(output_dir)

    with pytest.raises(
        FileExistsError
    ):

        store.save(output_dir)


def test_corrupted_file_rejected(
    store: FinancialVectorStore,
    tmp_path: Path,
) -> None:

    output_dir = (
        tmp_path / "snapshot"
    )

    store.save(output_dir)

    with (
        output_dir / "index.faiss"
    ).open("ab") as file:

        file.write(
            b"corrupted-data"
        )

    with pytest.raises(
        VectorStoreError,
        match="checksum",
    ):

        FinancialVectorStore.load(
            output_dir
        )


def test_manifest_dimension_mismatch(
    store: FinancialVectorStore,
    tmp_path: Path,
) -> None:

    output_dir = (
        tmp_path / "snapshot"
    )

    manifest_path = store.save(
        output_dir
    )

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    manifest["dimension"] = 99

    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(
        VectorStoreError,
        match="format mismatch",
    ):

        FinancialVectorStore.load(
            output_dir
        )


def test_import_day42_corpus(
    vectors: np.ndarray,
    tmp_path: Path,
) -> None:

    documents = (
        build_demo_documents()[:4]
    )

    corpus_dir = (
        tmp_path / "day42"
    )

    save_embedding_corpus(
        documents,
        vectors,
        corpus_dir,
        model_name="fake-model",
        normalized=True,
        max_seq_length=512,
        query_prefix="",
    )

    store = (
        FinancialVectorStore
        .from_embedding_corpus(
            corpus_dir
        )
    )

    assert store.size == 4

    assert store.dimension == 3

    results = store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=1,
    )

    assert (
        results[0].document.document_id
        == "DOC001"
    )
```

至此，今天的五个核心工程文件全部给出。

---

## 十、代码逐步解析

### 10.1 整体架构

```text
Day42 Embedding Corpus
          │
          ▼
from_embedding_corpus()
          │
          ├── 校验文件哈希
          ├── 校验向量维度
          ├── 校验文档数量
          └── 校验向量与文档对应关系
          │
          ▼
FinancialVectorStore
          │
          ├── FAISS IndexFlatIP
          ├── NumPy Vector Matrix
          └── Document Metadata
          │
          ▼
       search()
          │
          ├── 元数据过滤
          ├── 查询向量归一化
          ├── FAISS Top-K
          └── 文档映射
          │
          ▼
   list[SearchResult]
```

这种设计将 Embedding 模型和向量数据库解耦。

向量数据库只关心数值向量与文档元数据，不需要知道 Transformer 模型内部如何工作。

### 10.2 为什么同时保存向量和 FAISS 索引？

我们今天保存了：

```text
index.faiss
embeddings.npy
```

对于 IndexFlatIP 来说，FAISS 索引内部已经保存了原始向量，因此这两个文件确实存在数据冗余。

之所以这样设计，是因为我们还需要：

* 根据元数据筛选候选向量；
* 重新构建临时过滤索引；
* 检查索引与原始向量是否一致；
* 进行后续算法对比；
* 在索引损坏时重新构建。

这是当前教学版本为了正确性和可维护性作出的设计权衡。

未来处理百万级文档时，需要重新评估这种冗余存储方式。

### 10.3 为什么必须检查模型兼容性？

假设：

```text
文档向量：BGE模型A，512维

查询向量：Embedding模型B，512维
```

虽然两个模型输出维度相同，但是它们可能处于完全不同的语义空间。

直接计算相似度没有可靠的业务意义。

因此代码中实现了：

```python
store.validate_encoder(...)
```

检查：

```text
model_name
dimension
max_seq_length
query_prefix
```

需要说明的是，模型名称相同仍不能完全保证权重版本相同。

生产环境还需要记录模型 revision、权重版本以及预处理配置。

### 10.4 元数据过滤的索引映射

这是今天代码中最容易出错的地方。

假设原始数据库有 5 条文档：

| 全局索引 | 文档 |
|----------|------|
| 0 | DOC001 |
| 1 | DOC002 |
| 2 | DOC003 |
| 3 | DOC004 |
| 4 | DOC005 |

经过股票代码过滤后，只保留：

```python
candidates = [1, 4]
```

临时 FAISS 索引中：

| 临时索引 | 全局索引 | 文档 |
|----------|----------|------|
| 0 | 1 | DOC002 |
| 1 | 4 | DOC005 |

如果 FAISS 返回：

```python
local_index = 1
```

真正对应的文档不是原始数据库中的 DOC002，而是：

```python
global_index = candidates[local_index]
```

即：

```python
global_index = 4
```

最终得到 DOC005。

这就是代码中必须执行局部索引到全局索引映射的原因。

### 10.5 为什么不允许直接覆盖已有索引？

今天的持久化采用不可变快照设计。

```text
day43/
day43_v2/
day43_v3/
```

每次构建新的索引版本，保存到新的目录。

这样做的好处是：

* 避免意外覆盖历史研究数据；
* 便于回溯实验；
* 降低索引与元数据不一致的风险；
* 支持未来的版本切换。

保存过程中，程序先写入临时目录，所有文件成功写入后再重命名。

这能够减少程序中途异常导致的半成品目录问题。

不过当前实现不是完整的多进程事务系统，也没有提供断电级持久化保证和并发写入锁。

### 10.6 文件哈希校验

昨天保存数据时记录了 SHA-256。

今天加载时重新计算：

```python
actual_hash = sha256_file(path)
```

并与 Manifest 中记录的哈希比较。

如果文件被意外修改或者损坏，程序会拒绝加载。

需要注意：

> SHA-256 文件校验可以帮助发现文件变化，但不等于验证文件来源可信。

如果攻击者同时修改文件和 Manifest，普通哈希校验无法证明真实性。

尤其是 FAISS 的二进制索引文件，只应该加载自己生成或者来源可信的文件。

### 10.7 当前搜索复杂度

假设：

* 总文档数量为 $N$；
* 过滤后的候选文档数量为 $M$；
* 向量维度为 $d$。

无过滤时：

$$
O(Nd)
$$

存在过滤条件时：

$$
O(N+Md)
$$

其中：

* $O(N)$：扫描元数据；
* $O(Md)$：构建临时索引并执行向量搜索的主要成本。

另外还存在候选向量复制和 Top-K 选择开销。

当前实现适合本地研究和较小规模的知识库，不应该直接宣称能够高效服务千万级金融文档。

---

## 十一、运行与测试

### 11.1 第一步：执行单元测试

```bash
python -m pytest tests/test_vector_store.py -v
```

预计收集 28 个测试。

预期输出示例：

```text
collected 28 items

test_store_creation PASSED
test_exact_search PASSED
test_query_normalization PASSED
test_top_k_larger_than_store PASSED
test_stock_code_filter PASSED
test_document_type_filter PASSED
test_point_in_time_filter PASSED
test_combined_filters PASSED
test_available_from_filter PASSED
test_no_matching_documents PASSED
test_empty_filter_tuple PASSED
test_minimum_score PASSED
test_invalid_query_dimension PASSED
test_zero_query_vector PASSED
test_non_finite_query PASSED
test_invalid_top_k PASSED
test_invalid_score_threshold PASSED
test_naive_datetime_rejected PASSED
test_invalid_time_range PASSED
test_document_index_mismatch PASSED
test_duplicate_document_id PASSED
test_encoder_mismatch PASSED
test_encoder_compatible PASSED
test_save_and_load PASSED
test_snapshot_overwrite_rejected PASSED
test_corrupted_file_rejected PASSED
test_manifest_dimension_mismatch PASSED
test_import_day42_corpus PASSED

28 passed
```

以上是预期输出，并非已经在你的 Mac 上实际执行的结果。

也可以同时验证昨天的模块：

```bash
python -m pytest \
    tests/test_embedding.py \
    tests/test_vector_store.py \
    -v
```

按照前两天提供的测试代码，预计共 46 个测试。

### 11.2 第二步：检查 Day42 数据

```bash
ls -lh data/embeddings/day42/
```

应该包含：

```text
documents.jsonl
embeddings.npy
manifest.json
```

如果还没有生成，先执行：

```bash
python -m scripts.run_embedding_demo
```

第一次加载真实 BGE 模型需要能够访问模型仓库。

如果模型已经缓存在本地，则通常可以复用缓存。

今天不需要 DeepSeek API Key，也不会产生 DeepSeek API 调用费用。

### 11.3 第三步：构建向量数据库

```bash
python -m scripts.run_vector_store_demo build
```

预期输出：

```text
=================================================================
Day43 Build Financial Vector Store
=================================================================

Model: BAAI/bge-small-zh-v1.5
Dimension: 512
Document count: 8
Index type: IndexFlatIP

Vector store saved successfully

Index directory:
.../data/vector_store/day43

Manifest:
.../data/vector_store/day43/manifest.json
```

这里的 8 条文档、512 维向量，以 Day42 默认实验成功生成为前提。

检查输出文件：

```bash
ls -lh data/vector_store/day43/
```

预期：

```text
index.faiss
embeddings.npy
documents.jsonl
manifest.json
```

### 11.4 第四步：基础语义搜索

```bash
python -m scripts.run_vector_store_demo search \
    --query "哪些公司盈利能力有所改善？" \
    --top-k 3
```

预期能够检索到与以下主题相关的文档：

```text
年度业绩预增公告

公司盈利水平显著改善

其他与公司业绩相关的文档
```

实际排序和相似度由 BGE 模型决定，不预先编造实验分数。

### 11.5 第五步：债务风险查询

```bash
python -m scripts.run_vector_store_demo search \
    --query "哪些企业存在债务违约风险？" \
    --top-k 3
```

重点观察：

```text
DOC006
公司债务违约风险提示
```

是否被召回。

这条文档是我们昨天构造的模拟金融数据，不代表真实上市公司。

### 11.6 第六步：股票代码过滤

```bash
python -m scripts.run_vector_store_demo search \
    --query "公司盈利情况" \
    --stock-code DEMO002 \
    --top-k 5
```

预期只返回：

```text
Document ID: DOC002

Stock code: DEMO002

Title: 公司盈利水平显著改善
```

即使其他文档的语义相似度更高，也不能出现在结果中。

### 11.7 第七步：文档类型过滤

```bash
python -m scripts.run_vector_store_demo search \
    --query "公司盈利变化" \
    --document-type announcement \
    --top-k 5
```

所有返回结果都应该满足：

```text
document_type = announcement
```

新闻类型文档不能出现在结果中。

### 11.8 第八步：验证未来信息过滤

```bash
python -m scripts.run_vector_store_demo search \
    --query "公司业绩变化" \
    --as-of "2025-01-03T18:03:00+08:00" \
    --top-k 10
```

预期只能返回：

```text
DOC001

DOC002
```

DOC003 虽然在 2025 年 1 月 3 日 18:00 发布，但其可得时间是 18:05。

因此不能被 18:03 的历史研究使用。

这是今天最重要的金融业务验收之一。

### 11.9 第九步：组合过滤

```bash
python -m scripts.run_vector_store_demo search \
    --query "上市公司盈利情况" \
    --stock-code DEMO001 \
    --document-type announcement \
    --as-of "2025-01-03T18:03:00+08:00" \
    --top-k 5
```

预期只返回 DOC001。

### 11.10 第十步：相似度阈值

```bash
python -m scripts.run_vector_store_demo search \
    --query "公司债务风险" \
    --top-k 5 \
    --min-score 0.7
```

只有相似度不低于 0.7 的文档才会返回。

这里的 0.7 只是实验参数，不是经过金融检索数据集验证的最佳阈值。

不同模型和不同业务任务需要独立评估阈值。

### 11.11 重新构建索引

如果你修改了 Day42 的文档数据，需要构建新的索引快照：

```bash
python -m scripts.run_vector_store_demo build \
    --index-dir data/vector_store/day43_v2
```

查询新版本：

```bash
python -m scripts.run_vector_store_demo search \
    --index-dir data/vector_store/day43_v2 \
    --query "上市公司股份回购"
```

这样不会破坏之前的索引。

---

## 十二、工程扩展：FAISS 性能对比实验

这一部分属于今天完成核心内容后的扩展实验。

我们已经理解了 Flat、IVF、HNSW 的基本原理，现在通过代码比较：

* 索引构建时间；
* 查询时间；
* ANN Recall@K；
* nprobe 对 IVF 的影响；
* efSearch 对 HNSW 的影响。

这里使用随机生成的聚类向量，不需要真实金融数据，也不需要加载 Embedding 模型。

随机向量实验用于理解索引算法性能，不代表真实金融文本检索效果。

### 新增文件：`scripts/benchmark_faiss.py`

```python
"""Compare Flat, IVF and HNSW vector search."""

from __future__ import annotations

import argparse
import time

import faiss
import numpy as np


def normalize(
    vectors: np.ndarray,
) -> np.ndarray:

    vectors = np.ascontiguousarray(
        vectors,
        dtype=np.float32,
    )

    faiss.normalize_L2(vectors)

    return vectors


def create_clustered_vectors(
    count: int,
    dimension: int,
    query_count: int,
    cluster_count: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:

    rng = np.random.default_rng(
        seed
    )

    centers = normalize(
        rng.standard_normal(
            (cluster_count, dimension)
        )
    )

    labels = rng.integers(
        0,
        cluster_count,
        size=count,
    )

    documents = (
        centers[labels]
        + 0.1 * rng.standard_normal(
            (count, dimension)
        )
    )

    query_labels = rng.integers(
        0,
        cluster_count,
        size=query_count,
    )

    queries = (
        centers[query_labels]
        + 0.1 * rng.standard_normal(
            (query_count, dimension)
        )
    )

    return (
        normalize(documents),
        normalize(queries),
    )


def recall_at_k(
    exact_indices: np.ndarray,
    approximate_indices: np.ndarray,
) -> float:

    if (
        exact_indices.ndim != 2
        or exact_indices.shape
        != approximate_indices.shape
    ):
        raise ValueError(
            "Search result shape mismatch"
        )

    query_count, k = (
        exact_indices.shape
    )

    if query_count == 0 or k == 0:
        raise ValueError(
            "Search results cannot be empty"
        )

    recalls: list[float] = []

    for exact, approximate in zip(
        exact_indices,
        approximate_indices,
    ):

        ground_truth = {
            int(index)
            for index in exact
            if index >= 0
        }

        retrieved = {
            int(index)
            for index in approximate
            if index >= 0
        }

        recalls.append(
            len(
                ground_truth & retrieved
            ) / k
        )

    return float(
        np.mean(recalls)
    )


def timed_search(
    index: faiss.Index,
    queries: np.ndarray,
    top_k: int,
    repeats: int = 3,
) -> tuple[float, np.ndarray]:

    # Warm up the search.
    index.search(
        queries[:1],
        top_k,
    )

    durations: list[float] = []

    indices = np.empty(
        (len(queries), top_k),
        dtype=np.int64,
    )

    for _ in range(repeats):

        start = time.perf_counter()

        _, indices = index.search(
            queries,
            top_k,
        )

        elapsed = (
            time.perf_counter() - start
        )

        durations.append(
            elapsed
        )

    milliseconds_per_query = (
        np.median(durations)
        * 1000
        / len(queries)
    )

    return (
        float(milliseconds_per_query),
        indices,
    )


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--count",
        type=int,
        default=20000,
    )

    parser.add_argument(
        "--dimension",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--queries",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--nlist",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )

    args = parser.parse_args()

    if (
        args.count <= 0
        or args.dimension <= 0
        or args.queries <= 0
        or args.top_k <= 0
        or args.top_k > args.count
        or args.nlist <= 0
        or args.threads <= 0
    ):
        raise ValueError(
            "Invalid benchmark arguments"
        )

    if args.count < 39 * args.nlist:

        raise ValueError(
            "Too few vectors for the selected "
            "IVF cluster count"
        )

    faiss.omp_set_num_threads(
        args.threads
    )

    documents, queries = (
        create_clustered_vectors(
            count=args.count,
            dimension=args.dimension,
            query_count=args.queries,
            cluster_count=args.nlist,
        )
    )

    print("=" * 75)
    print("FAISS Benchmark")
    print("=" * 75)

    print(
        f"Documents: {len(documents)}"
    )

    print(
        f"Dimension: {args.dimension}"
    )

    print(
        f"Queries: {len(queries)}"
    )

    print(
        f"Top-K: {args.top_k}"
    )

    print(
        f"Threads: {args.threads}"
    )

    print(
        f"Raw vectors: "
        f"{documents.nbytes / 1024**2:.2f} MiB"
    )

    # Exact Flat search.
    start = time.perf_counter()

    flat = faiss.IndexFlatIP(
        args.dimension
    )

    flat.add(documents)

    flat_build = (
        time.perf_counter() - start
    )

    flat_latency, exact_indices = (
        timed_search(
            flat,
            queries,
            args.top_k,
        )
    )

    print(
        f"\nFlat build: {flat_build:.4f}s"
    )

    print(
        f"Flat latency: "
        f"{flat_latency:.4f} ms/query"
    )

    print("Flat recall: 1.0000")

    # IVF index.
    start = time.perf_counter()

    quantizer = faiss.IndexFlatIP(
        args.dimension
    )

    ivf = faiss.IndexIVFFlat(
        quantizer,
        args.dimension,
        args.nlist,
        faiss.METRIC_INNER_PRODUCT,
    )

    ivf.train(documents)

    ivf.add(documents)

    ivf_build = (
        time.perf_counter() - start
    )

    print(
        f"\nIVF build: {ivf_build:.4f}s"
    )

    for nprobe in sorted({
        min(value, args.nlist)
        for value in (
            1,
            4,
            8,
            16,
            args.nlist,
        )
    }):

        ivf.nprobe = nprobe

        latency, indices = timed_search(
            ivf,
            queries,
            args.top_k,
        )

        recall = recall_at_k(
            exact_indices,
            indices,
        )

        print(
            f"IVF nprobe={nprobe:3d} | "
            f"latency={latency:.4f} ms/query | "
            f"recall={recall:.4f}"
        )

    # HNSW index.
    start = time.perf_counter()

    hnsw = faiss.IndexHNSWFlat(
        args.dimension,
        16,
        faiss.METRIC_INNER_PRODUCT,
    )

    hnsw.hnsw.efConstruction = 100

    hnsw.add(documents)

    hnsw_build = (
        time.perf_counter() - start
    )

    print(
        f"\nHNSW build: {hnsw_build:.4f}s"
    )

    for ef_search in sorted({
        max(value, args.top_k)
        for value in (
            16,
            32,
            64,
            128,
        )
    }):

        hnsw.hnsw.efSearch = ef_search

        latency, indices = timed_search(
            hnsw,
            queries,
            args.top_k,
        )

        recall = recall_at_k(
            exact_indices,
            indices,
        )

        print(
            f"HNSW efSearch={ef_search:3d} | "
            f"latency={latency:.4f} ms/query | "
            f"recall={recall:.4f}"
        )


if __name__ == "__main__":

    main()
```

### 运行实验

```bash
python -m scripts.benchmark_faiss
```

默认使用：

```text
20,000 条文档
128 维向量
100 条查询
Top-K = 10
64 个 IVF 聚类
```

如果运行正常，可以扩大规模：

```bash
python -m scripts.benchmark_faiss \
    --count 100000 \
    --dimension 512 \
    --queries 100 \
    --nlist 128
```

建议记录以下实验结果：

| 索引 | 参数 | 构建时间 | 平均查询延迟 | Recall@10 |
|------|------|----------|--------------|-----------|
| Flat | 无 | 实测 | 实测 | 1.0 |
| IVF | nprobe=1 | 实测 | 实测 | 实测 |
| IVF | nprobe=4 | 实测 | 实测 | 实测 |
| IVF | nprobe=16 | 实测 | 实测 | 实测 |
| HNSW | efSearch=16 | 实测 | 实测 | 实测 |
| HNSW | efSearch=64 | 实测 | 实测 | 实测 |
| HNSW | efSearch=128 | 实测 | 实测 | 实测 |

预期观察到的总体趋势是：

随着 nprobe 或 efSearch 增加，检索召回率通常会提高，查询成本也可能增加。

但是在较小的数据集上，Flat 索引可能比近似索引更快。具体结果需要在你的 Apple Silicon Mac 上实际测量。

---

## 十三、常见错误与处理方式

| 错误 | 原因 | 处理方法 |
|------|------|----------|
| No module named faiss | FAISS 未安装 | 安装 faiss-cpu |
| No matching distribution | Python 或平台不兼容 | 使用 Python 3.12 环境 |
| Missing file | Day42 数据未生成 | 先执行 Embedding 实验 |
| File checksum mismatch | 文件被修改或损坏 | 从可信数据重新构建 |
| Query vector dimension mismatch | 查询维度与索引不一致 | 检查 Embedding 模型 |
| Embedding encoder is incompatible | 模型配置不一致 | 使用索引记录的模型配置 |
| Cannot normalize zero vectors | 输入零向量 | 检查模型输出 |
| No matching documents | 过滤后没有候选文档 | 检查过滤条件 |
| Output directory already exists | 快照目录已经存在 | 使用新的版本目录 |
| Timestamp must contain timezone | 时间缺少时区 | 使用带时区 ISO 时间 |
| IVF training failed | 聚类训练数据不足等 | 减少 nlist 或增加训练样本 |

---

## 十四、向量数据库与量化金融的结合

### 14.1 上市公司历史事件检索

假设我们未来拥有过去十年的上市公司公告。

当我们研究某只股票的经营风险时，可以查询：

```text
股票代码：指定上市公司
文档类型：announcement
查询主题：债务风险、现金流恶化
时间范围：过去90天
历史研究时点：t
```

向量数据库负责寻找相关原文。

LLM 负责进一步提取：

```json
{
    "event_type": "debt_risk",
    "event_status": "confirmed",
    "evidence": "公告中的原始证据",
    "available_at": "信息可得时间"
}
```

之后再由 Python 负责结构化校验和统计计算。

这实际上就是我们之前学习的 Day40 Structured Output 与今天的向量检索能力相结合。

### 14.2 历史相似事件研究

这是我认为值得你在 `quant_ml` 中继续研究的方向。

例如，某家公司今天发布了业绩预减公告。

我们可以将公告向量作为查询：

$$
q=v_{\text{current event}}
$$

然后从历史公告数据库中寻找相似事件：

$$
H_K(q)=\operatorname{TopK}_{j:\ available\_at_j<t}\cos(q,v_j)
$$

找到这些历史事件后，再研究它们后续的市场表现。

例如：

| 历史事件 | 语义相似度 | 后续 5 日收益 | 后续 20 日收益 |
|----------|------------|---------------|----------------|
| 事件 A | 0.91 | 历史数据 | 历史数据 |
| 事件 B | 0.88 | 历史数据 | 历史数据 |
| 事件 C | 0.85 | 历史数据 | 历史数据 |

但是需要进一步控制：

* 行业差异；
* 市值差异；
* 估值水平；
* 市场整体环境；
* 事件具体数值和方向；
* 同一公司的重复公告；
* 历史事件收益标签是否已经完整可得。

尤其最后一点非常重要。

如果历史事件发生在研究时点前两天，但我们要研究它的后续 20 日收益，那么这个标签在当前研究时点尚未完整可得，不能用于当前决策。

### 14.3 构造候选事件特征

可以尝试根据历史相似事件构造一个候选特征：

$$
F_{i,t}=\frac{\sum_{j\in H_K}w_jr_j}{\sum_{j\in H_K}w_j}
$$

其中：

* $i$：当前股票。
* $t$：研究时点。
* $H_K$：符合时间约束的历史相似事件集合。
* $r_j$：历史事件已经完整可得的后续收益。
* $w_j$：历史事件权重。

例如：

$$
w_j=e^{\beta s_j}
$$

其中 $s_j$ 是事件语义相似度，$\beta$ 控制权重集中程度。

这个特征本质上类似一种基于文本语义空间的近邻回归研究。

它是一个值得实验的候选研究方向，但不能因为数学形式合理，就认为具有实际收益预测能力。

必须继续使用我们前两个阶段建立的研究方法：

```text
Point-in-Time 数据
        ↓
候选特征构造
        ↓
RankIC / ICIR
        ↓
滚动样本外验证
        ↓
分组回测
        ↓
交易成本与风险分析
```

---

## 十五、今日练习题

今天安排五道练习。

### 练习一：向量搜索数学原理

已知三个单位向量：

$$
q=[1,0]
$$

$$
A=[0.8,0.6]
$$

$$
B=[0.6,0.8]
$$

$$
C=[-1,0]
$$

请分别计算：

1. $q$ 与 $A$、$B$、$C$ 的内积。
2. $q$ 与 $A$、$B$、$C$ 的余弦相似度。
3. $q$ 与 $A$、$B$、$C$ 的平方欧氏距离。
4. 使用 IndexFlatIP 和 IndexFlatL2 时，Top-2 的排序是否相同？

### 练习二：ANN Recall@K

某次查询的精确搜索结果为：

```text
exact = [10, 20, 30, 40, 50]
```

IVF 返回：

```text
ivf = [10, 20, 35, 40, 60]
```

HNSW 返回：

```text
hnsw = [10, 20, 30, 50, 70]
```

请计算：

* IVF Recall@5；
* HNSW Recall@5；
* 为什么不能仅凭这一次实验就认为 HNSW 一定比 IVF 更好？

### 练习三：实现 FAISS 批量搜索

编写一个程序：

* 创建 1000 个 128 维随机向量；
* 创建 5 个查询向量；
* 进行 L2 归一化；
* 使用 IndexFlatIP 执行批量 Top-3 搜索；
* 使用 NumPy 精确搜索验证结果；
* 检查索引和分数是否一致。

### 练习四：实现元数据后过滤的缺陷实验

构造 6 条文档，其中最相似的 3 条属于股票 A，其余 3 条属于股票 B。

当用户查询股票 B 的 Top-2 时：

1. 先全局搜索 Top-3，再过滤股票 B。
2. 先过滤股票 B，再搜索 Top-2。
3. 比较结果并解释原因。

### 练习五：金融历史事件检索设计

假设当前研究时点为：

```text
2025-06-30 15:00:00+08:00
```

系统拥有 100 万条历史公告。

设计一个基于历史相似公告的金融研究模块，说明：

1. 如何选择索引类型？
2. 如何避免未来信息泄漏？
3. 如何评估向量索引的准确性？
4. 如何评估金融文档检索质量？
5. 如何避免把相似公告直接视为有效交易信号？

---

## 十六、完整参考答案与解析

### 练习一参考答案

#### 第一步：计算内积

$$
q\cdot A=1\times 0.8+0\times 0.6=0.8
$$

$$
q\cdot B=1\times 0.6+0\times 0.8=0.6
$$

$$
q\cdot C=1\times(-1)+0\times 0=-1
$$

#### 第二步：计算余弦相似度

因为所有向量均为单位向量，所以：

$$
\cos(q,A)=0.8
$$

$$
\cos(q,B)=0.6
$$

$$
\cos(q,C)=-1
$$

#### 第三步：计算平方欧氏距离

根据：

$$
D^{2}=2-2\cos(q,x)
$$

得到：

$$
D^{2}(q,A)=2-2\times 0.8=0.4
$$

$$
D^{2}(q,B)=2-2\times 0.6=0.8
$$

$$
D^{2}(q,C)=2-2\times(-1)=4
$$

结果如下：

| 向量 | 内积 | 余弦相似度 | 平方欧氏距离 |
|------|------|------------|--------------|
| A | 0.8 | 0.8 | 0.4 |
| B | 0.6 | 0.6 | 0.8 |
| C | -1.0 | -1.0 | 4.0 |

IndexFlatIP 从大到小排序：

```text
A → B → C
```

IndexFlatL2 从小到大排序：

```text
A → B → C
```

因此 Top-2 都是：

```text
A、B
```

### 练习二参考答案

IVF 与精确结果的交集：

$$
\left\{10,20,40\right\}
$$

所以：

$$
Recall@5=\frac{3}{5}=0.6
$$

HNSW 与精确结果的交集：

$$
\left\{10,20,30,50\right\}
$$

所以：

$$
Recall@5=\frac{4}{5}=0.8
$$

| 索引 | Recall@5 |
|------|----------|
| IVF | 60% |
| HNSW | 80% |

但不能因此认定 HNSW 一定更好。

因为结果受到数据分布、查询样本、索引参数、构建质量和内存限制等因素影响。

例如 IVF 的 nprobe 可能设置得太小。

正确的评估方式是使用大量具有代表性的查询，比较不同参数下的平均召回率、延迟分布、内存占用和构建成本。

### 练习三参考答案

完整文件：`scripts/exercise_day43_batch_search.py`

```python
"""Compare FAISS batch search with NumPy."""

from __future__ import annotations

import faiss
import numpy as np


def main() -> None:

    rng = np.random.default_rng(
        42
    )

    dimension = 128

    document_count = 1000

    query_count = 5

    top_k = 3

    documents = np.ascontiguousarray(
        rng.standard_normal(
            (document_count, dimension)
        ),
        dtype=np.float32,
    )

    queries = np.ascontiguousarray(
        rng.standard_normal(
            (query_count, dimension)
        ),
        dtype=np.float32,
    )

    faiss.normalize_L2(
        documents
    )

    faiss.normalize_L2(
        queries
    )

    index = faiss.IndexFlatIP(
        dimension
    )

    index.add(documents)

    faiss_scores, faiss_indices = (
        index.search(
            queries,
            top_k,
        )
    )

    numpy_scores = (
        queries @ documents.T
    )

    numpy_indices = np.argsort(
        -numpy_scores,
        axis=1,
    )[:, :top_k]

    numpy_top_scores = (
        np.take_along_axis(
            numpy_scores,
            numpy_indices,
            axis=1,
        )
    )

    print(
        "Document shape:",
        documents.shape,
    )

    print(
        "Query shape:",
        queries.shape,
    )

    print(
        "FAISS indices:",
        faiss_indices,
    )

    print(
        "NumPy indices:",
        numpy_indices,
    )

    np.testing.assert_array_equal(
        faiss_indices,
        numpy_indices,
    )

    np.testing.assert_allclose(
        faiss_scores,
        numpy_top_scores,
        atol=1e-5,
        rtol=1e-5,
    )

    print(
        "FAISS and NumPy results match."
    )


if __name__ == "__main__":

    main()
```

运行：

```bash
python -m scripts.exercise_day43_batch_search
```

预期：

```text
Document shape: (1000, 128)

Query shape: (5, 128)

FAISS and NumPy results match.
```

具体索引值以实际运行结果为准。

这个实验验证了 IndexFlatIP 与 NumPy 精确内积搜索的数学一致性。

极少数情况下，浮点误差或者并列分数可能导致排序差异，尤其是 Top-K 边界附近存在几乎相同的分数时。

### 练习四参考答案

完整文件：`scripts/exercise_day43_filtering.py`

```python
"""Demonstrate pre-filtering versus post-filtering."""

from __future__ import annotations

import faiss
import numpy as np


def main() -> None:

    vectors = np.array(
        [
            [1.0, 0.0],
            [0.99, 0.01],
            [0.95, 0.05],
            [0.8, 0.6],
            [0.6, 0.8],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )

    stock_codes = np.array(
        [
            "A",
            "A",
            "A",
            "B",
            "B",
            "B",
        ]
    )

    query = np.array(
        [[1.0, 0.0]],
        dtype=np.float32,
    )

    faiss.normalize_L2(
        vectors
    )

    faiss.normalize_L2(
        query
    )

    # Post-filtering.
    global_index = (
        faiss.IndexFlatIP(2)
    )

    global_index.add(
        vectors
    )

    _, global_results = (
        global_index.search(
            query,
            3,
        )
    )

    post_filtered = [
        int(index)
        for index in global_results[0]
        if index >= 0
        and stock_codes[index] == "B"
    ][:2]

    # Pre-filtering.
    candidates = np.flatnonzero(
        stock_codes == "B"
    )

    filtered_vectors = (
        np.ascontiguousarray(
            vectors[candidates],
            dtype=np.float32,
        )
    )

    filtered_index = (
        faiss.IndexFlatIP(2)
    )

    filtered_index.add(
        filtered_vectors
    )

    _, local_results = (
        filtered_index.search(
            query,
            2,
        )
    )

    pre_filtered = [
        int(candidates[index])
        for index in local_results[0]
        if index >= 0
    ]

    print(
        "Global Top-3:",
        global_results[0].tolist(),
    )

    print(
        "Post-filtering:",
        post_filtered,
    )

    print(
        "Pre-filtering:",
        pre_filtered,
    )

    assert post_filtered == []

    assert pre_filtered == [3, 4]


if __name__ == "__main__":

    main()
```

运行：

```bash
python -m scripts.exercise_day43_filtering
```

预期输出：

```text
Global Top-3: [0, 1, 2]

Post-filtering: []

Pre-filtering: [3, 4]
```

这说明：

虽然数据库中存在符合条件的文档，但是先进行全局 Top-K，再过滤，可能导致合法文档完全无法被召回。

对于金融历史研究，这种问题可能导致严重的样本选择偏差。

### 练习五参考答案

#### 第一部分：索引类型选择

100 万条 512 维 float32 向量，原始向量内存约为 1.91 GiB。

首先建立 IndexFlatIP 作为精确检索基准。

然后分别测试：

```text
IndexIVFFlat
IndexHNSWFlat
IndexIVFPQ
```

如果内存充足，可以优先比较 IVF 和 HNSW。

如果内存受限，可以研究 IVF-PQ。

最终根据实际金融向量数据的召回率、查询延迟、过滤需求、更新成本和内存占用进行选择，而不是仅根据数据数量决定索引类型。

#### 第二部分：防止未来信息泄漏

当前研究时点：

$$
t=2025\text{-}06\text{-}30\ 15:00
$$

合法文档集合：

$$
D_t=\left\{d_i:available\_at_i\leq t\right\}
$$

如果需要使用历史事件的后续收益作为研究标签，还必须满足：

$$
label\_available\_at_i\leq t
$$

对于严格的历史模拟，还应保证索引训练、模型选择、参数调优和数据修订不会利用研究时点之后的信息。

#### 第三部分：评估向量索引

使用精确 Flat 索引生成基准结果。

计算：

$$
ANNRecall@K=\frac{|A_K\cap G_K|}{K}
$$

同时记录：

| 指标 | 作用 |
|------|------|
| Recall@K | 近似搜索准确性 |
| P50 Latency | 典型查询延迟 |
| P95 Latency | 较慢查询的延迟 |
| Index Build Time | 索引构建成本 |
| Memory Usage | 内存占用 |
| Filtered Recall | 过滤条件下的召回表现 |

#### 第四部分：评估金融检索质量

建立人工标注的金融查询数据集。

例如：

```text
Query：哪些公司已经发生债务违约？

Relevant：
实际发生债务违约的公告。

Non-relevant：
仅讨论债务风险但尚未违约的公告。
```

需要分别评价：

$$
Precision@K=\frac{|R_K\cap G|}{K}
$$

$$
Recall@K=\frac{|R_K\cap G|}{|G|}
$$

其中：

* $R_K$：检索返回的 Top-K 文档。
* $G$：人工标注的相关文档集合。

这些指标衡量的是金融业务相关性，与 ANN 是否找到了精确向量最近邻是两个不同层次的问题。

#### 第五部分：量化研究验证

检索到历史相似事件，只能说明文本语义存在相似性。

还需要进一步判断：

* 事件是否属于同一类型；
* 财务变化方向是否一致；
* 事件发生时的估值是否可比；
* 市场环境是否相似；
* 历史事件是否具有稳定的收益统计特征。

最终通过滚动样本外验证、RankIC、ICIR、分组回测以及交易成本分析，判断候选文本特征是否具有增量价值。

不能将向量检索结果直接转换为买卖指令。

---

## 十七、今日总结

### 17.1 今日最重要的五个知识点

| 知识点 | 核心结论 |
|--------|----------|
| Vector Database | 将向量、索引和元数据组织为可检索的知识系统 |
| Exact Search | 精确搜索是评估近似搜索的基准 |
| ANN | 通过减少搜索范围换取更高的检索效率 |
| FAISS | 提供 Flat、IVF、HNSW、PQ 等向量搜索能力 |
| Metadata Filtering | 金融检索必须同时满足语义相关性与业务约束 |

### 17.2 今日完成的工程能力

按照今天的代码，`quant_ml` 将具备：

| 工程能力 | 状态 |
|----------|------|
| 导入 Day42 向量数据 | 已提供实现 |
| FAISS 精确索引构建 | 已提供实现 |
| Top-K 语义检索 | 已提供实现 |
| 股票代码过滤 | 已提供实现 |
| 文档类型过滤 | 已提供实现 |
| 历史信息可得时间过滤 | 已提供实现 |
| 相似度阈值过滤 | 已提供实现 |
| 向量索引持久化 | 已提供实现 |
| 索引加载与完整性检查 | 已提供实现 |
| Embedding 配置兼容性检查 | 已提供实现 |
| Flat、IVF、HNSW 性能对比 | 已提供实验代码 |
| 单元测试 | 已提供 28 项测试 |

### 17.3 今日最重要的一句话

> 向量索引解决的是如何快速找到相似知识，而金融研究系统真正需要解决的是，如何在正确的时间、正确的数据范围内，找到真正有价值的知识。

---

## 十八、下一课预告

**Day44：RAG（Retrieval-Augmented Generation）**

明天我们将正式进入检索增强生成。

前面三天，我们已经逐步建立了金融研究助手的三个重要基础能力。

| 课程 | 能力 |
|------|------|
| Day41 | 调用 Python 工具获取股票数据 |
| Day42 | 将金融文本转换为向量 |
| Day43 | 存储和检索金融文本知识 |

明天我们将把 Day42、Day43 的能力与 DeepSeek 连接起来。

```text
用户提出金融问题
         │
         ▼
   BGE Query Embedding
         │
         ▼
    FAISS 向量检索
         │
         ▼
   金融公告与新闻原文
         │
         ▼
    Context Builder
         │
         ▼
       DeepSeek
         │
         ▼
带有原始证据和文档引用的金融分析
```

Day44 将严格按照原定课程表讲解：

| 核心知识 | 学习内容 |
|----------|----------|
| RAG 原理 | 为什么需要检索增强生成 |
| Parametric Knowledge | 模型参数中的知识 |
| External Knowledge | 外部知识库中的知识 |
| Retriever | 金融文档检索器 |
| Context Builder | 检索上下文构造 |
| Grounding | 基于证据的回答 |
| Citation | 文档引用与来源追溯 |
| Hallucination | 如何降低金融问答幻觉 |
| 工程实践 | 实现基于本地金融文档的智能问答 |

昨天，我们让计算机能够理解金融文本的语义。

今天，我们让计算机能够从大量金融文本中找到相关知识。

明天，我们将让大语言模型真正利用这些知识进行金融研究。
