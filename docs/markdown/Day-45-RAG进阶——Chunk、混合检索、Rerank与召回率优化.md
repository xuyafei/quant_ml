# AI Quant Engineer · Day45

# RAG 进阶：Chunk、混合检索、Rerank 与召回率优化

**第三阶段 · 第 10 课 / 共 15 课　｜　金融研究助手　｜　45 / 80**

昨天，我们让 `FinancialRAGEngine` 回答问题，并要求每条事实引用一段能在原文中找到的文字。今天请你扮演研究员，检查这样一份回答。

> **问题**　为什么这家公司营业收入增长，归母净利润却下降？
>
> **检索到的三条原文**　① 原材料采购成本上涨导致毛利率下降，是增收但归母净利润下降的主要原因。② 2025 年归母净利润同比下降 12%。③ 受客户回款延迟影响，经营现金流净额下降 25%。

如果只看第一条，你很可能会接受这个回答。再想一步，假如研究报告需要列出**营收增幅、利润降幅和原因**，你能填满这三个字段吗？现金流的降幅能填进营收那一格吗？

这次缺失的营收数据确实在库里。更有意思的是，它曾经排在融合检索的第一位。今天，我们追踪它从第一位掉到第四位的全过程。上面的顺序来自本课在本机运行的模型，文档和公司均为虚构教学样本。

## 一、今日课程概览

| 项目 | 安排 |
|---|---|
| 课程 | Day 45 · RAG 进阶与金融知识库检索优化 |
| 目标 | 能定位切分、召回、融合、重排、上下文装载各环节的漏证据问题 |
| 已有基础 | Day 42 的文本与向量、Day 43 的 FAISS 索引与过滤、Day 44 的引用校验 |
| 建议用时 | 理论 22 分钟，运行和读代码 25 分钟，验证与练习 18 分钟。首次下载另计 |
| 核心产物 | `AdvancedRetriever`、四阶段排名记录、五个问题的可复现实验 |
| 工程扩展 | 用 Day 44 验证最终证据，练习查询分流与历史时点审计 |
| 费用 | 本地推理，不调用付费聊天 API，无需提交任何密钥 |

### 1.1 今天要能独立完成什么

1. 给出原文和窗口参数，算出每个切片的边界，并从命中 ID 找回原文。
2. 针对同一条金融查询，解释向量召回与 BM25 各自漏掉的内容，手算两路结果如何融合。
3. 区分候选数量与最终证据数量，判断应该调整哪一个参数。
4. 给定研究时点，证明未来公告没有进入候选集合，也没有改变历史 BM25 的统计量。
5. 用相同语料、问题集和截断位置比较四种排序，读懂指标变化背后的具体错误。

### 1.2 从昨天的接口出发

```text
Day 42   FinancialDocument ──→ TextEmbedder
Day 43   VectorDocument ─────→ FAISS + SearchFilters
Day 45   问题 → 合格片段 → 两路召回 → RRF → 可选重排
                                ↓
Day 44   RetrievedDocument → ContextBuilder → 引用校验
```

Day 44 的生成器收到的是预算允许放入上下文的证据。即使每个引号里的内容都是真的，也无法保证研究问题所需的事实已经齐全。今天把观察点前移，问清楚**缺的证据最后一次出现在哪里**。

目前没有发现需要先修改 Day 44 接口才能继续的阻塞。我们保留原入口和索引文件，单独建一个片段级内存索引。今天只评价检索结果，文档解析留到 Day 46，完整的生成质量评估留到 Day 47。

## 二、核心理论知识

### 2.1 先写证据清单，再讨论模型

把开篇问题拆成三个可以独立核对的事实。这里刻意规定，回答必须有两项数值和一条明确的原因。只问“管理层如何解释”时，标准答案集合会更小。**相关性标签取决于任务。**

| 片段 | 可核对的事实 | 对本题的作用 |
|---|---|---|
| D001:0 | 2025 年营业收入同比增长 18% | 量化“增收” |
| D002:0 | 2025 年归母净利润同比下降 12% | 量化“减利” |
| D003:0 | 原材料采购成本上涨，毛利率下降 | 提供文中明确的解释 |
| D005:0 | 回款延迟，经营现金流净额下降 25% | 同样有“下降”，解释的却是另一个指标 |
| D006:0 | 2026 年上半年净利润增长 | 另一报告期，且四月底尚不可得 |

把前三个 ID 记为相关集合 $G$。检索若把 D005 的现金流变化当成利润变化的原因，首先检查它是否挤掉了 D001。若 D001 已经存在于上下文，模型仍引用错行，那才需要回头查生成环节。

### 2.2 Chunk 是可以定位的证据单元

Day 42 把一篇文档 $D$ 映射为 $d$ 维向量 $\mathbf v=f_\theta(D)$。这里 $f_\theta$ 表示参数为 $\theta$ 的编码器。把二十万字年报送进只有有限输入窗口的模型，尾部会被截断。即便长度放得下，管理层分析、会计政策、风险披露也会竞争同一个固定维度的表示。

改成 $D\to(c_0,c_1,\ldots,c_{N-1})$，分别计算 $\mathbf v_i=f_\theta(c_i)$。这样，研究员可以直接找到某一段成本分析。代价是要维护更多向量，并承担切断语义的风险。

例如，“公司归母净利润同比下降 12%，主要因原材料涨价”如果恰好在逗号处切开，后半段单独出现时，读者无法知道涨价影响的是哪项指标。可以把公司、标题和时间作为元数据绑定到每片，再让相邻片段保留一部分共同正文。

#### 滑动窗口从哪里停止

设正文共 $L$ 个字符，窗口长度 $C$，相邻窗口重叠 $O$，要求 $L>0$ 且 $0\le O<C$。每次向前推进 $S=C-O$。编号从 0 开始，Python 左闭右开区间为

$$
s_i=iS,\qquad e_i=\min(s_i+C,L),\qquad c_i=D[s_i:e_i].
$$

第一个窗口覆盖 $C$ 个位置，剩余每多一个窗口只能新增 $S$ 个位置。解不等式 $C+(N-1)S\ge L$，取满足条件的最小正整数，就得到

$$
N=1+\max\left(0,\left\lceil\frac{L-C}{C-O}\right\rceil\right).
$$

$L=2000,C=500,O=100$ 时，步长 400，窗口如下。最后一个只含 400 个字符。到达末尾立即停止，避免再发出仅含重复尾巴的窗口。

```text
0     [   0,  500)   ██████████
1     [ 400,  900)           ██████████
2     [ 800, 1300)                   ██████████
3     [1200, 1700)                           ██████████
4     [1600, 2000)                                   ████████
```

公式计的是几何窗口数。实现会跳过纯空白片段，但保留原窗口编号。`D001:0` 中的 0 指第一个窗口，`Chunk.start` 和 `Chunk.end` 指向原正文，标题不参与偏移计算。修改窗口参数后必须重建索引并重新对齐标签，旧 ID 可能已经代表另一段文字。

| 输入 | 初始尝试 | 主要风险 |
|---|---|---|
| 简短新闻或公告 | 保留完整事件，过长时按句子或段落切 | 主体和谓语分开 |
| 连续的年报正文 | 先试 500 字符，重叠 100 | 多个相似片段挤占前三名 |
| 长篇研报 | 先按标题递归拆分，再限制长度，可按语义边界切 | 计算成本与章节上下文丢失 |
| 财务表格 | 保留表头、单位、时间和指标行的关联 | “12”失去万元、百分比或年份 |
| 需要跨段解释的问答 | 小片段检索，回到父段补足上下文 | 父段过长，超出预算 |

字符和 Token 没有固定换算率。编码时还会加入标题、前缀或特殊标记。重排序时还要容纳问题。生产前应分别统计两个分词器的输入长度和截断率。这里选择字符窗口便于复查原文，并没有解决所有表格与长文问题。

### 2.3 两路召回分别擅长什么

给定查询 $q$，稠密检索分别编码问题和候选文本，再比较方向。记 $\mathbf u=f_\theta(q)$，$\mathbf v_i=f_\theta(c_i)$。向量维度为 $d$，下标 $j$ 表示第 $j$ 维。

$$
s_i=\frac{\sum_{j=1}^{d}u_jv_{ij}}
{\sqrt{\sum_j u_j^2}\sqrt{\sum_j v_{ij}^2}}
=\left(\frac{\mathbf u}{\|\mathbf u\|_2}\right)^T
\left(\frac{\mathbf v_i}{\|\mathbf v_i\|_2}\right).
$$

归一化后，最大化余弦相似度等价于最大化内积。Day 43 的 `IndexFlatIP` 可以直接使用。零向量没有方向，非有限值无法形成稳定排序，因此沿用现有的数值检查。Day 42 的 BGE 检索指令只加在查询侧，文档侧保留标题和正文。

“新生产线预计要花多少钱”与“新增两条产线，预算总额为六亿元”词面差异很大，却可能在向量空间相近。相反，`600519.SH` 和 `600519.SZ` 只差两个字母，向量接近也不能交换使用。用户明确限定股票时，应先做元数据过滤。关键词检索则可进一步区分报告期、指标缩写和数值表达。

稀疏检索以词项为坐标。实际只存每段出现的项及其词频。这里把连续中文交给 jieba，把 `600519.SH`、`2025Q3`、`1.25` 保留为完整词项并统一英文大小写。这样做仍然不能自动把“3 亿”与“30000 万”视作相等，也不能单凭词频区分增长与下降的经济含义。

### 2.4 BM25 的三个调节项

令 $N$ 为当前合格片段数，$n_t$ 为其中含词项 $t$ 的片段数。常见词提供的区分信息少，罕见词提供的多。从未匹配与匹配的文档数之比出发，分子分母加入 0.5 平滑，再加 1 取自然对数，得到本课采用的非负逆文档频率。

$$
\operatorname{IDF}(t)=\ln\left(1+\frac{N-n_t+0.5}{n_t+0.5}\right).
$$

$N=1000$ 时，出现于 900 个片段的“公司”约为 0.106，出现于 10 个片段的代码约为 4.557。注意，一篇里出现十次仍只让 $n_t$ 增加 1。出现次数在下一个调节项中体现。

令 $f$ 为词项在本片段的频次，$k_1>0$ 控制饱和速度。先看平均长度的文本。

$$
g(f)=\frac{f(k_1+1)}{f+k_1},\qquad
g'(f)=\frac{k_1(k_1+1)}{(f+k_1)^2}.
$$

$g(0)=0$、$g(1)=1$，极限为 $k_1+1$。导数为正且越来越小。取 $k_1=1.5$，词频 1、5、20 分别贡献 1.000、1.923、2.326 倍 IDF。连续重复“利润”很难无限抬高得分。

再令 $\ell$ 为当前片段的词项总数，$\bar\ell$ 为合格片段的平均长度，$b\in[0,1]$ 控制长度校正。长段落有更多机会碰巧命中某个词，把分母里的 $k_1$ 乘以 $1-b+b\ell/\bar\ell$，再把不同查询词的贡献相加。

$$
\operatorname{BM25}(q,c)=\sum_{t\in T(q)}
\operatorname{IDF}(t)
\frac{f_{t,c}(k_1+1)}
{f_{t,c}+k_1(1-b+b\ell/\bar\ell)}.
$$

$T(q)$ 是去重后的查询词序列，$f_{t,c}$ 是词 $t$ 在片段 $c$ 中的次数。取 $b=0$ 时不校正长度，$b=1$ 时使用完整长度比例。若 $b=0.75$、$\ell=2\bar\ell$、$f=1$，该词的倍数从 1 降为 $2.5/(1+1.5\times1.75)\approx0.690$。

**为什么时间条件要先于 IDF？** 假设历史时点只有两篇公告，其中一篇包含“减值”，IDF 为 $\ln2$。后来新增八篇都含“减值”，把未来公告计入统计会把这个值改成 $\ln(1+1.5/9.5)\approx0.147$。即使最后删掉这八篇，历史分数已经被改变。所以只缓存逐片词频，每次在合格集合上重新计算 $N,n_t,\bar\ell$。

### 2.5 用 RRF 融合名次

假设 A 的余弦为 0.91、BM25 为 3.2，B 的余弦为 0.85、BM25 为 18.5。直接相加时，第二项几乎决定结果。换一个语料库，即使问题不变，BM25 的尺度也会改变。若暂时没有足够标签训练分数校准器，可以先融合排名。倒数排名融合（Reciprocal Rank Fusion，RRF）给每个候选累加下列贡献。

$$
F(c)=\sum_{r:\,c\in L_r}\frac{w_r}{k+\operatorname{rank}_r(c)}.
$$

$L_r$ 是第 $r$ 路的有序列表，名次从 1 开始，缺席贡献为 0。$w_r$ 为非负权重。全部取 1 即标准 RRF。平滑常数 $k$ 和最后取几条的 $K$ 是两个参数。第一名与第二名的贡献差是 $1/((k+1)(k+2))$，所以 $k$ 越大，单路前两名越接近，跨路重复出现就越重要。

| 片段 | Dense 名次 | BM25 名次 | 等权 RRF，$k=60$ |
|---|---:|---:|---:|
| C | 3 | 1 | 0.032266 |
| B | 2 | 2 | 0.032258 |
| D | 4 | 3 | 0.031498 |
| A | 1 | 缺席 | 0.016393 |
| E | 缺席 | 4 | 0.015625 |

C 获得 $1/63+1/61$，A 只有 $1/61$。RRF 忽略了原分差，不能据此推断 C 比 A 可信两倍。实现中同一路的重复 ID 只贡献一次，跨路相同 ID 合并，平分按 ID 升序，避免把不稳定的平局顺序误读为优化。

### 2.6 Rerank 让问题和候选共同编码

Bi-Encoder 把文档向量预先算好。它在线只需计算一次问题向量，再做相似度搜索。Cross-Encoder 对每个候选构造一个“问题、标题、正文”输入对，让双方的 Token 在同一序列里交互。具体分隔符由分词器决定。

设输入隐状态为 $X\in\mathbb R^{m\times d}$，$m$ 是拼接后的 Token 数。用可学习矩阵投影出 $Q=XW_Q$、$K=XW_K$ 和 $V=XW_V$。单个注意力头执行

$$
A=\operatorname{softmax}_{row}\left(\frac{QK^T}{\sqrt{d_k}}\right),\qquad H=AV.
$$

$Q,K$ 的列数为 $d_k$，$V$ 提供被聚合的信息。若点积各项近似独立且方差为 1，累加 $d_k$ 项的量级约为 $\sqrt{d_k}$，缩放能减轻 softmax 过早饱和。$A_{ij}$ 是第 $i$ 个位置分给第 $j$ 个位置的权重，每行和为 1。这里的 $K$ 是键矩阵，与检索条数无关。

在双塔中，问题里的“下降”看不到文档里的“现金流”。联合编码让问题词可以直接关注候选中修饰“下降”的主语。模型可对聚合表示 $h$ 施加评分头 $z=w^Th+b$，其中 $w$ 为权重，$b$ 为偏置。推理库可能再做单调变换。今天只用输出排序，0.99849 不能解读成该原因有 99.849% 的概率为真。

若重排 $M$ 个长度约为 $m$ 的输入对，每层注意力的交互计算量约为 $O(Mm^2d)$。面对一百万个片段，先各取 100、去重融合后选 30、重排后给生成器 5 条，是一种可试的预算。今天只在小语料上验证，不把这个预算当作性能结论。

**候选上界**　设融合候选为 $C_M$，重排结果为 $R_K\subseteq C_M$，则

$$
\frac{|R_K\cap G|}{|G|}\le
\min\left(\frac{K}{|G|},\frac{|C_M\cap G|}{|G|}\right).
$$

式中 $M$ 是融合候选的个数，$K$ 是最终名额，$G$ 是全部相关片段的集合。若召回只找到三条必需证据中的两条，重排再强也无法超过 $2/3$。若三条都在候选里，第三条落在第 4 位，则可以优先检查最终预算或重排目标，无需先重建向量库。

### 2.7 用五种指标定位问题

设前 $K$ 个位置中出现的不同相关 ID 数为 $h$。缺位不补分，重复 ID 占位置且仅第一次得分。未标注的问题无法确定分母，代码会拒绝空的相关集合。

$$
\operatorname{Recall@K}=\frac h{|G|},\quad
\operatorname{Precision@K}=\frac hK,\quad
\operatorname{Hit@K}=\mathbf1[h>0].
$$

若唯一相关证据排在第 3 位，Recall@3 和 Hit@3 都为 1，Precision@3 只有 1/3。要衡量用户多快读到第一条相关内容，记第一条相关名次为 $r_*$，未命中时记零分。对 $J$ 个问题取等权平均。

$$
RR@K=\begin{cases}1/r_* & r_*\le K\\0 & \text{otherwise}\end{cases},
\qquad MRR@K=\frac{1}{J}\sum_{j=1}^J RR_j@K.
$$

RR 忽略第一条之后的所有位置。对多证据问题，再使用折损累计增益。第 $i$ 位的相关等级记为 $a_i$，越靠后的贡献越小。

$$
DCG@K=\sum_{i=1}^{K}\frac{2^{a_i}-1}{\log_2(i+1)},\qquad
NDCG@K=\frac{DCG@K}{IDCG@K}.
$$

$IDCG$ 是把所有已知相关证据理想排序后得到的 DCG。这里采用二元标签 0、1，因此理想列表的前 $\min(K,|G|)$ 项均为 1。若前五位只有第 2、4、5 位相关，库中共有四条相关证据，则召回为 0.75，精确率 0.6，Hit 为 1，RR 为 0.5，NDCG 约为 0.565。试着把第 2 位和第 1 位互换，后两个数会提高，前三个保持不变。


## 三、工程实践

### 3.1 沿用 quant_ml 的三个接口

| 已有代码 | 本课使用方式 |
|---|---|
| `src/llm/embedding/financial_corpus.py` | 保留 Day 42 的八份教学语料，复用文档校验、可得时间与内容指纹 |
| `src/llm/embedding/encoder.py` | 用 `TextEmbedder` 编码标题和正文，沿用查询前缀 |
| `src/llm/vector_store/models.py` | 使用 `VectorDocument` 和支持多股票、类型、时间上下界的 `SearchFilters` |
| `src/llm/vector_store/faiss_store.py` | 复用 `FinancialVectorStore` 的归一化、预过滤和精确内积搜索 |
| `src/llm/rag/retriever.py` | 内部调用 `FinancialRetriever`，对外继续提供 `retrieve` |
| `src/llm/rag/engine.py`、`context_builder.py` | 在实验中把新检索器传给原有引擎，沿用引用检查与上下文预算 |

**为什么重建内存索引？** 旧索引的一行代表一篇文档。切分后一行代表一个片段，ID、哈希和向量的对应关系都变了。把原向量复制到各个片段会让同一篇中的所有片段向量相同。我们重新编码每段，并保留 `data/vector_store/day43` 原样。无需先运行 Day 43 的持久化脚本。

下面是本课完整的文件变动范围。除两份导航文件外均为新增。可直接使用项目中的文件，也可把第四、六、八节的整块代码按路径分别保存。旧模块无需改写。

```text
quant_ml/
├── README.md                         更新课程入口
├── requirements-day45.txt
├── docs/
│   ├── README.md                     增加 Day 45
│   ├── markdown/
│   │   └── Day-45-RAG进阶——Chunk、混合检索、Rerank与召回率优化.md
│   └── pdf/
│       └── Day-45-RAG进阶——Chunk、混合检索、Rerank与召回率优化.pdf
├── src/rag_advanced/
│   ├── __init__.py
│   ├── chunking.py
│   ├── ranking.py
│   ├── retriever.py
│   └── metrics.py
├── scripts/
│   └── run_advanced_rag.py
├── examples/
│   ├── day45_compare.py
│   ├── day45_evidence.py
│   ├── day45_adaptive_weights.py
│   └── day45_time_audit.py
└── tests/
    └── test_rag_advanced.py
```

### 3.2 准备环境

在 VSCode 或 Cursor 中打开 `quant_ml` 根目录，解释器选择 `.venv/bin/python`。已有虚拟环境的同学直接激活。若刚克隆项目，先执行 `python3 -m venv .venv`。下列独立依赖清单只针对 Day 45 和它实际导入的前置模块，运行全部历史课程的测试还需对应的训练、解释性分析等依赖。

```bash
source .venv/bin/activate
python --version
python -m pip install -r requirements-day45.txt
python -m pip check
```

首次运行真实检索需要网络、模型仓库的读取权限及缓存空间。`BAAI/bge-small-zh-v1.5` 负责向量，`BAAI/bge-reranker-base` 负责重排，后者在本机的权重约 1 GiB。模型就绪后可在命令前加 `HF_HUB_OFFLINE=1`。若模型未缓存，请去掉这个变量再下载。离线单元测试不需要任何模型文件。

Day 44 的包入口会导入 OpenAI 客户端，所以依赖文件包含 `openai` 和 `python-dotenv`。本课没有创建在线聊天客户端，演示和测试都不读取 API Key，不需要调用额度。CPU 为缺省设备。想比较 Apple Silicon 的 MPS 耗时再显式传 `--device mps`，不要把切换硬件与算法对比混在同一轮实验中。

### 3.3 先跑一遍，再带着问题读代码

```bash
python -m scripts.run_advanced_rag --no-rerank
python -m scripts.run_advanced_rag
python -m examples.day45_compare
python -m examples.day45_evidence
```

程序复用八份旧语料，另外生成八份虚构的 DEMO045 记录，无需准备数据文件。默认时点是北京时间 2026 年 4 月 30 日 15 时。八份新记录中有一份半年报尚未可得。你应该看到七条合格的向量结果，关键词部分只保留正分项，最后最多三条。先找 D001:0 在四张榜单里的名次，不要横向比较不同榜单的数值。

## 四、完整工程代码

以下为本项目实际使用的完整文件。课程素材中被截断的代码已按现有接口重新实现。为了避免两套金融文档和两套时区规则，本课直接使用 Day 42 至 Day 44 的数据模型。练习答案的两个独立文件放在第八节，完整测试文件放在第六节。

### 4.1 本课依赖

**`requirements-day45.txt`**

```text
numpy
faiss-cpu
jieba==0.42.1
sentence-transformers>=5,<7
pydantic>=2,<3
python-dotenv
openai>=1
pytest
```

### 4.2 模块入口与可追溯切分

**`src/rag_advanced/__init__.py`**

```python
"""Day 45: point-in-time hybrid retrieval for financial RAG."""
```

**`src/rag_advanced/chunking.py`**

```python
"""Split Day42 documents into traceable Day43 index rows."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace

from src.llm.embedding import FinancialDocument
from src.llm.vector_store import VectorDocument


@dataclass(frozen=True)
class Chunk:
    parent_id: str
    start: int
    end: int
    row: VectorDocument


@dataclass(frozen=True)
class SlidingWindowChunker:
    chunk_size: int = 500
    overlap: int = 100

    def __post_init__(self) -> None:
        if type(self.chunk_size) is not int or self.chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        if type(self.overlap) is not int or not 0 <= self.overlap < self.chunk_size:
            raise ValueError("expected 0 <= overlap < chunk_size")

    def split(self, documents: Iterable[FinancialDocument]) -> list[Chunk]:
        chunks = []
        seen = set()
        for doc in documents:
            if doc.document_id in seen:
                raise ValueError(f"Duplicate document ID: {doc.document_id}")
            seen.add(doc.document_id)
            text = doc.content
            step = self.chunk_size - self.overlap
            for i, start in enumerate(range(0, len(text), step)):
                end = min(start + self.chunk_size, len(text))
                piece = text[start:end]
                if piece.strip():
                    part = replace(
                        doc, document_id=f"{doc.document_id}:{i}", content=piece
                    )
                    row = VectorDocument(
                        **asdict(part), embedding_index=len(chunks),
                        content_hash=part.content_hash,
                    )
                    chunks.append(Chunk(doc.document_id, start, end, row))
                if end == len(text):
                    break
        if not chunks:
            raise ValueError("Empty corpus")
        return chunks
```

### 4.3 词项检索、融合与交叉编码

**`src/rag_advanced/ranking.py`**

```python
"""Lexical ranking, weighted reciprocal rank fusion and neural reranking."""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import jieba
import numpy as np

from src.llm.rag import RetrievedDocument
from src.llm.vector_store import VectorDocument


@dataclass(frozen=True)
class Hit:
    document: RetrievedDocument  # Day44 score always remains cosine.
    score: float                 # Current stage's score.

    @property
    def chunk_id(self) -> str:
        return self.document.document_id


TOKEN = re.compile(r"[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*|[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    tokens = []
    for part in TOKEN.findall(text):
        if part.isascii():
            tokens.append(part.lower())
        else:
            tokens.extend(jieba.lcut(part))
    return tokens


class BM25Retriever:
    def __init__(
        self, rows: Sequence[VectorDocument], k1: float = 1.5, b: float = 0.75
    ) -> None:
        if not math.isfinite(k1) or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Invalid BM25 parameters")
        self.k1, self.b = k1, b
        self.terms = {
            r.document_id: Counter(tokenize(f"{r.stock_code} {r.title} {r.content}"))
            for r in rows
        }

    def search(
        self, query: str, eligible: Sequence[RetrievedDocument], top_k: int
    ) -> list[Hit]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        terms = list(dict.fromkeys(tokenize(query)))
        if not eligible or not terms:
            return []
        # Only eligible chunks contribute to N, average length and IDF.
        bags = [self.terms[d.document_id] for d in eligible]
        n = len(bags)
        lengths = [bag.total() for bag in bags]
        avg = sum(lengths) / n
        if not avg:
            return []
        idf = {}
        for term in terms:
            df = sum(term in bag for bag in bags)
            idf[term] = math.log1p((n - df + 0.5) / (df + 0.5))
        hits = []
        for doc, bag, length in zip(eligible, bags, lengths, strict=True):
            penalty = self.k1 * (1 - self.b + self.b * length / avg)
            score = sum(
                idf[t] * bag[t] * (self.k1 + 1) / (bag[t] + penalty)
                for t in terms if bag[t]
            )
            if score > 0:
                hits.append(Hit(doc, score))
        return sorted(hits, key=lambda h: (-h.score, h.chunk_id))[:top_k]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Hit]], k: int = 60, top_k: int = 30,
    weights: Sequence[float] | None = None,
) -> list[Hit]:
    if k <= 0 or top_k <= 0:
        raise ValueError("k and top_k must be positive")
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings) or not any(weights):
        raise ValueError("Supply one weight per list, at least one positive")
    scores = defaultdict(float)
    docs = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Weights must be finite and non-negative")
        if not weight:
            continue
        seen = set()
        for rank, hit in enumerate(ranking, 1):
            key = hit.chunk_id
            if key in seen:
                continue
            seen.add(key)
            scores[key] += weight / (k + rank)
            docs[key] = hit.document
    keys = sorted(scores, key=lambda key: (-scores[key], key))
    return [Hit(docs[key], scores[key]) for key in keys[:top_k]]


class Reranker(Protocol):
    def score(self, query: str, hits: Sequence[Hit]) -> Sequence[float]:
        """One score per pair, in input order."""
        raise NotImplementedError


class CrossEncoderReranker:
    def __init__(
        self, model_name: str = "BAAI/bge-reranker-base", device: str = "cpu"
    ) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(
            model_name, device=device, max_length=512, trust_remote_code=False
        )

    def score(self, query: str, hits: Sequence[Hit]) -> list[float]:
        pairs = [
            (query, f"{h.document.title}\n{h.document.content}") for h in hits
        ]
        scores = self.model.predict(pairs, batch_size=8, show_progress_bar=False)
        return np.asarray(scores).reshape(-1).tolist()
```

### 4.4 统一检索器

**`src/rag_advanced/retriever.py`**

```python
"""Day44-compatible retrieval with observable intermediate rankings."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from src.llm.embedding import FinancialDocument, TextEmbedder
from src.llm.rag import FinancialRetriever, RetrievedDocument
from src.llm.vector_store import FinancialVectorStore, SearchFilters

from .chunking import SlidingWindowChunker
from .ranking import BM25Retriever, Hit, Reranker, reciprocal_rank_fusion


@dataclass(frozen=True)
class RetrievalConfig:
    dense_top_k: int = 20
    sparse_top_k: int = 20
    candidate_top_k: int = 30
    final_top_k: int = 3
    rrf_k: int = 60
    dense_weight: float = 1.0
    sparse_weight: float = 1.0

    def __post_init__(self) -> None:
        sizes = (self.dense_top_k, self.sparse_top_k, self.candidate_top_k,
                 self.final_top_k, self.rrf_k)
        if any(type(n) is not int or n <= 0 for n in sizes):
            raise ValueError("Rank limits must be positive integers")
        if self.final_top_k > self.candidate_top_k:
            raise ValueError("final_top_k exceeds candidate_top_k")
        weights = self.dense_weight, self.sparse_weight
        if not any(weights) or any(not math.isfinite(w) or w < 0 for w in weights):
            raise ValueError("Invalid retrieval weights")


@dataclass(frozen=True)
class RetrievalResult:
    dense_hits: list[Hit]
    sparse_hits: list[Hit]
    fused_hits: list[Hit]
    final_hits: list[Hit]


class AdvancedRetriever:
    def __init__(
        self, documents: Sequence[FinancialDocument], embedder: TextEmbedder,
        reranker: Reranker | None = None, *,
        chunker: SlidingWindowChunker = SlidingWindowChunker(),
        config: RetrievalConfig = RetrievalConfig(),
    ) -> None:
        self.config = config
        self.reranker = reranker
        self.chunks = chunker.split(documents)
        rows = [c.row for c in self.chunks]
        store = FinancialVectorStore(
            embedder.encode_documents([r.text for r in rows]), rows,
            model_name=embedder.config.model_name,
            max_seq_length=embedder.max_seq_length,
            query_prefix=embedder.config.query_prefix,
        )
        self.dense = FinancialRetriever(embedder, store)
        self.sparse = BM25Retriever(rows)

    def search(
        self, question: str, *, filters: SearchFilters | None = None,
        top_k: int | None = None, min_score: float | None = None,
    ) -> RetrievalResult:
        cfg = self.config
        limit = cfg.final_top_k if top_k is None else top_k
        if type(limit) is not int or limit <= 0:
            raise ValueError("top_k must be a positive integer")
        question = question.strip()
        # Small-corpus exact search: preserve cosine even for sparse-only hits.
        # Apply metadata filters before truncating either ranking.
        eligible = self.dense.retrieve(
            question, top_k=len(self.chunks), filters=filters, min_score=min_score
        )
        eligible.sort(key=lambda d: (-d.score, d.document_id))
        dense = [Hit(d, d.score) for d in eligible[:cfg.dense_top_k]]
        sparse = self.sparse.search(question, eligible, cfg.sparse_top_k)
        fused = reciprocal_rank_fusion(
            [dense, sparse], cfg.rrf_k, cfg.candidate_top_k,
            (cfg.dense_weight, cfg.sparse_weight),
        )
        ordered = fused
        if self.reranker is not None and fused:
            scores = self.reranker.score(question, tuple(fused))
            if len(scores) != len(fused) or not all(map(math.isfinite, scores)):
                raise ValueError("Invalid reranker scores")
            ordered = [
                Hit(h.document, float(s)) for h, s in zip(fused, scores, strict=True)
            ]
            ordered.sort(key=lambda h: -h.score)
        return RetrievalResult(dense, sparse, fused, ordered[:limit])

    def retrieve(
        self, question: str, *, top_k: int, filters: SearchFilters | None = None,
        min_score: float | None = None,
    ) -> list[RetrievedDocument]:
        """Day44 uses the final order, but min_score still means cosine."""
        result = self.search(
            question, filters=filters, top_k=top_k, min_score=min_score
        )
        return [hit.document for hit in result.final_hits]
```

### 4.5 检索评价指标

**`src/rag_advanced/metrics.py`**

```python
"""Binary relevance, with every metric evaluated at the same cutoff."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from statistics import fmean


@dataclass(frozen=True)
class RetrievalMetrics:
    recall: float
    precision: float
    hit_rate: float
    reciprocal_rank: float
    ndcg: float


def evaluate_ranking(
    retrieved_ids: Sequence[str], relevant_ids: set[str], k: int = 5
) -> RetrievalMetrics:
    if type(k) is not int or k <= 0 or not relevant_ids:
        raise ValueError("Require a positive integer k and nonempty relevant IDs")
    seen = set()
    ranks = []
    for rank, key in enumerate(retrieved_ids[:k], 1):
        if key in relevant_ids and key not in seen:
            ranks.append(rank)
            seen.add(key)
    dcg = sum(1 / math.log2(r + 1) for r in ranks)
    ideal = min(k, len(relevant_ids))
    idcg = sum(1 / math.log2(r + 1) for r in range(1, ideal + 1))
    return RetrievalMetrics(
        recall=len(ranks) / len(relevant_ids), precision=len(ranks) / k,
        hit_rate=float(bool(ranks)), reciprocal_rank=1 / ranks[0] if ranks else 0.0,
        ndcg=dcg / idcg,
    )


def mean_metrics(items: Sequence[RetrievalMetrics]) -> RetrievalMetrics:
    if not items:
        raise ValueError("No queries to average")
    return RetrievalMetrics(**{
        f.name: fmean(getattr(item, f.name) for item in items)
        for f in fields(RetrievalMetrics)
    })
```

### 4.6 主程序与合成数据

**`scripts/run_advanced_rag.py`**

```python
"""Day45 demo. All records are synthetic. No external chat API calls."""

import argparse
import os
import sys
from datetime import datetime

# Keep the CLI stable with macOS FAISS and PyTorch in the same process.
if __name__ == "__main__" and sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")


from src.llm.embedding import (
    EmbeddingConfig, FinancialDocument, TextEmbedder,
    build_demo_documents as day42_documents,
)
from src.llm.vector_store import SearchFilters
from src.rag_advanced.ranking import CrossEncoderReranker
from src.rag_advanced.retriever import AdvancedRetriever, RetrievalConfig

QUESTION = "为什么营业收入增长，归母净利润却下降？"
AS_OF = "2026-04-30T15:00:00+08:00"


def build_demo_documents() -> list[FinancialDocument]:
    # Separate issuer so Day42's forecast and today's results cannot be conflated.
    docs = day42_documents()
    records = [
        ("D001", "年度营业收入", "2025 年营业收入同比增长 18%。"),
        ("D002", "年度净利润", "2025 年归母净利润同比下降 12%。"),
        ("D003", "管理层经营分析", "原材料采购成本上涨导致毛利率下降，"
         "是增收但归母净利润下降的主要原因。"),
        ("D004", "股份回购计划", "公司拟以自有资金回购股份，金额上限为三亿元。"),
        ("D005", "经营现金流", "受客户回款延迟影响，经营现金流净额下降 25%。"),
        ("D006", "半年报", "2026 年上半年净利润增长的原因是原材料成本下降。"),
        ("D007", "资本开支", "公司将新增两条产线，预算总额为六亿元。"),
        ("D008", "风险提示", "汇率波动可能影响境外销售收入。"),
    ]
    for key, title, content in records:
        day = "2026-08-20" if key == "D006" else "2026-03-20"
        docs.append(FinancialDocument(
            document_id=key, stock_code="DEMO045", title=title, content=content,
            document_type="announcement", published_at=day + "T18:00:00+08:00",
            available_at=day + "T18:05:00+08:00", source="synthetic_day45",
        ))
    return docs


def build_retriever(
    device: str = "cpu", rerank: bool = True,
    config: RetrievalConfig = RetrievalConfig(),
) -> AdvancedRetriever:
    embedder = TextEmbedder(EmbeddingConfig(device=device))
    ranker = CrossEncoderReranker(device=device) if rerank else None
    return AdvancedRetriever(build_demo_documents(), embedder, ranker, config=config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", default=QUESTION)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--stock-code", default="DEMO045")
    parser.add_argument("--as-of", type=datetime.fromisoformat, default=AS_OF)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()
    try:
        filters = SearchFilters(stock_codes=(args.stock_code,), as_of=args.as_of)
        if not args.query.strip():
            raise ValueError("Query cannot be empty")
        config = RetrievalConfig(final_top_k=args.top_k)
        engine = build_retriever(args.device, not args.no_rerank, config)
        result = engine.search(args.query, filters=filters)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    print("Synthetic documents |", args.query, "|", args.as_of.isoformat())
    for name, hits in vars(result).items():
        print(f"\n{name} ({len(hits)})")
        for i, hit in enumerate(hits, 1):
            print(f"{i}. {hit.chunk_id} {hit.score:.5f} {hit.document.title}")
            if name == "final_hits":
                print("  ", hit.document.content)
    print("Reranked:", engine.reranker is not None and bool(result.fused_hits))


if __name__ == "__main__":
    main()
```

### 4.7 同口径对比实验

**`examples/day45_compare.py`**

```python
"""Compare four rankings without changing questions, cutoff or timestamps."""

import argparse
import os
import sys
from collections import defaultdict
from datetime import datetime

# Keep the CLI stable with macOS FAISS and PyTorch in the same process.
if __name__ == "__main__" and sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")


from scripts.run_advanced_rag import AS_OF, QUESTION, build_retriever
from src.llm.vector_store import SearchFilters
from src.rag_advanced.metrics import evaluate_ranking, mean_metrics

CASES = [
    (QUESTION, {"D001:0", "D002:0", "D003:0"}),
    ("公司股份回购计划金额是多少？", {"D004:0"}),
    ("经营现金流下降的原因是什么？", {"D005:0"}),
    ("新生产线预计要花多少钱？", {"D007:0"}),
    ("海外业务面临什么外汇风险？", {"D008:0"}),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()
    engine = build_retriever(args.device, not args.no_rerank)
    filters = SearchFilters(
        stock_codes=("DEMO045",), as_of=datetime.fromisoformat(AS_OF)
    )
    results = defaultdict(list)
    for query, relevant in CASES:
        trace = engine.search(query, filters=filters)
        stages = {
            "Dense": trace.dense_hits, "BM25": trace.sparse_hits,
            "Hybrid": trace.fused_hits,
        }
        if not args.no_rerank:
            stages["Rerank"] = trace.final_hits
        print(query)
        for stage, hits in stages.items():
            ids = [h.chunk_id for h in hits]
            print(stage, ids[:3])
            results[stage].append(evaluate_ranking(ids, relevant, k=3))
    print("method   Recall@3 Precision@3 Hit@3 MRR@3 NDCG@3")
    for stage, items in results.items():
        avg = mean_metrics(items)
        print(f"{stage:8} {avg.recall:.4f}   {avg.precision:.4f}      "
              f"{avg.hit_rate:.4f} {avg.reciprocal_rank:.4f} {avg.ndcg:.4f}")


if __name__ == "__main__":
    main()
```

### 4.8 工程扩展：让 Day 44 接收新证据

这里用一个明确标注的原文回显器代替在线生成。它只对本课的短文本逐条引用，不负责回答因果问题。检索、上下文装载、结构化校验和原文比对都走真实工程代码。

**`examples/day45_evidence.py`**

```python
"""Inspect real retrieval and Day44 citation checks without a chat API."""

import json
import os
import sys
from datetime import datetime

if __name__ == "__main__" and sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

from scripts.run_advanced_rag import AS_OF, QUESTION, build_retriever
from src.llm.rag import FinancialRAGEngine
from src.llm.vector_store import SearchFilters
from src.rag_advanced.metrics import evaluate_ranking


class EvidenceEcho:
    """Quote every selected chunk in this short synthetic corpus."""

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        claims = []
        for item in json.loads(user_prompt)["evidence"]:
            quote = item["content"]
            claims.append({
                "kind": "fact", "text": quote,
                "citations": [{"citation_id": item["citation_id"], "quote": quote}],
            })
        return json.dumps({
            "status": "partial", "claims": claims,
            "limitations": ["仅回显原文，用于验证引用链，不做因果推断。"],
        }, ensure_ascii=False)


def main() -> None:
    retriever = build_retriever()
    filters = SearchFilters(stock_codes=("DEMO045",),
                            as_of=datetime.fromisoformat(AS_OF))
    relevant = {"D001:0", "D002:0", "D003:0"}
    for k in (3, 4):
        engine = FinancialRAGEngine(
            retriever=retriever, generator=EvidenceEcho(),
            top_k=k, require_as_of=True,
        )
        result = engine.ask(QUESTION, filters=filters)
        ids = [e.document.document_id for e in result.evidence]
        metrics = evaluate_ranking(ids, relevant, k)
        print(f"K={k} recall={metrics.recall:.3f} "
              f"precision={metrics.precision:.3f} chars={result.context_chars}")
        for e in result.evidence:
            print(e.citation_id, e.document.document_id, e.document.content)


if __name__ == "__main__":
    main()
```

## 五、代码逐步解析

### 5.1 从正文到索引行

用教材测试里的“甲乙丙丁戊己庚”追踪一次 `split`。窗口为 4，重叠为 2，得到“甲乙丙丁”“丙丁戊己”“戊己庚”。最后一片长度 3，不能再机械地发一个只含“庚”的窗口。给每片配上原来的公司、标题和时间，重算内容指纹，使用 `len(chunks)` 作为当前向量行号。

这里要区分三种索引标识。`parent_id` 追溯原文，`document_id` 在本课表示具体的片段，`embedding_index` 只负责让 FAISS 行号与元数据对齐。Day 44 构造的 `S1` 则只在本次回答中有效。保存研究记录时不能单独存一个 `S1`。

### 5.2 看懂“先过滤，再召回”

以 D006 为例，它在 2026 年 8 月 20 日 18:00 发布，演示设定 18:05 入库。当天 18:04 搜索，正文虽然已经公开，本系统尚无权使用。筛选条件是

$$
t_{\rm published}\le t_{\rm available}\le t_{\rm as\ of}.
$$

时间全部携带时区。`SearchFilters` 接受股票代码元组、文档类型、`available_from` 和 `as_of`。Day 43 先选合格行，再在这些行上做精确搜索。若先取三条再过滤，前三条中混进两篇未来公告，就只剩一条，原来的第四、第五名再也没有机会进入本轮结果。

这里刻意让 `FinancialRetriever` 返回全部合格行，再取稠密分支的前若干名。BM25 使用完整合格集，所以它仍能召回向量榜前几名以外的片段。若调用者显式传入 `min_score`，它是两路共用的余弦硬门槛，可能把只靠关键词能找到的证据挡在外面。要测两路互补性，请先保持默认的 `None`。

### 5.3 哪些参数改变了哪一组候选

| 参数 | 默认值 | 改动前先问 |
|---|---:|---|
| `chunk_size / overlap` | 500 / 100 | 原因与指标是否在边界处被拆散？ |
| `dense_top_k / sparse_top_k` | 20 / 20 | 必需证据有没有进任一路的榜单？ |
| `rrf_k` | 60 | 需要强调单路头部名次，还是跨路共识？ |
| `dense_weight / sparse_weight` | 1 / 1 | 是否有独立样本支持对某一路加权？ |
| `candidate_top_k` | 30 | 证据是否在融合裁剪时丢失？ |
| `final_top_k` | 3 | 候选齐全时，最后能给生成器多少条？ |

本课的七条合格记录都能进前 30。把 30 调到 60 对开篇问题不会产生任何变化。命令行 `--top-k` 配置最终条数。通过 Day 44 接入时，调用方传入的 `top_k` 覆盖缺省最终条数，不能突破实际候选规模。

### 5.4 为什么输出中要保留两种分数

`Hit.score` 随当前阶段改变。`Hit.document.score` 一直是 Day 43 返回的余弦值。重排只能为已有候选按原序提供一列有限分数，不能提交新的文档。长度不符或包含 NaN、无穷值会报错。重新排序后，`retrieve` 返回的是按最终名次排列的原 `RetrievedDocument`。

因此，Day 44 看到的文档可能不按余弦降序排列。若调用方擅自按 `document.score` 再排序，便会抹掉融合和重排的结果。想调试阶段分数要调用 `search`，需要装载上下文则让 `FinancialRAGEngine` 调 `retrieve`。

### 5.5 成本与适用范围

设合格片段数为 $N$，向量维度为 $d$，不同查询词数为 $u$，合格文本不同词项计数表的总条目数为 $P$。精确向量扫描约 $O(Nd)$，结果排序约 $O(N\log N)$。当前 BM25 逐片检查查询词及求长度，计分约 $O(Nu+P)$，另有排序开销。对两路合计 $L$ 项、去重后 $U$ 项，RRF 约 $O(L+U\log U)$。

本课保存了全部向量与词频表，过滤时还可能构造临时精确索引。好处是每一步都能复查。若库扩充到数百万片，需要考虑分区、倒排表与可按时点查询的统计量，并验证近似索引的召回损失。直接调小 `dense_top_k` 不会消除本实现的全量向量扫描。

## 六、测试与验证

### 6.1 完整离线测试

测试用固定模型把未来半年报人为设为最相似的文本。这样即使机器没有网络，也可以稳定发现“先取 Top-K 再删未来信息”的错误。真实 FAISS、中文分词、过滤、融合、指标与 Day 44 校验都参与测试。

**`tests/test_rag_advanced.py`**

```python
"""Offline regression tests. Use real FAISS and jieba, no model downloads."""

import json
from dataclasses import replace
from datetime import datetime

import numpy as np
import pytest

from examples.day45_adaptive_weights import route
from examples.day45_time_audit import audit_retrieval
from scripts.run_advanced_rag import AS_OF, build_demo_documents
from src.llm.embedding import EmbeddingConfig, TextEmbedder
from src.llm.rag import FinancialRAGEngine
from src.llm.vector_store import SearchFilters
from src.rag_advanced.chunking import SlidingWindowChunker
from src.rag_advanced.metrics import evaluate_ranking, mean_metrics
from src.rag_advanced.ranking import BM25Retriever, reciprocal_rank_fusion, tokenize
from src.rag_advanced.retriever import AdvancedRetriever, RetrievalConfig

DOCS = build_demo_documents()
CURRENT = SearchFilters(
    stock_codes=("DEMO045",), as_of=datetime.fromisoformat(AS_OF)
)


class FakeModel:
    max_seq_length = 512

    def get_embedding_dimension(self) -> int:
        return 2

    def encode(self, texts: list[str], **kwargs) -> np.ndarray:
        # Force the unavailable half-year report to be the closest match.
        return np.array([
            [1.0, 0.0] if "半年报" in t or t.startswith("为这个") else [0.6, 0.8]
            for t in texts
        ], dtype=np.float32)


class Reverse:
    def score(self, query, hits):
        return list(range(len(hits)))


def build(docs=DOCS, ranker=None, **options) -> AdvancedRetriever:
    encoder = TextEmbedder(EmbeddingConfig(), model=FakeModel())
    return AdvancedRetriever(docs, encoder, ranker, config=RetrievalConfig(**options))


def test_chunk_overlap():
    doc = replace(DOCS[0], content="甲乙丙丁戊己庚")
    chunks = SlidingWindowChunker(4, 2).split([doc])
    assert [(c.start, c.end) for c in chunks] == [(0, 4), (2, 6), (4, 7)]
    for c in chunks:
        assert c.row.content == doc.content[c.start:c.end]
        assert c.row.available_at == doc.available_at


@pytest.mark.parametrize("length,count", [(1, 1), (500, 1), (501, 2), (900, 2)])
def test_chunk_boundaries(length, count):
    doc = replace(DOCS[0], content="字" * length)
    assert len(SlidingWindowChunker().split([doc])) == count


@pytest.mark.parametrize("size,overlap", [(0, 0), (2, -1), (2, 2)])
def test_invalid_window(size, overlap):
    with pytest.raises(ValueError):
        SlidingWindowChunker(size, overlap)


def test_duplicate_ids():
    with pytest.raises(ValueError, match="Duplicate"):
        build(DOCS + DOCS)


def test_empty_corpus():
    with pytest.raises(ValueError):
        build([])


def test_tokenize():
    assert tokenize("600519.SH 2025Q3 ROE 1.25") == [
        "600519.sh", "2025q3", "roe", "1.25"
    ]


def test_filter_before_top_k():
    engine = build(dense_top_k=1)
    assert engine.search("半年报").dense_hits[0].chunk_id == "D006:0"
    result = engine.search("半年报", filters=CURRENT)
    assert len(result.dense_hits) == 1
    for stage in vars(result).values():
        assert all(h.chunk_id != "D006:0" for h in stage)
        assert all(h.document.stock_code == "DEMO045" for h in stage)


def test_future_does_not_change_idf_or_ranking():
    old = [d for d in DOCS if d.document_id != "D006"]
    query = "原材料成本下降"
    expected = build(old).search(query, filters=CURRENT).sparse_hits
    assert expected
    assert build(DOCS).search(query, filters=CURRENT).sparse_hits == expected


def test_time_boundary():
    at = datetime.fromisoformat("2026-03-20T10:05:00+00:00")
    engine = build()
    assert engine.search("回购", filters=replace(CURRENT, as_of=at)).final_hits
    before = replace(CURRENT, as_of=at.replace(minute=4))
    assert not engine.search("回购", filters=before).final_hits


def test_day42_and_type_filters():
    filters = SearchFilters(stock_codes=("DEMO005",), document_types=("announcement",))
    docs = build().retrieve("回购", top_k=2, filters=filters)
    assert [d.document_id for d in docs] == ["DOC005:0"]
    assert not build().retrieve("回购", top_k=2,
                                filters=replace(filters, document_types=("news",)))


def test_naive_timestamp():
    with pytest.raises(ValueError):
        SearchFilters(as_of=datetime(2026, 1, 1))


def test_bm25_no_match():
    assert not build().search("ZXY999", filters=CURRENT).sparse_hits
    with pytest.raises(ValueError):
        BM25Retriever([], b=1.5)


def test_rrf_math_and_duplicate():
    a, b, c, d = build().search("回购").dense_hits[:4]
    hits = reciprocal_rank_fusion([[a, b, c], [c, a, d, d]])
    assert [h.chunk_id for h in hits] == [h.chunk_id for h in (a, c, b, d)]
    assert hits[0].score == pytest.approx(1 / 61 + 1 / 62)
    assert hits[-1].score == pytest.approx(1 / 63)


def test_weight_zero():
    r = build(dense_weight=0).search("ZXY999")
    assert r.dense_hits and not r.final_hits


@pytest.mark.parametrize("weights", [[1], [0, 0], [1, -1], [1, float("nan")]])
def test_bad_weights(weights):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[], []], weights=weights)


def test_rerank_bounded_by_candidates():
    result = build(ranker=Reverse(), candidate_top_k=4).search("回购")
    assert result.final_hits[0].chunk_id == result.fused_hits[-1].chunk_id
    assert len(result.final_hits) == 3
    assert result.final_hits[0].score == 3
    assert result.final_hits[0].document.score <= 1


@pytest.mark.parametrize("bad", [[], [float("inf")]])
def test_invalid_reranker(bad):
    class Bad:
        def score(self, query, hits):
            return bad

    with pytest.raises(ValueError, match="reranker"):
        build(DOCS[:1], Bad()).search("回购")


def test_threshold_and_invalid_input():
    engine = build()
    assert not engine.retrieve("回购", filters=CURRENT, top_k=3, min_score=0.9)
    with pytest.raises(ValueError):
        engine.search(" ")
    with pytest.raises(ValueError):
        engine.search("回购", top_k=0)


def test_day44_engine():
    class Extract:
        def generate(self, *, system_prompt: str, user_prompt: str) -> str:
            item = json.loads(user_prompt)["evidence"][0]
            text = item["content"]
            return json.dumps({
                "status": "answered", "limitations": [],
                "claims": [{"kind": "fact", "text": text, "citations": [
                    {"citation_id": item["citation_id"], "quote": text}
                ]}],
            })

    rag = FinancialRAGEngine(
        retriever=build(ranker=Reverse()), generator=Extract(), require_as_of=True
    )
    result = rag.ask("回购", filters=CURRENT)
    assert result.answer.claims[0].citations[0].quote == result.evidence[0].document.content
    assert result.evidence[0].citation_id == "S1"
    assert result.retrieved_count == 5


def test_duplicate_and_short_ranking():
    m = evaluate_ranking(["A", "A", "C"], {"A", "C"}, 5)
    assert m.recall == 1 and m.precision == 0.4
    assert m.ndcg == pytest.approx(1.5 / (1 + 1 / np.log2(3)))
    assert evaluate_ranking(["X", "A"], {"A"}, 1).reciprocal_rank == 0


def test_mean_metrics():
    items = [evaluate_ranking(list(ids), set("ACE")) for ids in ("ABCDE", "BDACE")]
    assert mean_metrics(items).reciprocal_rank == pytest.approx(2 / 3)
    assert items[1].ndcg == pytest.approx(0.61829, abs=1e-5)
    with pytest.raises(ValueError):
        mean_metrics([])
    with pytest.raises(ValueError):
        evaluate_ranking([], set())


def test_adaptive_weights():
    cfg = RetrievalConfig()
    assert route("查600519.SH的PE", cfg)[1].sparse_weight == 1.4
    assert route("什么原因", cfg)[1].dense_weight == 1.4
    assert route("为什么营业收入下滑", cfg)[0] == "balanced"


def test_audit():
    docs = build().retrieve("半年报", top_k=1)
    bad = replace(docs[0], stock_code="OTHER")
    issues = audit_retrieval([bad, bad], CURRENT)
    assert {i.issue_type for i in issues} == {"duplicate", "stock_mismatch", "future_data"}
    with pytest.raises(ValueError):
        audit_retrieval([], SearchFilters())
```

### 6.2 如何复验

```bash
source .venv/bin/activate
python -m pytest -q tests/test_rag_advanced.py
python -m pytest -q
python -m scripts.run_advanced_rag --no-rerank \
  --stock-code DEMO005 --query "回购金额"
python -m scripts.run_advanced_rag --no-rerank \
  --as-of "2026-04-30T15:00:00+08:00" --query "净利润增长的原因是什么"
python -m scripts.run_advanced_rag --no-rerank \
  --as-of "2026-09-01T15:00:00+08:00" --query "净利润增长的原因是什么"
python -m scripts.run_advanced_rag --top-k 7
python -m examples.day45_compare --no-rerank
python -m examples.day45_compare
python -m examples.day45_evidence
```

预期不变量如下。股票 DEMO005 应返回 Day 42 的 `DOC005:0`，金额是两亿元。DEMO045 的回购上限是三亿元，两家公司不可混用。四月底所有阶段都不得出现 `D006:0`。九月这条半年报进入可选集合，是否名列第一仍由问题和模型决定。禁用重排时，最终榜单应为融合结果的前缀。

下列两条命令用于**故意触发错误**。第一条时间没有时区，第二条请求零条结果。期望两者都拒绝执行，不应该自动改成当前时间或默认的三条。

```bash
python -m scripts.run_advanced_rag --as-of "2026-04-30T15:00:00"
python -m scripts.run_advanced_rag --top-k 0
```

### 6.3 本机运行记录

本次在 macOS、Python 3.14.0、CPU 上运行。关键版本为 FAISS CPU 1.16.1、jieba 0.42.1、sentence-transformers 6.3.0、PyTorch 2.15.0。Day 45 有 32 项离线测试，项目全量 264 项通过。joblib 探测物理核数时产生一条警告，回退到逻辑核数。单元测试使用替身，下面的排名来自另行执行的真实 BGE 向量与交叉编码模型。

五个问题固定股票和研究时间。第一题标注三个相关 ID，其余四题各一个。每种方法先在每题上计算指标，再按问题等权平均。检索被截在第 3 位，无命中不能从分母里删掉。

| 方法 | Recall@3 | Precision@3 | Hit@3 | MRR@3 | NDCG@3 |
|---|---:|---:|---:|---:|---:|
| Dense | 1.0000 | 0.4667 | 1.0000 | 1.0000 | 1.0000 |
| BM25 | 0.8000 | 0.4000 | 0.8000 | 0.7000 | 0.7262 |
| RRF 融合 | 1.0000 | 0.4667 | 1.0000 | 0.9000 | 0.9262 |
| 融合后重排 | 0.9333 | 0.4000 | 1.0000 | 1.0000 | 0.9531 |

**先解释最反直觉的一列。** Dense 找全了所有相关片段，精确率却只有 0.4667。原因是五题共提供 $5\times3=15$ 个位置，标签仅覆盖 $3+1+1+1+1=7$ 个位置。按本次标注，能达到的宏平均 Precision@3 上限就是 $7/15$。

**再看第一题的证据流。** 下表只列与诊断相关的四条记录。括号内是各阶段分数，横向要比较名次。

| 片段 | Dense | BM25 | RRF | 重排 |
|---|---|---|---|---|
| D001 营收 | 3 (0.60430) | 1 (6.80601) | 1 (0.03227) | 4 (0.16868) |
| D002 利润 | 2 (0.70621) | 2 (4.00038) | 3 (0.03226) | 2 (0.94811) |
| D003 主因 | 1 (0.71233) | 3 (2.86308) | 2 (0.03227) | 1 (0.99849) |
| D005 现金流 | 4 (0.56322) | 4 (0.82257) | 4 (0.03125) | 3 (0.65730) |

D001 和 D003 的 RRF 分数完全相同，ID 打破平局。重排把原因放到最前，也把 D001 移到第四。这说明逐对打分偏好与整组证据的覆盖目标可能不一致。只看命中率会完全错过这个问题。

**第三题暴露了另一种取舍。** 对“经营现金流下降的原因是什么”，RRF 把 D003 排在 D005 前，重排把 D005 恢复到第一。第四题“新生产线预计要花多少钱”在这次分词下 BM25 返回空表，Dense 找到了资本开支记录。定位问题时应读逐题输出，避免只挑一种方法的平均分。

### 6.4 一个可以当场复现的优化

保留模型、问题、候选和标注不变，只把 `FinancialRAGEngine.top_k` 从 3 改到 4。`examples.day45_evidence` 使用 Day 44 实际放入上下文的 ID 重新算分。下面是本次输出中的关键行。

```text
K=3 recall=0.667 precision=0.667 chars=801
S1 D003:0 原材料采购成本上涨导致毛利率下降，是增收但归母净利润下降的主要原因。
S2 D002:0 2025 年归母净利润同比下降 12%。
S3 D005:0 受客户回款延迟影响，经营现金流净额下降 25%。

K=4 recall=1.000 precision=0.750 chars=1061
```

第二轮前三条不变，增加了 `S4 D001:0`，原文是“2025 年营业收入同比增长 18%。”多花 260 个序列化字符，找回了缺少的指标。这里量的是字符数，不是计费 Token。若预算只够放三条，再多检索一条也未必有帮助。这时可以回到融合榜，或在独立验证集上测试不同的重排策略。

这一轮五道合成问题中，Dense 已经表现很好，不能声称混合检索必然更优。上面的 K=4 是对已观察问题的诊断性改动，尚未经过独立样本验证。今后应冻结标注，按时间或公司留出问题，分别记录多证据覆盖、延迟和上下文占用。

### 6.5 失败时从哪一步开始查

| 现象 | 排查与处理 |
|---|---|
| `No module named faiss` 或 `jieba` | 核对 `python -m pip --version` 指向项目环境，按独立依赖文件安装 |
| 离线模式找不到权重 | 先取消 `HF_HUB_OFFLINE`，联网缓存两套权重。`--no-rerank` 仍需要向量模型 |
| FAISS 与模型共用进程时退出 | 本机首次真实推理曾异常退出。macOS 演示入口在导入前为未配置的 `OMP_NUM_THREADS` 设置 1。嵌入其他进程时可在启动前显式设置并复验 |
| 单测正常，全量测试在 LightGBM 处退出 | 本机调整新增测试的收集顺序后恢复。分开执行两组测试可帮助判断原生库加载次序的影响，根因尚未证明 |
| 未来公告没有出现在输出，历史分数却变了 | 对比加入未来公告前后的完整 BM25 列表，检查 IDF 和平均长度的计算范围 |
| 融合榜含证据，最终结果没有 | 逐项检查候选上限、重排位置、输入截断、最终条数以及上下文跳过数 |
| 召回高却反复引用同一段 | 检查重叠窗口和父文档 ID。片段 ID 去重不能消除相邻窗口的语义重复 |


## 七、今日练习题

建议先遮住下一节。前三题用纸笔，后两题在工程根目录运行。

### 练习一　窗口到底节省了什么

一份财报有 12,000 个字符，不含空白窗口。方案 A 用 500 字符窗口、100 字符重叠。方案 B 用 1,000 字符窗口、200 字符重叠。求两者的片段数、末片区间、512 维 float32 向量占用。若模型上限为 512 Token，为什么不能直接选省空间的方案？

### 练习二　手算 RRF 的翻转条件

Dense 排名 A、B、C，BM25 排名 C、A、D。取 $k=60$，先计算等权分数。再令 Dense 权重为 1，BM25 权重为 $w$，求 C 超过 A 的临界条件。为什么 BM25 权重从 1 提到 1.4 仍可能没有改变第一名？

### 练习三　指标诊断

相关集合为 A、C、E。两份排名分别为 A、B、C、D、E 与 B、D、A、C、E。计算两者的 Recall@5、Precision@5、Hit@5、RR@5 和 NDCG@5。再把第一份改成 A、A、C、D、E，说明第二个 A 如何计分。

### 练习四　工程扩展：根据查询设置融合权重

编写可执行的查询路由器。股票代码、报告期、财务指标倾向关键词分支，原因类问题倾向语义分支，混合意图与无法判断的查询使用平衡权重。要求不改写共享配置，返回对象能直接传给本课的 `build_retriever`。用“为什么营业收入下降”检查冲突规则。

### 练习五　工程扩展：历史研究的证据审计

研究时点为北京时间 2026 年 2 月 1 日 15:00。同一公司的三篇公告如下。编写独立于检索器的审计函数，检测未来记录、错股票、重复片段和可得时间早于公开时间的异常。指出用报告期代替可得时间会发生什么。

| 记录 | 报告期 | 可得时间（北京时间） |
|---|---|---|
| A | 2025Q3 | 2025-10-28 18:00 |
| B | 2025Q4 | 2026-03-20 18:00 |
| C | 2026Q1 | 2026-04-25 18:00 |

## 八、完整参考答案与解析

### 8.1 窗口、存储与截断

A 的步长 400，B 的步长 800。分别代入窗口公式。

$$
N_A=1+\lceil11500/400\rceil=30,\qquad
N_B=1+\lceil11000/800\rceil=15.
$$

末片从 $(N-1)S$ 开始。A 为 `[11600, 12000)`，B 为 `[11200, 12000)`。每个向量占 $512\times4=2048$ 字节，两种方案纯向量分别为 61,440 字节和 30,720 字节，即 60 KiB 与 30 KiB。这里没有计入索引副本、正文和词项表。

A 更容易单独命中某项指标，代价是同一事件可能占多个位置。B 更有机会把原因与上下文放在一起，但超过模型窗口的尾部不会参与编码。如果研究结论恰好写在末尾，实际效果可能更差。先用真实分词器测长度分布，再标注边界附近的问题。比较时按原文证据区间重新映射标签，避免拿 A 的片段编号给 B 打分。

### 8.2 一条关键词命中需要多大权重

| 文档 | 等权计算 | 结果 |
|---|---|---:|
| A | $1/61+1/62$ | 0.032522 |
| B | $1/62$ | 0.016129 |
| C | $1/63+1/61$ | 0.032266 |
| D | $1/63$ | 0.015873 |

顺序为 A、C、B、D。因为 A 在两路都靠前，C 仅在 BM25 领先一位。若要求 C 得分严格超过 A，

$$
\frac1{63}+\frac w{61}>\frac1{61}+\frac w{62}
\quad\Longrightarrow\quad
w>\frac{1/61-1/63}{1/61-1/62}=\frac{124}{63}\approx1.9683.
$$

所以只提高到 1.4 不够。这个结论固定了 Dense 权重为 1。若像练习四那样同时把 Dense 降到 0.6，两路权重比变为 $1.4/0.6\approx2.33$，此时 C 可以领先。推导也说明了为什么必须连同具体榜单一起报告权重。

### 8.3 找全不代表好读

两个方案都命中 3 条，所以 Recall 为 1，Precision 为 0.6，Hit 为 1。第一条相关证据分别在第 1 和第 3 位，RR 为 1 和 1/3。若视作两个等权查询，平均后 MRR 为 2/3。

$$
IDCG=1+1/\log_2 3+1/\log_2 4\approx2.13093.
$$

$$
DCG_1=1+1/\log_2 4+1/\log_2 6\approx1.88685.
$$

$$
DCG_2=1/\log_2 4+1/\log_2 5+1/\log_2 6\approx1.31753.
$$

除以 IDCG 得到 0.88546 和 0.61829。第一份排名的第二位从 B 换成重复的 A 时，该位置仍得 0 分，后面的 C 和 E 仍在第 3、5 位，所以五个指标都不变。若先对列表去重再算，后续名次就被人为提前了。第六节测试还覆盖了不足 K 条的返回结果。

### 8.4 自适应融合的完整实现

**`examples/day45_adaptive_weights.py`**

```python
"""Exercise 4: a transparent heuristic, not a learned router."""

import re
from dataclasses import replace

from src.rag_advanced.retriever import RetrievalConfig

EXACT = re.compile(
    r"(?<![A-Z0-9])(?:[0-9]{6}(?:.(?:SH|SZ|BJ))?|20[0-9]{2}Q[1-4]|"
    r"ROE|EPS|PE|PB)(?![A-Z0-9])|20[0-9]{2}年|第[一二三四]季度|"
    r"归母净利润|扣非净利润|营业收入", re.I
)
SEMANTIC = re.compile("为什么|原因|影响|如何|是否|意味着")


def route(query: str, config: RetrievalConfig) -> tuple[str, RetrievalConfig]:
    if not query.strip():
        raise ValueError("Empty query")
    exact = bool(EXACT.search(query))
    semantic = bool(SEMANTIC.search(query))
    if exact == semantic:
        return "balanced", replace(config, dense_weight=1.0, sparse_weight=1.0)
    if exact:
        return "exact", replace(config, dense_weight=0.6, sparse_weight=1.4)
    return "semantic", replace(config, dense_weight=1.4, sparse_weight=0.6)


def main() -> None:
    for query in ("600519.SH 2025Q3 归母净利润", "为什么公司盈利能力变差了？",
                  "公司经营情况", "为什么营业收入下降？"):
        label, cfg = route(query, RetrievalConfig())
        print(query, label, cfg.dense_weight, cfg.sparse_weight)


if __name__ == "__main__":
    main()
```

```bash
python -m examples.day45_adaptive_weights
```

本机输出如下，末两列依次为 Dense 和 BM25 权重。

```text
600519.SH 2025Q3 归母净利润 exact 0.6 1.4
为什么公司盈利能力变差了？ semantic 1.4 0.6
公司经营情况 balanced 1.0 1.0
为什么营业收入下降？ balanced 1.0 1.0
```

关键是先分别判断两种意图，再处理冲突。最后一题同时有“为什么”和“营业收入”，如果命中一个条件就提前返回，很容易把混合查询强行分到某一路。`replace` 产生新配置，保留原来的候选上限。把 `route` 返回的第二个值作为 `build_retriever(config=cfg)` 的参数即可用于单次实验。

这组固定模式用有限长度的匹配扫描查询，运行成本随查询长度近似线性增长。在线服务不能每次路由都重新加载模型。可以复用一次检索的 `dense_hits` 与 `sparse_hits`，用新权重调用 `reciprocal_rank_fusion`，若候选改变再重排。上线前应在独立问题集上验证错误路由的代价。

### 8.5 时间审计的完整实现

只有 A 可用。B 对应的会计期间已经结束，但研究者当时还读不到年报。把 2025 年 12 月 31 日当作 B 的可得日期，会让二月的研究使用三月才发布的信息。

**`examples/day45_time_audit.py`**

```python
"""Exercise 5: independently audit returned evidence, including duplicates."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from src.llm.rag import RetrievedDocument
from src.llm.vector_store import SearchFilters
from src.llm.vector_store.models import parse_timestamp


@dataclass(frozen=True)
class AuditIssue:
    chunk_id: str
    issue_type: str


def audit_retrieval(
    hits: Sequence[RetrievedDocument], filters: SearchFilters
) -> list[AuditIssue]:
    if filters.as_of is None:
        raise ValueError("Historical audit requires as_of")
    seen = set()
    allowed = None if filters.stock_codes is None else set(filters.stock_codes)
    issues = []
    for doc in hits:
        key = doc.document_id
        if key in seen:
            issues.append(AuditIssue(key, "duplicate"))
        seen.add(key)
        if allowed is not None and doc.stock_code not in allowed:
            issues.append(AuditIssue(key, "stock_mismatch"))
        available = parse_timestamp(doc.available_at)
        if available > filters.as_of:
            issues.append(AuditIssue(key, "future_data"))
        if available < parse_timestamp(doc.published_at):
            issues.append(AuditIssue(key, "invalid_time_order"))
    return issues


def main() -> None:
    filters = SearchFilters(
        stock_codes=("DEMO045",),
        as_of=datetime.fromisoformat("2026-02-01T15:00:00+08:00"),
    )
    docs = []
    for key, day in zip("ABC", ("2025-10-28", "2026-03-20", "2026-04-25"),
                        strict=True):
        at = day + "T18:00:00+08:00"
        docs.append(RetrievedDocument(
            document_id=key + ":0", stock_code="DEMO045", title="模拟公告",
            content="教学记录", document_type="announcement",
            published_at=at, available_at=at, source="synthetic", score=0.8,
        ))
    for issue in audit_retrieval(docs, filters):
        print(issue.chunk_id, issue.issue_type)
    valid = [d for d in docs if not audit_retrieval([d], filters)]
    assert not audit_retrieval(valid, filters)
    print("Valid:", [doc.document_id for doc in valid])


if __name__ == "__main__":
    main()
```

```bash
python -m examples.day45_time_audit
```

本机输出如下。

```text
B:0 future_data
C:0 future_data
Valid: ['A:0']
```

整批扫描时用集合识别重复 ID，多个异常可同时上报。示例中的逐条筛选只为展示三篇不同公告的时间资格，**重复检测必须对整批执行**。时间戳无法解析或没有时区时直接报错，不能猜测为本地时间。若有 $N$ 条记录和 $S$ 个许可代码，哈希表平均条件下时间与额外空间均为 $O(N+S)$。

审计函数只覆盖题目指定的四类异常。它不会证明数据供应商保留了历史版本。若文本被后来的修订覆盖，仍需按版本的实际可得时间分开存储。预训练模型也可能含有研究日之后的知识。

## 九、今日总结与验收

### 9.1 五个要点

1. **切片定义检索单元。** 保留父 ID 和偏移，才能判断漏掉的是整份公告还是跨边界的一句话。
2. **召回是有条件的。** 先限定股票、类型、可得时间，再计算向量名次与 BM25 统计量。
3. **RRF 融合的是位置。** 单路分数的尺度不再支配结果，但原始分差也被舍弃了。
4. **重排只能在候选内工作。** 优先回答“哪条最相关”有时会牺牲“整组事实是否齐全”。
5. **从候选追到最终引用。** 把 Recall、Precision、Hit、MRR 和 NDCG 与逐题证据、上下文成本一起看。

### 9.2 今天的工程能力与量化边界

`quant_ml` 已能把带时间戳的正文切成片段，追踪两路召回与最终引用，复核“营收、利润、原因”是否共同出现。将来把这些证据交给金融事件分析模块时，建议保存原文版本、实际可得时刻、问题、候选 ID、最终引用和模型配置，方便复查。

即使利润变化被准确提取，也不能由此推出股价方向。研究任何文本因子，都要对齐最早可交易时刻，处理公告修订、重复新闻、股票池变化和数据质量，再使用第二阶段的时间划分、样本外检验与含成本回测。**这堂课验证了检索能力，没有证明股票收益预测能力。**

### 9.3 自查清单

- [ ] 能手算窗口个数与末片位置，重叠不会多发尾片。
- [ ] 能解释单篇词频、文档频率和平均长度各自影响哪一项。
- [ ] 能从四张榜单指出营收证据在哪一步落到第四。
- [ ] 四月底查不到 D006，九月可以进入候选，旧语料 DEMO005 仍能检索。
- [ ] 能复现关闭和开启重排的对比，并解释为什么不存在固定胜者。
- [ ] 能在 Day 44 的最终证据里定位 S4，区分引用正确与回答完整。
- [ ] 能运行测试和两道编程题，说明假模型测试与真实推理各验证了什么。

**今天最重要的一句话：先找到证据最后出现的那一步，再决定该改哪一行代码。**

### 9.4 下一课

Day 46 · 文档解析。我们将从 PDF、网页、Markdown、财报表格和公告中提取正文与元数据，处理清洗和原文定位，让今天的检索器接收真实文档。
