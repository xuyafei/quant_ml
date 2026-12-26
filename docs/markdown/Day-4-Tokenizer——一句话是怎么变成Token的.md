# Day 4：Tokenizer——一句话是怎么变成 Token 的

昨天 Day3 我们解决了一个问题：

```
文字
↓
Token ID
↓
Embedding
↓
向量
```

今天继续往前走一步，专门研究：

**Tokenizer 到底怎么把一句人类语言，切成模型能处理的 Token。**

这是进入 Transformer 之前必须搞清楚的一环。

今天仍然按照：

理论 + 实践 + 升级版实验 + 量化联系 + 作业答案

来讲。

---

## 一、为什么需要 Tokenizer

假设一句话：

> 我喜欢人工智能

模型不能直接处理字符。

它需要先变成：

```
Token
↓
Token ID
```

比如可能变成：

- 我
- 喜欢
- 人工智能

甚至可能是别的切法。

所以：

**Tokenizer 的任务，就是把原始文本切成模型定义好的基本单位。**

---

## 二、Token 不一定等于“词”

这是今天最重要的第一个概念。

很多人会把：

```
Token = 单词
```

这是不准确的。

例如英文：

> unbelievable

可能被切成：

- un
- believ
- able

中文：

> 人工智能

有的 tokenizer 可能切成：

- 人工
- 智能

有的可能切得更碎。

所以 Token 可以是：

- 一个字
- 一个词
- 词的一部分
- 标点符号
- 数字的一部分

本质上：

> Token 是模型词表里的最小表示单位。

---

## 三、为什么不直接一个字一个 Token

中文似乎很适合逐字切分。

例如：

> 我喜欢量化投资

变成：

- 我
- 喜
- 欢
- 量
- 化
- 投
- 资

当然可以。

但问题是效率低。

例如：

> 人工智能

如果模型经常见到这个词，那么把它作为一个整体 Token：

`人工智能`

比拆成：

- 人
- 工
- 智
- 能

更高效。

但如果词表全是完整词，又会产生另一个问题：

**词表巨大。**

所以现实中的 tokenizer 要做平衡：

- 词表大小
- 文本长度
- 覆盖能力

---

## 四、Tokenizer 的核心目标

它要解决三个问题：

1. 怎么切
2. 切完怎么编号
3. 怎么还原

也就是：

```
文本
↓ encode
Token IDs
↓ decode
文本
```

例如：

> 我喜欢量化

可能：

```
encode
↓
[123, 456, 789]

再：
decode
↓
我喜欢量化
```

---

## 五、词表 Vocabulary 是什么

假设词表：

| ID | Token |
|----|-------|
| 0 | [PAD] |
| 1 | [UNK] |
| 2 | 我 |
| 3 | 喜欢 |
| 4 | 量化 |
| 5 | 股票 |
| 6 | 投资 |

那么：

> 我 喜欢 量化

就变成：

```
[2, 3, 4]
```

这里：

```
Token
↓
Vocabulary
↓
Token ID
```

所以 tokenizer 本身非常依赖：

**Vocabulary**

---

## 六、最简单的 Tokenizer：空格切分

比如英文：

> I love AI

可以直接：

```python
text.split()
```

得到：

```python
["I", "love", "AI"]
```

然后建立词表：

```python
vocab = {
    "I": 0,
    "love": 1,
    "AI": 2
}
```

于是：

```
I love AI
↓
[0, 1, 2]
```

但现实语言明显没这么简单。

---

## 七、未知词问题

假设词表只有：

- 股票
- 量化
- 基金

用户输入：

> 量化交易

而：

`交易`

不在词表里。

怎么办？

早期常见做法：

`[UNK]`

即 Unknown。

于是：

```
量化交易
↓
量化 + [UNK]
```

问题是信息损失很大。

---

## 八、现代 Tokenizer 为什么喜欢“子词”

所以出现了：

**Subword Tokenization**

子词切分。

例如：

> quantization

可能切成：

- quant
- ization

一个词没见过没关系，只要组成它的子词见过。

这样：

- 既能控制词表大小
- 又能处理新词

这就是现代 LLM tokenizer 的核心思想。

---

## 九、常见 Tokenizer 算法

你以后会经常看到三个词：

- BPE
- WordPiece
- SentencePiece

不用今天死记算法细节。

先知道它们都是：

> 通过统计规律，自动学习如何把文本切成子词 Token。

---

## 十、BPE 是什么

BPE：

**Byte Pair Encoding**

核心思路特别直观。

一开始非常碎：

```
l o w
l o w e r
```

然后统计哪些字符组合最常一起出现。

比如：

`l + o`

经常出现。

就合成：

`lo`

再统计：

`lo + w`

经常出现。

继续合成：

`low`

最后得到常见子词。

所以：

```
频繁出现的组合
↓
逐步合并
↓
形成 Token
```

---

## 十一、SentencePiece 的特点

SentencePiece 很常见。

它一个重要特点：

**不要求预先做传统分词。**

直接处理原始文本。

特别适合：

- 中文
- 日文
- 多语言

所以很多大模型都使用类似思路。

---

## 十二、今天第一个实践：自己写最简单 Tokenizer

创建：`day4_simple_tokenizer.py`

代码：

```python
text = "我 喜欢 量化 投资"

tokens = text.split()

print("Tokens:")
print(tokens)

vocab = {}

for token in tokens:
    if token not in vocab:
        vocab[token] = len(vocab)

print("\nVocabulary:")
print(vocab)

token_ids = [
    vocab[token]
    for token in tokens
]

print("\nToken IDs:")
print(token_ids)
```

运行：

```bash
python day4_simple_tokenizer.py
```

你应该看到类似：

```
Tokens:
['我', '喜欢', '量化', '投资']

Vocabulary:
{'我': 0, '喜欢': 1, '量化': 2, '投资': 3}

Token IDs:
[0, 1, 2, 3]
```

---

## 十三、实现 decode

继续增加：

```python
id_to_token = {
    idx: token
    for token, idx in vocab.items()
}

decoded_tokens = [
    id_to_token[idx]
    for idx in token_ids
]

decoded_text = " ".join(decoded_tokens)

print("\nDecoded:")
print(decoded_text)
```

于是完整流程：

```
文本
↓
Tokenizer
↓
Token
↓
ID
↓
decode
↓
文本
```

---

## 十四、今天第二个实践：加入 [UNK]

创建：`day4_unknown_token.py`

```python
vocab = {
    "[UNK]": 0,
    "我": 1,
    "喜欢": 2,
    "量化": 3,
    "股票": 4,
}

text = [
    "我",
    "喜欢",
    "人工智能"
]

token_ids = []

for token in text:

    if token in vocab:
        token_ids.append(
            vocab[token]
        )
    else:
        token_ids.append(
            vocab["[UNK]"]
        )

print(token_ids)
```

输出：

```
[1, 2, 0]
```

因为：

`人工智能`

不在词表。

所以变成：

`[UNK]`

这也解释了为什么现代模型必须使用子词 tokenizer。

---

## 十五、真正的大模型 Tokenizer

今天我们不能只玩自己写的 tokenizer。

要开始用真实工具。

安装：

```bash
pip install transformers sentencepiece
```

然后创建：`day4_hf_tokenizer.py`

代码：

```python
from transformers import AutoTokenizer

model_name = "bert-base-chinese"

tokenizer = AutoTokenizer.from_pretrained(
    model_name
)

text = "我喜欢人工智能和量化投资"

tokens = tokenizer.tokenize(text)

token_ids = tokenizer.encode(
    text,
    add_special_tokens=True
)

print("原始文本:")
print(text)

print("\nTokens:")
print(tokens)

print("\nToken IDs:")
print(token_ids)

print("\nDecode:")
print(
    tokenizer.decode(token_ids)
)
```

第一次运行会下载模型 tokenizer 文件。

---

## 十六、重点观察中文

你可以尝试：

```python
texts = [
    "我喜欢人工智能",
    "量化投资",
    "贵州茅台",
    "600519",
    "PE",
    "ROE",
    "Momentum",
]

for text in texts:

    print("\n----------------")

    print("原文:", text)

    print(
        "Token:",
        tokenizer.tokenize(text)
    )

    print(
        "Token IDs:",
        tokenizer.encode(text)
    )
```

这个实验非常重要。

因为你会看到：

**不同类型的量化数据，在 tokenizer 眼里其实完全不同。**

---

## 十七、量化里一个非常现实的问题

比如：

> 贵州茅台

Tokenizer 可能拆成若干 Token。

股票代码：

> 600519.SH

也可能切成：

- 600
- 519
- .
- SH

甚至其他形式。

这会影响：

- 新闻理解
- 公告分析
- 股票实体识别
- RAG

以后如果我们做量化 Agent，输入：

> 分析 600519.SH 最近公告

Tokenizer 是第一层处理。

---

## 十八、特殊 Token

现代模型通常还有特殊 Token。

例如：

- `[CLS]`
- `[SEP]`
- `[PAD]`
- `[MASK]`

不同模型不一样。

例如 BERT：

```
[CLS]
我
喜
欢
AI
[SEP]
```

这些特殊 Token 并不是普通文字。

它们承担特殊作用。

---

## 十九、Padding 是什么

假设两句话：

> 我喜欢量化

和：

> 我非常喜欢量化投资和人工智能

长度不同。

但神经网络 Batch 计算通常要求：

**相同长度**

于是短句需要补：

`[PAD]`

例如：

```
我 喜欢 量化 [PAD] [PAD]
```

---

## 二十、Truncation 是什么

如果一句话特别长：

`10000 Token`

但模型最大只支持：

`512 Token`

怎么办？

截断：

**Truncation**

所以：

```
长文本
↓
截断
↓
固定最大长度
```

---

## 二十一、今日实践升级版：Batch Tokenization

创建：`day4_batch_tokenizer.py`

代码：

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "bert-base-chinese"
)

texts = [
    "我喜欢量化",
    "我非常喜欢人工智能和量化投资",
    "贵州茅台今天上涨了"
]

result = tokenizer(
    texts,
    padding=True,
    truncation=True,
    return_tensors="pt"
)

print("Input IDs:")
print(result["input_ids"])

print("\nAttention Mask:")
print(result["attention_mask"])

print("\nShape:")
print(result["input_ids"].shape)
```

你会看到：

- `input_ids`
- `attention_mask`

---

## 二十二、Attention Mask 是什么

假设：

```
真实 Token
真实 Token
真实 Token
PAD
PAD
```

Attention Mask：

```
1
1
1
0
0
```

也就是：

- `1` = 真正数据
- `0` = Padding

这样模型就知道：

后面的 PAD 不应该参与正常计算。

这个东西我们到 Attention 阶段会继续使用。

---

## 二十三、从 Tokenizer 到 Embedding

把 Day3 和 Day4 连起来：

```
我喜欢量化

↓ Tokenizer

["我", "喜", "欢", "量", "化"]

↓ Vocabulary

[2769, 1599, 3614, 7030, 1265]

↓ Embedding

[
 [0.12, ...],
 [0.71, ...],
 ...
]

↓ Transformer
```

现在整个 LLM 的输入终于开始完整了。

---

## 二十四、Tokenizer 对成本有什么影响

这点做 Agent 很重要。

很多 LLM API 是按照：

**Token 数量**

计费，而不是简单按：

**字数**

比如：

`1000` 个汉字

并不一定等于：

`1000 Token`

英文也一样。

所以以后做：

- Agent
- RAG
- 长文档
- 公告分析

必须关注：

**Token 数量**

---

## 二十五、Tokenizer 和 Context Window

LLM 有：

**上下文窗口 Context Window**

例如模型可能支持：

- 32K
- 128K
- 甚至更大

这些单位通常都是：

**Token**

不是：

**字数**

所以：

```
Prompt
+
用户输入
+
RAG文档
+
对话历史
+
模型输出
```

全部都会占 Token。

这在后面 Agent 系统设计里非常重要。

---

## 二十六、量化场景：新闻怎么进入 AI 模型

假设新闻：

> 某公司公告称预计年度净利润同比增长120%

第一步：

Tokenizer

得到：

Token IDs

第二步：

Embedding

得到：

Token Vectors

第三步：

Transformer

模型理解上下文。

最终可以输出：

```
利好概率 = 0.91
```

然后形成：

新闻因子

再进入量化模型：

```
PE
ROE
Momentum
新闻因子
公告因子
↓
CatBoost / MLP
↓
未来收益预测
```

所以 Tokenizer 看起来是 NLP 基础，但最终能和你的量化系统连接起来。

---

## 二十七、今天作业

**题1**

Token 和 Word 有什么区别？

**题2**

为什么不能简单给每个完整单词建立一个无限大的词表？

**题3**

Subword Tokenization 解决了什么问题？

**题4**

Padding 是什么？

**题5**

Attention Mask 是什么？

**题6**

为什么 LLM API 通常按照 Token 而不是字数来计算上下文和费用？

---

## 二十八、作业参考答案

### 1

Token 是模型处理文本的基本单位。

它可能是：

- 一个字
- 一个词
- 词的一部分
- 标点
- 数字片段

所以：

```
Token ≠ Word
```

### 2

因为完整词数量几乎无限。

例如：

- 人名
- 公司名
- 股票代码
- 新造词
- 专业术语
- 拼写变化

如果每一个都作为完整 Token：

Vocabulary 会非常巨大。

---

### 3

Subword Tokenization 在：

- 词表规模
- 未知词处理能力

之间取得平衡。

即使一个词没见过，也可以拆成已知子词。

---

### 4

Padding 是：

为了让一个 Batch 中不同长度的序列拥有相同长度，而加入的填充 Token。

例如：`[PAD]`

### 5

Attention Mask 告诉模型：

- 哪些位置是真的 Token
- 哪些位置只是 Padding

常见：

- `1` = 有效 Token
- `0` = Padding

### 6

因为模型真正处理的不是“字”或者“单词”，而是：

**Token ID 序列**

模型计算量、上下文长度和显存消耗，都直接和 Token 数量相关。

---

## 二十九、今天至少完成这三个程序

建议你的目录现在变成：

```
AIQuantCourse/

day2/
  day2_house_price.py
  day2_quant_mlp.py

day3/
  day3_embedding_basic.py
  day3_cosine_similarity.py
  day3_train_embedding.py

day4/
  day4_simple_tokenizer.py
  day4_hf_tokenizer.py
  day4_batch_tokenizer.py
```

今天三个实验的重点分别是：

1. **实验1**：自己实现最简单 Tokenizer
2. **实验2**：观察真实模型怎样切中文、股票代码和金融术语
3. **实验3**：Batch + Padding + Attention Mask

其中我最希望你仔细观察实验 2。

尤其把：

- 贵州茅台
- 600519.SH
- 市盈率
- ROE
- RankIC
- Momentum

都扔进去，看 tokenizer 是怎么切的。

---

## Day 4 最重要的一句话

> Tokenizer 决定模型看到的“基本语言单位”；Embedding 再把这些 Token ID 变成向量。

现在我们已经走到：

```
原始文本
   ↓
Tokenizer       ← Day4
   ↓
Token IDs
   ↓
Embedding       ← Day3
   ↓
向量
   ↓
？？？
```

这个问号就是下一阶段最核心的东西：

**Attention**

---

## 预告：Day 5

Day5 我们正式学习 Attention 机制。

到时候我们会从最朴素的问题开始：

> 在“苹果公司发布新产品，苹果上涨了3%”里，模型怎么知道第二个“苹果”更可能指股票而不是水果？

然后我们会亲手用 PyTorch 从 Q、K、V 开始实现一个 Attention。
