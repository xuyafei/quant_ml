# Day 8：GPT 原理——从 Transformer 到真正的语言模型

前 7 天，我们已经把 GPT 最重要的零件拆开了。

今天按照我们正式锁定的 80 天课程计划继续，不提前进入 Day9 的 Position Embedding，也不提前进入后面的 MiniGPT 训练。

今天只解决两个问题：

1. GPT 到底是什么？
2. 我们前面学的 Transformer，是怎么变成一个会生成文字的 GPT 的？

并且今天第一次实际运行一个开源生成式语言模型。

---

## 一、先看看我们走到了哪里

前 7 天：

```text
Day1   AI / ML / DL / LLM
         ↓
Day2   MLP
         ↓
Day3   Embedding
         ↓
Day4   Tokenizer
         ↓
Day5   Attention
         ↓
Day6   Self-Attention + Causal Mask
         ↓
Day7   Multi-Head Attention
       + FFN
       + Residual
       + LayerNorm
         ↓
    Transformer Block
```

到 Day7，我们已经造出了：

```python
class TransformerBlock(nn.Module):
    ...
```

但它还不能：

输入：

> 人工智能未来

输出：

> 将会改变很多行业

为什么？

因为：

> Transformer 是一种神经网络架构，而 GPT 是建立在 Transformer 上的语言模型。

今天就把两者连接起来。

---

## 二、GPT 到底是什么？

GPT：

- **G**enerative
- **P**re-trained
- **T**ransformer

### G：Generative

生成式。

它不是简单输出：

上涨 / 下跌

而是可以生成：

> 人工智能未来可能深刻改变软件开发行业……

### P：Pre-trained

预训练。

模型先使用大量文本：

- 书籍
- 网页
- 文章
- 代码
- 论文
- ……

学习：

- 语言规律
- 知识
- 语义
- 上下文关系

这个过程叫：

**Pre-training**

### T：Transformer

底层网络架构就是我们前面学习的：

Transformer

所以：

```text
GPT
=
Generative
+
Pre-trained
+
Transformer
```

---

## 三、GPT 与 Transformer 是什么关系？

这是一个经常被混淆的问题。

Transformer 是：

一种神经网络架构。

GPT 是：

基于 Transformer 构建的生成式语言模型。

类似：

```text
CNN
↓
ResNet

Transformer
↓
GPT
```

除此之外还有很多 Transformer 系模型：

```text
Transformer
├── BERT
├── GPT
├── T5
├── Llama
├── Qwen
└── ...
```

虽然具体架构后来发生了大量变化，但都能看到 Transformer 思想的影响。

---

## 四、原始 Transformer 其实有两部分

2017 年的经典 Transformer：

```text
                Transformer

          ┌──────────┴──────────┐

        Encoder              Decoder
           ↓                    ↓
      理解输入文本           生成输出文本
```

例如机器翻译：

```text
I love AI
   ↓
Encoder
   ↓
语义表示
   ↓
Decoder
   ↓
我喜欢人工智能
```

但是 GPT 做了一件很重要的事情：

**GPT 主要采用 Decoder-only 架构**

可以粗略理解：

```text
GPT

Token
 ↓
Embedding
 ↓
Decoder-style Transformer Block
 ↓
Decoder-style Transformer Block
 ↓
...
 ↓
预测下一个 Token
```

---

## 五、为什么 GPT 适合 Decoder-only？

因为 GPT 的核心任务特别简单：

> 根据前面的 Token，预测下一个 Token。

例如：

> 中国的首都是

模型预测：

> 北京

再例如：

> 贵州茅台的股票代码是

模型可能继续生成：

> 600519

所以它不需要经典机器翻译那种：

```text
Encoder + Decoder
```

两个独立堆栈来完成基本语言建模任务。

---

## 六、GPT真正的训练目标

这一点是今天最重要的知识。

假设训练文本：

> 我 喜欢 学习 人工智能

GPT 的训练任务是：

| 输入 | 目标 |
|------|------|
| 我 | 喜欢 |
| 我 喜欢 | 学习 |
| 我 喜欢 学习 | 人工智能 |

换一种程序员更容易理解的写法：

```text
Tokens:

我     喜欢     学习     人工智能
│       │        │
↓       ↓        ↓
喜欢    学习     人工智能
```

也就是：

**Next Token Prediction**

---

## 七、训练时实际上可以一次完成多个预测

假设 Token IDs：

```text
[10, 20, 30, 40, 50]
```

我们构造：

```text
X = [10, 20, 30, 40]
Y = [20, 30, 40, 50]
```

也就是：

```python
X = tokens[:-1]
Y = tokens[1:]
```

是不是突然非常简单？

---

## 八、但是有一个问题

如果一次把：

```text
[10, 20, 30, 40]
```

全部交给 Transformer：

位置1岂不是可以看到：

20 / 30 / 40

未来答案？

这就是 Day6 为什么学习：

**Causal Mask**

```text
       10   20   30   40

10     ✓    ×    ×    ×

20     ✓    ✓    ×    ×

30     ✓    ✓    ✓    ×

40     ✓    ✓    ✓    ✓
```

所以现在你应该真正明白：

> Causal Mask 不是一个孤立知识点，它是 GPT 能进行 Next Token Prediction 的关键机制。

---

## 九、GPT 的完整输入过程

假设：

> 我喜欢量化投资

### 第一步：Tokenizer

```text
文本
↓
Token
↓
Token ID
```

得到：

```text
[123, 567, 891, 234]
```

### 第二步：Token Embedding

Day3 学过：

```text
Token ID
↓
Embedding
↓
Vector
```

例如：

```text
123
↓
[0.21, -0.37, 0.82, ...]
```

### 但是这里还少一样东西：Position

模型还需要知道：

- 哪个 Token 在第1位
- 哪个在第2位
- 哪个在第3位

所以大致：

```text
Token Embedding
       +
Position Information
       ↓
Transformer
```

Position Embedding / Positional Encoding 正是 Day9 的主题。

今天先知道它存在，不提前展开。

---

## 十、进入 Transformer Blocks

得到输入表示以后：

```text
X
↓
Transformer Block 1
↓
Transformer Block 2
↓
Transformer Block 3
↓
...
↓
Transformer Block N
```

每个 Block 里，就是 Day7 学过的东西：

```text
LayerNorm
↓
Multi-Head Causal Self-Attention
↓
Residual
↓
LayerNorm
↓
FFN
↓
Residual
```

所以 GPT 看起来很巨大，但基本积木你已经认识了。

---

## 十一、最后一个关键：LM Head

Transformer 最后输出：

```text
[B, T, C]
```

例如：

```text
[32, 128, 768]
```

但是我们真正想预测的是：

下一个 Token 是谁？

假设 Vocabulary：

50000 个 Token

那么我们需要：

```text
768维隐藏状态
↓
Linear
↓
50000维
```

这个 Linear 通常可以称为：

**Language Model Head**

例如：

```python
lm_head = nn.Linear(
    768,
    50000
)
```

于是：

```text
[B, T, 768]
↓
[B, T, 50000]
```

---

## 十二、这 50000 个数字是什么？

非常重要：

它们还不是概率。

它们叫：

**Logits**

例如：

| Token | Logit |
|-------|-------|
| 北京 | 8.3 |
| 上海 | 3.1 |
| 深圳 | 2.7 |
| 苹果 | -1.2 |
| 猫 | -3.8 |

经过概率化/采样相关处理后，可以形成下一 Token 的候选分布。

例如：

| Token | 概率 |
|-------|------|
| 北京 | 85% |
| 上海 | 8% |
| 深圳 | 4% |
| 其他 | 3% |

然后模型从中选择下一个 Token。

Day10 我们会正式研究：

- Logits
- Softmax
- Cross Entropy
- Loss

今天先建立整体概念。

---

## 十三、把 GPT 完整串起来

现在我们终于可以画出：

```text
                  原始文本

              "我喜欢人工智能"

                     ↓

                 Tokenizer
                     ↓

                  Token IDs

            [23, 78, 91, 135]

                     ↓

              Token Embedding

                     +

            Position Information

                     ↓

           Transformer Block
                     ↓
           Transformer Block
                     ↓
           Transformer Block
                     ↓
                  ...
                     ↓

                  LayerNorm

                     ↓

                   LM Head

                     ↓

                   Logits

                     ↓

              Next Token 分布

                     ↓

                选择 Token

                     ↓

                拼回原序列

                     ↓

                 再预测一次
```

这就是 GPT 最核心的工作方式。

---

## 十四、为什么叫 Autoregressive？

假设 Prompt：

> 人工智能未来会

第一次：

```text
人工智能未来会
↓
改变
```

于是变成：

> 人工智能未来会改变

第二次：

```text
人工智能未来会改变
↓
很多
```

于是：

> 人工智能未来会改变很多

第三次：

```text
↓
行业
```

最终：

> 人工智能未来会改变很多行业

也就是：

```text
已有 Token
↓
预测下一个
↓
加入输入
↓
预测下一个
↓
加入输入
↓
……
```

这就是：

**Autoregressive Generation**

---

## 十五、一个非常重要的问题：GPT是不是在“查数据库”？

不是。

当你问：

> 中国首都是哪里？

GPT 通常不是在模型参数里找到一条：

```text
key = 中国首都
value = 北京
```

然后返回。

它仍然是在计算：

```text
中国首都是
↓
下一个Token概率
```

例如：

| Token | 概率 |
|-------|------|
| 北京 | 0.91 |
| 上海 | 0.02 |
| 南京 | 0.01 |

语言规律和大量知识以复杂的方式编码在：

数十亿 / 数百亿 / 更多参数

之中。

这也是为什么 LLM 会出现：

**Hallucination**

因为：

> 它本质上是在生成最可能的 Token 序列，而不是天然拥有一个保证正确的事实数据库。

这对我们以后做 Quant Agent 非常重要。

股票价格、财务指标、公告内容等不能简单要求模型凭参数“记忆”。

应该：

```text
Agent
↓
调用数据工具
↓
TuShare / 数据库 / API
↓
获得真实数据
↓
LLM分析
```

这也是我们后面为什么一定要学习 Tool Calling 和 RAG。

---

## 十六、GPT、BERT有什么区别？

这是面试和理解模型架构都很常见的问题。

粗略对比：

| | BERT | GPT |
|--|------|-----|
| 主要结构 | Encoder-style | Decoder-only |
| Attention | 双向 | Causal |
| 典型训练思想 | Masked Language Modeling | Next Token Prediction |
| 更典型用途 | 理解/表征 | 生成 |
| 是否看未来 | 可以利用双向上下文 | 生成位置不能看未来 |

例如：

BERT：

> 我喜欢[MASK]智能

预测：

> 人工

GPT：

> 我喜欢人工

预测：

> 智能

这两个思想要区分清楚。

---

## 十七、今日实践1：观察 Next Token Dataset

创建：`day8_next_token.py`

```python
# ============================================================
# Day8 实验1：观察 Next Token Prediction 的数据结构
# ============================================================

tokens = [
    "我",
    "喜欢",
    "学习",
    "人工智能",
    "和",
    "量化"
]

# 输入：去掉最后一个
input_tokens = tokens[:-1]

# 目标：去掉第一个（整体向右错一位）
target_tokens = tokens[1:]

print("Input:")
print(input_tokens)

print("\nTarget:")
print(target_tokens)

print("\n训练关系：")

for i in range(len(input_tokens)):

    # 真正预测时，上下文是前面所有 Token
    context = tokens[:i + 1]

    target = target_tokens[i]

    print(
        context,
        "->",
        target
    )
```

运行后：

```text
['我'] -> 喜欢
['我','喜欢'] -> 学习
['我','喜欢','学习'] -> 人工智能
...
```

这就是语言模型训练任务最核心的数据结构。

---

## 十八、今日实践2：调用真正的开源生成模型

今天不自己训练 GPT。

按照原计划：

先调用一个开源模型，观察真正的文本生成。

我们使用 Hugging Face Transformers。

安装：

```bash
# 如果使用虚拟环境
source .venv/bin/activate

pip install transformers
```

Apple Silicon 可以继续使用 PyTorch MPS。

---

## 十九、第一次调用开源 GPT

为了让实验简单，我们先使用一个非常小的 GPT-2。

创建：`day8_open_gpt.py`

```python
# ============================================================
# Day8 实验2：第一次调用开源 Causal LM
# 流程：Prompt → Tokenizer → Model.generate → Decode
# ============================================================

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)


model_name = "distilgpt2"


# ----------------------
# 1. Tokenizer：文字 ↔ Token ID
# ----------------------

tokenizer = AutoTokenizer.from_pretrained(
    model_name
)


# ----------------------
# 2. Model：Causal Language Model
# ----------------------

model = AutoModelForCausalLM.from_pretrained(
    model_name
)


# ----------------------
# 3. Device：优先用 Mac MPS
# ----------------------

if torch.backends.mps.is_available():

    device = torch.device("mps")

else:

    device = torch.device("cpu")


model = model.to(device)


print(
    "Device:",
    device
)


# ----------------------
# 4. Prompt
# ----------------------

prompt = "Artificial intelligence will"


# ----------------------
# 5. 把 Prompt 编码成 Token IDs
# ----------------------

inputs = tokenizer(
    prompt,
    return_tensors="pt"
)

# 把所有 Tensor 搬到同一设备
inputs = {
    key: value.to(device)
    for key, value
    in inputs.items()
}


print(
    "Input IDs:",
    inputs["input_ids"]
)


# ----------------------
# 6. Generate：模型自动循环生成
# ----------------------

with torch.no_grad():

    outputs = model.generate(
        **inputs,
        max_new_tokens=30,   # 最多新生成 30 个 Token
        do_sample=False      # False = Greedy Decoding
    )


# ----------------------
# 7. Decode：Token IDs → 文字
# ----------------------

text = tokenizer.decode(
    outputs[0],
    skip_special_tokens=True
)


print("\nGenerated Text:")

print(text)
```

---

## 二十、为什么先用英文？

因为 `distilgpt2` 主要适合英文实验。

我们今天的目的不是：

找最强中文模型。

而是：

第一次完整跑通一个真实 Causal Language Model。

也就是：

```text
Prompt
↓
Tokenizer
↓
Token IDs
↓
GPT
↓
Generate
↓
Token IDs
↓
Decode
↓
Text
```

等后面进入 LLM 工程阶段，我们会正式使用更适合中文和金融任务的模型。

---

## 二十一、把模型输出 Logits 拿出来看看

今天我特别希望你做这个实验。

在代码中增加：

```python
with torch.no_grad():

    output = model(
        **inputs
    )


print(
    "Logits shape:",
    output.logits.shape
)
```

例如你可能看到：

```text
torch.Size([1, 4, 50257])
```

怎么理解？

| 维度 | 含义 |
|------|------|
| 1 | Batch Size |
| 4 | Prompt Token 数量 |
| 50257 | Vocabulary Size |

也就是：

对每一个位置，模型都给出了整个 Vocabulary 的预测分数。

---

## 二十二、我们自己看看“下一个 Token”

继续：

```python
# 取最后一个位置的 Logits
# Shape: [vocab_size]
next_token_logits = (
    output.logits[0, -1]
)

# 找分数最大的 Token ID
next_token_id = torch.argmax(
    next_token_logits
)

print(
    "Next Token ID:",
    next_token_id.item()
)

next_token = tokenizer.decode(
    [next_token_id.item()]
)

print(
    "Next Token:",
    repr(next_token)
)
```

这段实验非常重要。

因为：

`model.generate()`

比较像黑盒。

而现在我们把黑盒拆开：

```text
Prompt
↓
model()
↓
Logits
↓
取最后位置
↓
argmax
↓
Token ID
↓
decode
↓
下一个 Token
```

你第一次真正看到：

GPT 的“下一 Token 预测”发生在代码里的什么地方。

---

## 二十三、今日实践升级版：自己写最简单的 Generate

这才是今天最值得写的代码。

不要调用：

`model.generate()`

我们自己生成。

创建：`day8_manual_generate.py`

```python
# ============================================================
# Day8 实验3：手写 Autoregressive Generate
# 核心循环：
#   Forward → Logits → 取最后位置 → argmax → 拼回去 → 再 Forward
# ============================================================

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)


# ==========================================
# 1. 加载模型
# ==========================================

model_name = "distilgpt2"

tokenizer = AutoTokenizer.from_pretrained(
    model_name
)

model = AutoModelForCausalLM.from_pretrained(
    model_name
)


# ==========================================
# 2. 选择设备
# ==========================================

if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

model = model.to(device)

# eval()：关闭 Dropout 等训练行为，推理更稳定
model.eval()

print("Device:", device)


# ==========================================
# 3. Prompt → Token IDs
# ==========================================

prompt = "Artificial intelligence will"

input_ids = tokenizer.encode(
    prompt,
    return_tensors="pt"
)

input_ids = input_ids.to(device)

print("\nPrompt:")
print(prompt)

print("\nInput IDs:")
print(input_ids)


# ==========================================
# 4. 手写生成循环
# ==========================================

max_new_tokens = 30


for step in range(max_new_tokens):

    with torch.no_grad():

        outputs = model(
            input_ids=input_ids
        )

    # outputs.logits Shape:
    # [Batch, Sequence, Vocabulary]

    logits = outputs.logits

    # 只需要最后一个位置
    # 因为我们现在要预测：下一个 Token
    # Shape: [Batch, Vocabulary]
    next_token_logits = logits[:, -1, :]

    # Greedy Decoding：选择 Logit 最大的 Token
    next_token_id = torch.argmax(
        next_token_logits,
        dim=-1,
        keepdim=True
    )

    # 看看这一轮生成了什么
    token_text = tokenizer.decode(
        next_token_id[0]
    )

    print(
        f"Step {step + 1}:",
        repr(token_text)
    )

    # 把新 Token 拼到原来的输入后面
    # 下一轮 Forward 会把这个新 Token 也算进去
    input_ids = torch.cat(
        [
            input_ids,
            next_token_id
        ],
        dim=-1
    )


# ==========================================
# 5. Decode 完整结果
# ==========================================

generated_text = tokenizer.decode(
    input_ids[0],
    skip_special_tokens=True
)

print("\n======================")

print("最终结果：")

print(generated_text)
```

运行：

```bash
python day8_manual_generate.py
```

---

## 二十四、这几十行代码其实非常重要

我们重点看这个循环：

```python
for step in range(max_new_tokens):
```

每循环一次：

GPT 只生成 **一个 Token**。

不是一句话。

不是一个段落。

就是：

一个 Token

### 第一轮

```text
Artificial intelligence will
↓
GPT
↓
Token A
```

于是：

```text
Artificial intelligence will + Token A
```

### 第二轮

把刚才生成的 Token 又放回模型：

```text
Artificial intelligence will TokenA
↓
GPT
↓
Token B
```

### 第三轮

继续：

```text
Artificial intelligence will TokenA TokenB
↓
GPT
↓
TokenC
```

不断循环。

这就是：

**Autoregressive Generation**

---

## 二十五、真正理解这一行

```python
next_token_logits = logits[:, -1, :]
```

这是今天非常重要的一行。

假设：

```text
logits.shape = [1, 5, 50257]
```

什么意思？

| 维度 | 含义 |
|------|------|
| 1 | Batch |
| 5 | 当前有 5 个 Token |
| 50257 | 词表大小 |

GPT 实际上为：

Token1 / Token2 / Token3 / Token4 / Token5

每一个位置都输出了：

50257 个分数。

但是生成时，我们只关心：

最后一个位置之后应该出现什么。

所以：

```python
logits[:, -1, :]
```

意思就是：

取最后位置

于是 Shape：

```text
[1, 50257]
```

---

## 二十六、Logits 是什么？

假设词表只有：

股票 / 上涨 / 下跌 / 今天 / 苹果

模型最后可能输出：

| Token | Logit |
|-------|-------|
| 股票 | 1.2 |
| 上涨 | 7.8 |
| 下跌 | 2.1 |
| 今天 | 0.8 |
| 苹果 | -1.3 |

这些数字就是：

**Logits**

它们不是概率。

今天只需要记住：

> Logit 越大，模型越倾向选择这个 Token。

Day10 我们会正式研究：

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
```

所以今天先不展开。

---

## 二十七、torch.argmax 做了什么？

我们的代码：

```python
next_token_id = torch.argmax(
    next_token_logits,
    dim=-1,
    keepdim=True
)
```

意思非常简单：

找 Logit 最大的 Token。

例如：

| Token | Logit |
|-------|-------|
| 股票 | 1.2 |
| 上涨 | 7.8 ← 最大 |
| 下跌 | 2.1 |
| 今天 | 0.8 |
| 苹果 | -1.3 |

于是：

```text
next token = 上涨
```

这种生成方式叫：

**Greedy Decoding**

即：

每一步都选择当前分数最高的 Token。

---

## 二十八、Greedy Decoding 有什么问题？

假设：

> 人工智能未来会

模型：

| Token | 概率 |
|-------|------|
| 改变 | 35% |
| 成为 | 30% |
| 帮助 | 20% |
| 影响 | 10% |
| 其他 | 5% |

Greedy 永远选择：

改变

下一次又永远选最高的。

所以同样输入通常会得到同样结果。

优点：

- 稳定
- 确定
- 可复现

缺点：

- 缺乏多样性
- 可能陷入局部最优
- 文本可能重复

---

## 二十九、那 ChatGPT 为什么每次回答可能不同？

因为真实生成往往不只是：

`argmax()`

而是会涉及采样策略，例如：

- Temperature
- Top-K
- Top-P

比如不一定永远选择：

改变

也可能按概率采样到：

成为

于是后面的整条生成路径都改变了。

不过这些我们在 Day19 文本生成与模型评估会系统实现。

今天知道：

> Greedy = 每次选最大

就够了。

---

## 三十、再做一个很有价值的小实验

修改：

```python
prompt = "The stock market"
```

再运行。

然后改成：

```python
prompt = "Artificial intelligence"
```

再运行。

再改：

```python
prompt = "Machine learning"
```

观察生成结果。

你会发现：

Prompt 改一点，后面生成路径可能完全不同。

因为：

```text
Prompt
↓
不同 Token
↓
不同 Embedding
↓
不同 Attention
↓
不同 Hidden State
↓
不同 Logits
↓
不同 Next Token
```

这其实已经在给后面：

**Prompt Engineering**

埋伏笔了。

---

## 三十一、实验：看看模型认为哪些 Token 最可能

不要只看第一名。

我们看 Top 5。

在循环里：

```python
next_token_logits = logits[:, -1, :]
```

之后增加：

```python
# 取出分数最高的 5 个候选 Token
top_values, top_indices = torch.topk(
    next_token_logits,
    k=5,
    dim=-1
)

print("\nTop 5:")

for value, token_id in zip(
    top_values[0],
    top_indices[0]
):

    token = tokenizer.decode(
        [token_id.item()]
    )

    print(
        repr(token),
        value.item()
    )
```

比如你可能看到类似：

```text
' be'       12.83
' have'     12.17
' become'   11.92
' continue' 11.55
' help'     11.31
```

注意：

具体结果取决于模型和 Prompt，不要拿示例数值当标准答案。

---

## 三十二、为什么 Token 前面经常有空格？

你可能看到：

```text
' be'
```

而不是：

```text
'be'
```

这不是 Bug。

Tokenizer 可能把：

空格 + 单词

编码成一个 Token。

所以：

`repr(token)`

比：

`print(token)`

更适合观察 Token。

因为 `repr()` 可以让空格更明显。

这和 Day4 Tokenizer 正好连接起来。

---

## 三十三、我们现在重新看看 Hugging Face 的 generate()

之前：

```python
outputs = model.generate(
    **inputs,
    max_new_tokens=30
)
```

看起来一句代码。

现在你知道里面至少需要处理：

```text
while 没生成完：

    Forward
        ↓
    Logits
        ↓
    取最后位置
        ↓
    选择下一个Token
        ↓
    拼接
        ↓
    再Forward
```

当然真正的 `generate()` 比我们的代码复杂得多，还涉及缓存、停止条件、采样、beam search 等。

但最核心的思想：

就是我们今天写的这个循环。

这就是我为什么希望你不要只会：

`model.generate()`

而一定亲手写一次生成循环。

---

## 三十四、这里出现一个性能问题

我们的代码：

```python
outputs = model(
    input_ids=input_ids
)
```

第一次：5 Token

第二次：6 Token

第三次：7 Token

……

也就是说每生成一个 Token，我们又把前面的 Token 全部算了一遍。

这很浪费。

例如第 1000 个 Token 生成时，前面 999 个 Token 很多 Attention 计算以前已经做过了。

所以真正 LLM 推理会使用一个非常重要的技术：

**KV Cache**

大致：

```text
过去 Token 的 K / V
↓
缓存起来
↓
下一次不重新计算
```

以后讲 LLM 推理优化的时候会系统学习。

今天只知道：

> KV Cache 是让自回归生成更高效的重要机制。

---

## 三十五、GPT 的参数到底在哪里？

你可能现在会产生一个问题：

GPT 所谓的几亿、几十亿参数到底是什么？

其实你已经见过很多了。

例如：

**Embedding**

```python
nn.Embedding(...)
```

里面：Embedding Weight

**Attention**

- Wq
- Wk
- Wv
- Wo

**FFN**

- Linear Weight
- Linear Bias

**LayerNorm**

还有可学习参数。

**LM Head**

```text
Hidden State
↓
Vocabulary
```

也有巨大矩阵。

所以：

```text
GPT 参数
≈
Embedding 参数
+
所有 Transformer Block 参数
+
Norm 参数
+
Output Head 参数
```

“70亿参数”并不是 70 亿条知识。

而是：

神经网络里大约 70 亿个可学习数值。

---

## 三十六、GPT 是不是越大越好？

不能简单这么理解。

模型规模增加通常可以提高模型容量，但效果还受到：

- 训练数据
- 数据质量
- 训练方法
- 模型架构
- 上下文
- 推理方法
- 对齐方法

等大量因素影响。

所以：

> 参数多 ≠ 所有任务必然更好

这对我们后面 Quant Agent 很重要。

因为很多任务根本没必要调用最大的模型。

例如：

公告分类

可能一个小模型就够。

而：

复杂金融研究

才值得调用更强的 LLM。

以后我们会建立：

**Model Routing**

思想：

```text
简单任务
↓
小模型

复杂任务
↓
大模型
```

这才是实际工程系统。

---

## 三十七、今天和量化真正连接一下

假设未来我们的 Quant Agent 获取公告：

> 公司预计2026年度归母净利润同比增长80%-120%。

LLM 可以生成：

```text
事件类型：业绩预增
情绪：正面
置信度：0.92
```

但是底层仍然是：

```text
公告
↓
Tokenizer
↓
Token IDs
↓
Embedding
↓
Transformer
↓
Logits
↓
Token
↓
Token
↓
Token
↓
...
```

最后才形成：

```json
{
    "event": "业绩预增",
    "sentiment": "positive",
    "confidence": 0.92
}
```

所以以后你调用 LLM API：

```python
client.responses.create(...)
```

看到的是非常高级的接口。

但你脑子里应该知道下面其实存在：

```text
Transformer + Autoregressive Generation
```

---

## 三十八、但是量化系统不能让 GPT 直接决定交易

这个原则我们现在就建立。

错误架构：

```text
新闻
↓
GPT
↓
GPT说“强烈买入”
↓
直接下单
```

风险很大。

更合理的是：

```text
                    新闻/公告
                        ↓
                       LLM
                        ↓
                 结构化信息抽取
                        ↓
                    AI因子
                        ↓
              ┌─────────┴─────────┐
              ↓                   ↓
          传统因子             风险规则
       PE/ROE/Momentum
              ↓                   ↓
              └─────────┬─────────┘
                        ↓
                    ML模型
                        ↓
                      预测
                        ↓
                      回测
                        ↓
                      风控
                        ↓
                    交易决策
```

所以在我们的最终 Quant AI Agent 里：

> LLM 更适合做非结构化信息理解、研究、规划和工具编排，而不是把它当成一个不可验证的“股票神谕”。

---

## 三十九、Day8 今日作业

今天作业分成理论和代码两部分。

### 理论题

1. GPT 三个字母分别代表什么？
2. GPT 为什么主要使用 Decoder-only 架构？
3. 什么叫 Next Token Prediction？
4. 为什么 GPT 需要 Causal Mask？
5. 什么叫 Autoregressive Generation？
6. Logits 是概率吗？
7. Greedy Decoding 是什么？
8. 为什么 GPT 可能产生 Hallucination？
9. Transformer 和 GPT 是什么关系？
10. 为什么 Quant Agent 不应该直接让 LLM 决定买卖？

---

## 四十、作业参考答案

### 1. GPT 三个字母

- G = Generative
- P = Pre-trained
- T = Transformer

即：

Generative Pre-trained Transformer。

### 2. 为什么 Decoder-only

因为 GPT 的核心任务是：

```text
根据过去 Token
↓
预测下一个 Token
```

Decoder-style causal Transformer 很适合这种自回归生成任务。

### 3. Next Token Prediction

例如：

```text
输入：我 喜欢 学习
目标：人工智能
```

更完整地说：

```text
X: 我 喜欢 学习
Y: 喜欢 学习 人工智能
```

目标序列相对于输入向右移动一个位置。

### 4. 为什么需要 Causal Mask

因为训练时整个序列可以同时输入。

如果没有 Mask：

当前位置可能看到未来答案，产生信息泄漏。

Causal Mask 保证：

只能看自己和过去，不能看未来。

### 5. Autoregressive Generation

就是：

```text
已有 Token
↓
预测一个新 Token
↓
加入序列
↓
再次预测
↓
继续
```

模型使用自己之前生成的结果继续生成。

### 6. Logits 是概率吗？

不是。

Logits 是模型输出的原始分数。

之后可以经过 Softmax 转换成概率分布。

这个我们 Day10 正式学习。

### 7. Greedy Decoding

每一步都选择当前 Logit 最大的 Token。

即：

```python
torch.argmax(...)
```

优点是确定、简单。

缺点是生成缺乏多样性，也不保证整条序列全局最优。

### 8. 为什么会 Hallucination？

因为 LLM 本质上进行 Next Token Prediction。

它的目标不是天然地“查询一个绝对正确数据库”。

所以模型可能生成：

语言上非常合理，但事实错误的内容。

### 9. Transformer 和 GPT 是什么关系？

Transformer 是一种神经网络架构。

GPT 是基于 Transformer 架构思想构建的生成式预训练语言模型。

可以理解成：

```text
Transformer
    │
    ├── Encoder-style → BERT 等
    │
    ├── Encoder-Decoder → T5 等
    │
    └── Decoder-only → GPT 类模型
```

所以：

- Transformer ≠ GPT
- GPT 使用 Transformer

更准确地说，GPT 主要采用：

```text
Decoder-only
+
Causal Self-Attention
+
Autoregressive Generation
```

### 10. 为什么 Quant Agent 不应该直接让 LLM 决定买卖？

因为 LLM 本质上是一个概率生成模型。

它可能：

- 理解新闻 ✓
- 总结公告 ✓
- 提取事件 ✓
- 生成研究观点 ✓

但：

- 事实幻觉可能
- 计算错误可能
- 结果不稳定可能

所以不应该：

```text
新闻
↓
LLM
↓
“买入贵州茅台”
↓
直接下单
```

更合理的系统应该是：

```text
新闻 / 公告 / 财报
        ↓
       LLM
        ↓
结构化信息提取
        ↓
AI文本因子
        ↓
┌───────┴────────┐
↓                ↓
传统因子         风控
PE               仓位
ROE              回撤
Momentum         流动性
Volatility       交易约束
↓                ↓
└───────┬────────┘
        ↓
     ML模型
        ↓
   收益预测 / 排名
        ↓
      回测
        ↓
      风控
        ↓
     最终决策
```

以后我们的 Quant AI Agent 里，一个非常重要的设计思想就是：

> LLM 负责理解、研究、规划和调用工具；确定性的量化程序负责计算、回测、约束和验证。

---

## 四十一、Day8 编程作业

今天除了理论题，还有 3 个真正需要自己运行的程序。

建议目录：

```text
AIQuantCourse/
└── day8/
    ├── day8_next_token.py
    ├── day8_open_gpt.py
    └── day8_manual_generate.py
```

### 作业1：观察 Token

修改：

```python
prompt = "Artificial intelligence will"
```

分别测试：

- `"The stock market will"`
- `"Machine learning can"`
- `"Quantitative investing is"`

观察：

```text
Prompt
↓
Tokenizer
↓
Token数量
↓
生成结果
```

重点不是生成内容好不好，而是理解：

> Prompt 改变 → Token 序列改变 → 模型内部状态改变 → 后续生成改变。

### 作业2：观察 Top-5 Token

在：

```python
next_token_logits = logits[:, -1, :]
```

后增加：

```python
top_values, top_indices = torch.topk(
    next_token_logits,
    k=5,
    dim=-1
)

for value, token_id in zip(
    top_values[0],
    top_indices[0]
):
    token = tokenizer.decode(
        [token_id.item()]
    )

    print(
        repr(token),
        value.item()
    )
```

观察模型每一步不是只有一个答案，而是实际上有：

```text
Token A → 高分
Token B → 次高
Token C → 第三
...
```

最终生成只是从这个候选空间中做选择。

这是理解 LLM“概率生成”非常关键的一步。

### 作业3：比较 generate() 和自己写的生成循环

分别运行：

```python
model.generate(
    **inputs,
    max_new_tokens=30,
    do_sample=False
)
```

和今天自己写的：

```python
for step in range(30):

    outputs = model(
        input_ids=input_ids
    )

    logits = outputs.logits

    next_token_logits = (
        logits[:, -1, :]
    )

    next_token_id = torch.argmax(
        next_token_logits,
        dim=-1,
        keepdim=True
    )

    input_ids = torch.cat(
        [
            input_ids,
            next_token_id
        ],
        dim=-1
    )
```

在都是 greedy decoding、其他生成条件一致的情况下，结果通常应该相同或高度一致。

这个实验真正要理解的是：

`model.generate()` 并不是魔法。

其最基础的核心就是：

```text
Forward
↓
Logits
↓
Next Token
↓
Append
↓
Forward
↓
Next Token
↓
Append
↓
……
```

只不过成熟库还实现了大量额外能力。

---

## 四十二、Day8 最重要的代码

如果今天几十段代码只能记住一段，我希望你记住这个：

```python
for _ in range(max_new_tokens):

    outputs = model(
        input_ids=input_ids
    )

    logits = outputs.logits

    next_token_logits = (
        logits[:, -1, :]
    )

    next_token_id = torch.argmax(
        next_token_logits,
        dim=-1,
        keepdim=True
    )

    input_ids = torch.cat(
        [input_ids, next_token_id],
        dim=-1
    )
```

因为这十几行代码把：

GPT 的“生成”

从一个抽象概念变成了真正的程序。

---

## 四十三、把 Day3～Day8 全部连接起来

现在回头看这六天：

```text
                 原始文本
                    │
                    ↓
               Tokenizer
                 Day4
                    │
                    ↓
                Token IDs
                    │
                    ↓
               Embedding
                 Day3
                    │
                    ↓
              ┌─────┴─────┐
              ↓           ↓
              Q           K           V
              └─────┬─────┘
                    ↓
               Attention
                 Day5
                    ↓
              Causal Mask
                 Day6
                    ↓
         Multi-Head Attention
                    ↓
                  FFN
                    ↓
                Residual
                    ↓
               LayerNorm
                 Day7
                    ↓
          Transformer Blocks
                    ↓
                 LM Head
                    ↓
                 Logits
                    ↓
              Next Token
                    ↓
               拼回输入
                    │
                    └─────────┐
                              ↓
                         再预测一次
                            Day8
```

这时候你已经可以从工程角度解释：

GPT 为什么能一句一句生成文字？

---

## 四十四、但我们的 GPT 拼图还缺什么？

现在还有几个非常关键的知识没有正式学：

| 内容 | 对应天数 |
|------|----------|
| Position Information | Day9 |
| Logits / Softmax / Cross Entropy / Loss | Day10 |
| 完整 Training Loop | Day11 |
| Dataset / DataLoader | Day12 |
| Adam / AdamW | Day13 |
| Dropout / Overfitting | Day14 |
| Scheduler / Gradient | Day15 |

然后：

```text
Day16 → 自己组装 MiniGPT
Day17 → 准备语言模型训练数据
Day18 → 真正训练自己的 MiniGPT
Day19 → 让自己的模型生成文字
Day20 → 第一阶段项目答辩
```

所以现在我们只是：

理解了 GPT 如何进行推理和生成。

还没有真正解决：

GPT 到底怎么被训练出来。

接下来 Day9～15，就是专门补齐“训练”这一半。

---

## Day 8 总结

今天最重要的一句话是：

> GPT 本质上是一个基于 Decoder-only Transformer 的自回归语言模型：根据已有 Token 预测下一个 Token，再把生成结果加入输入，不断重复。

如果压缩成程序员最容易记住的一张图：

```text
Prompt
  ↓
Tokenizer
  ↓
Token IDs
  ↓
Transformer
  ↓
Logits
  ↓
Next Token
  ↓
Append
  │
  └──────────────┐
                 ↓
             Transformer
                 ↓
             Next Token
                 ↓
                ...
```

到这里，Day8 才算完整结束。

---

## 预告：Day 9

下一课按照我们锁定的正式课程表进入 Day9：

**Position Encoding / Position Embedding——Transformer 怎么知道“第几个 Token”以及词序为什么重要。**
