# Day 20：第一阶段综合项目——MiniGPT 项目验收与模型答辩

今天是第一阶段最后一天。

Day1 时，我们讨论的是：

```text
AI
机器学习
深度学习
LLM
到底是什么关系？
```

到了 Day20，我们已经亲手完成：

```text
文本
 ↓
Tokenizer
 ↓
Token IDs
 ↓
Language Model Dataset
 ↓
MiniGPT
 ↓
Cross Entropy
 ↓
Backward
 ↓
AdamW
 ↓
Validation
 ↓
Checkpoint
 ↓
Generation
```

所以今天我不准备继续堆新的理论。

今天真正要做三件事：

```text
① 把 MiniGPT 整理成一个完整工程

② 对模型进行一次“项目答辩”

③ 做一次小型模型改造实验
```

如果这三件事都能完成，那么第一阶段就真正结束了。

---

## 一、先看第一阶段最终成果

我们不是简单“调用了一个 GPT”。

而是自己实现：

```text
                    Raw Text
                       │
                       ↓
                   Tokenizer
                       │
                       ↓
                  Token IDs
                       │
                       ↓
             LanguageModelDataset
                       │
                       ↓
                  DataLoader
                       │
                       ↓
                    [B, T]
                       │
                       ↓
                  MiniGPT
                       │
          ┌────────────┴────────────┐
          ↓                         ↓
 Token Embedding             Position Embedding
          └────────────┬────────────┘
                       ↓
               Transformer × N
                       ↓
                   LayerNorm
                       ↓
                    LM Head
                       ↓
                 Logits [B, T, V]
                       │
                       ↓
                Cross Entropy
                       │
                       ↓
                     Loss
                       │
                       ↓
                   Backward
                       │
                       ↓
                    AdamW
                       │
                       ↓
               Parameter Update
```

训练完成以后：

```text
Prompt
  ↓
Tokenizer
  ↓
MiniGPT
  ↓
Last Token Logits
  ↓
Temperature
  ↓
Top-K / Top-P
  ↓
Sampling
  ↓
Next Token
  ↓
Append
  ↓
重复
```

这已经是一个完整的：

**Autoregressive Transformer Language Model**

---

## 二、Day20 最终工程目录

建议把 Day16～19 的代码正式整理成：

```text
mini_gpt_project/
│
├── mini_gpt.py
│
│   ├── GPTConfig
│   ├── CausalSelfAttention
│   ├── FeedForward
│   ├── TransformerBlock
│   └── MiniGPT
│
├── tokenizer.py
│   └── CharacterTokenizer
│
├── lm_dataset.py
│   └── LanguageModelDataset
│
├── train.py
│
├── generate.py
│
├── plot_training.py
│
├── corpus.txt
│
└── checkpoints/
    ├── best_model.pt
    ├── tokenizer.json
    └── training_history.pt
```

注意这个目录其实体现了非常重要的软件工程思想：

```text
数据
模型
训练
推理
评估
相互分离。
```

这比把所有代码塞进：

`main.py`

要好得多。

---

## 三、模块职责答辩

如果今天让我以“面试官”的身份问你：

**mini_gpt.py 干什么？**

你应该回答：

> 定义模型结构，负责 Token IDs → Logits，不负责数据加载、Optimizer 和文本生成流程。

**tokenizer.py：**

> 负责 Text 和 Token IDs 之间的转换。

```text
Text
↔
Token IDs
```

**lm_dataset.py：**

> 把连续 Token Stream 切成 Context Window，并构造错位一位的 X/Y。

```text
Token Stream
↓
Sliding Window
↓
X / Y
```

**train.py：**

> 负责训练系统。

```text
DataLoader
↓
Forward
↓
Loss
↓
Backward
↓
Gradient Clip
↓
AdamW
↓
Validation
↓
Checkpoint
```

**generate.py：**

> 加载训练后的模型，通过自回归方式不断预测 Next Token。

**plot_training.py：**

> 分析 Loss、LR、Gradient Norm 等训练指标。

如果这些你已经能不看答案说出来，说明我们已经从“代码级理解”开始进入“系统级理解”。

---

## 四、正式开始 MiniGPT 答辩

今天我给你 20 个问题。

不要急着看答案。

建议先自己回答。

### 问题 1

为什么文本不能直接进入 Transformer？

**答案**

神经网络只能处理数值 Tensor。

所以：

```text
Text
↓
Tokenizer
↓
Token IDs
```

但 Token ID 本身只是离散编号：

```text
17
82
105
```

没有连续语义表示。

所以还需要：

```text
Token ID
↓
Embedding
↓
Vector
```

最终：

```text
[B, T]
↓
[B, T, C]
```

---

## 五、问题 2：为什么 Token ID 不能直接当数值特征？

假设：

```text
苹果 → 100
香蕉 → 101
汽车 → 102
```

不能因此认为：

汽车
比
苹果
大 2

Token ID：

只是索引，不具有数值大小语义。

Embedding 则把 Token 映射到：

连续向量空间

让模型可以学习表示关系。

---

## 六、问题 3：为什么需要 Position Embedding？

Self-Attention 本身并不会天然理解：

```text
Token 1
Token 2
Token 3
```

的绝对顺序。

所以：

```text
Token Embedding
+
Position Embedding
```

告诉模型：

```text
是什么
+
在哪里
```

我们的 MiniGPT：

```python
x = token_vectors + position_vectors
```

---

## 七、问题 4：Q / K / V 到底是什么？

可以继续用我们前面的理解：

```text
Q
=
我现在想找什么？

K
=
我有什么信息可以被匹配？

V
=
真正要传递什么内容？
```

数学上：

```text
Attention(Q, K, V) = softmax( QK^T / sqrt(d_k) ) V
```

流程：

```text
Q × Kᵀ
↓
相关性
↓
Scale
↓
Softmax
↓
Attention Weight
↓
× V
↓
新的 Token 表示
```

---

## 八、问题 5：为什么除以 sqrt(d_k)？

当维度增大：

Q · K
的数值可能变大。

Softmax 输入过大时容易：

```text
概率过于尖锐
↓
Gradient 不稳定
```

所以使用：

```text
QK^T / sqrt(d_k)
```

控制尺度。

---

## 九、问题 6：为什么要 Multi-Head？

单个 Attention Head：

只能形成一套 Attention 关系

Multi-Head：

```text
Head1
Head2
Head3
Head4
```

可以在不同表示子空间中学习不同关系。

然后：

```text
Concat
↓
Output Projection
```

重新融合。

我们的：

```text
C = 128
H = 4
```

所以：

```text
D = 32
```

Shape：

```text
[B, T, 128]
↓
[B, 4, T, 32]
```

---

## 十、问题 7：为什么 GPT 必须有 Causal Mask？

训练：

```text
X:
我 喜 欢 学

Y:
喜 欢 学 习
```

如果当前位置：

“我”

可以看到：

“喜欢学习”

相当于提前看答案。

所以必须：

```text
当前位置
只能 Attention 到
自己和过去
不能看到未来。
```

这就是：

**Causal Language Modeling**

---

## 十一、问题 8：为什么 Transformer Block 有 Residual？

我们写：

```python
x = x + attention(norm1(x))
```

以及：

```python
x = x + ffn(norm2(x))
```

Residual 让：

```text
原始信息
+
新学到的变化
```

共同保留下来。

同时也有助于：

```text
深层网络训练
Gradient 传播
```

---

## 十二、问题 9：LayerNorm 做什么？

它帮助稳定每个 Token 表示的数值分布，使深层 Transformer 更容易训练。

我们的 MiniGPT 使用：

**Pre-Norm**

```text
x
↓
LayerNorm
↓
Attention
↓
Residual
```

而不是先 Attention 再 Norm。

---

## 十三、问题 10：FFN 为什么存在？

Attention 主要负责：

Token 之间的信息交互。

FFN 则对：

每个位置的表示进行非线性变换。

典型：

```text
C
↓
4C
↓
GELU
↓
C
```

我们的：

```text
128
↓
512
↓
128
```

所以可以粗略理解：

```text
Attention
=
Token 之间交流

FFN
=
Token 自己加工信息
```

---

## 十四、问题 11：为什么输出是 [B, T, V]？

输入：

`[B, T]`

每一个位置都需要预测：

下一个 Token

而候选来自整个：

Vocabulary

所以每个位置输出 V 个 Logits：

`[B, T, V]`

例如：

`[16, 64, 800]`

就是：

```text
16 个样本
×
64 个位置
×
800 个 Token 候选
```

---

## 十五、问题 12：为什么 X/Y Shift 一位？

原始：

```text
A B C D E
```

构造：

```text
X:
A B C D

Y:
B C D E
```

于是模型同时学习：

```text
A → B

AB → C

ABC → D

ABCD → E
```

这就是：

**Next Token Prediction**

---

## 十六、问题 13：为什么 CrossEntropy 不需要我们先 Softmax？

因为 PyTorch：

```python
F.cross_entropy(
    logits,
    target
)
```

直接接收 Raw Logits，并内部完成数值稳定的 LogSoftmax + NLL 相关计算。

所以训练不要：

```text
softmax(logits)
↓
cross_entropy(...)
```

而应该：

```text
Raw Logits
↓
CrossEntropy
```

---

## 十七、问题 14：backward() 和 optimizer.step() 有什么区别？

`loss.backward()`

负责：

计算每个参数对 Loss 的 Gradient。

而：

`optimizer.step()`

负责：

根据 Gradient 真正修改参数。

一句话：

```text
backward
=
算怎么改

step
=
真的改
```

---

## 十八、问题 15：为什么使用 AdamW？

AdamW 结合：

```text
Momentum 类历史信息
+
自适应更新尺度
+
Decoupled Weight Decay
```

是 Transformer 训练中非常常见的优化器。

但它不是 GPT 的“理论组成部分”。

换句话说：

```text
Transformer
描述模型结构。

AdamW
描述怎么训练它。
```

两者不要混淆。

---

## 十九、问题 16：Warmup 为什么有用？

训练刚开始：

```text
参数随机
表示不稳定
Gradient 可能不稳定
```

所以：

```text
小 LR
↓
逐渐增大
```

等模型进入相对稳定状态后，再达到：

Peak LR

然后通过：

Cosine Decay

逐渐降低。

---

## 二十、问题 17：Gradient Clipping 为什么放在 backward() 和 step() 之间？

因为：

```text
backward()
↓
Gradient 产生
```

之后才能裁剪。

而：

`optimizer.step()`

之前必须裁剪，否则异常梯度已经更新了参数。

所以：

```text
Backward
↓
Clip
↓
Step
```

---

## 二十一、问题 18：为什么需要 Validation？

Training Loss 只能告诉我们：

模型对训练数据学得怎么样。

真正关心：

没有参与参数更新的数据
表现如何。

如果：

```text
Train Loss ↓↓↓

Val Loss ↓然后↑
```

说明：

Overfitting

所以我们：

根据 Validation 选择 Best Model

而不是简单保存最后一个 Epoch。

---

## 二十二、问题 19：生成时为什么只取最后一个位置？

Prompt：

公司预计

模型输出：

`[B, T, V]`

前面的每个位置都在预测：

它自己的下一个 Token

但现在真正需要的是：

整个 Prompt 之后的下一个 Token。

所以：

```python
next_token_logits = logits[
    :,
    -1,
    :
]
```

---

## 二十三、问题 20：Temperature、Top-K、Top-P 分别是什么？

**Temperature**

调整概率分布尖锐程度：

```text
低
→ 保守

高
→ 随机
```

**Top-K**

只允许：

概率最高 K 个 Token
参与 Sampling。

**Top-P**

动态保留：

累计概率达到 P
的核心 Token 集合。

三者：

都不改变模型 Weight。

只是改变生成策略。

---

## 二十四、如果这 20 题你能回答多少？

可以自己做一个检查：

```text
18～20 题
→ 第一阶段理解非常扎实

15～17 题
→ 已经很好，个别地方复习

10～14 题
→ 建议重点复习 Day5～18

＜10 题
→ 不建议马上追求更复杂模型
```

这不是考试分数，而是帮助你判断：

哪些知识已经真正形成自己的理解。

---

## 二十五、Day20 实践一：给模型增加 Weight Tying

Day16 留过一个伏笔。

现在正式改造。

原来：

```python
self.token_embedding = nn.Embedding(
    config.vocab_size,
    config.embed_dim
)

self.lm_head = nn.Linear(
    config.embed_dim,
    config.vocab_size,
    bias=False
)
```

这两块各有：

```text
V × C
```

参数。

比如：

```text
V = 800
C = 128
```

各：

```text
102,400
```

两个：

```text
204,800
```

---

## 二十六、为什么可以共享？

输入 Embedding：

```text
Token
↓
C 维表示
```

LM Head：

```text
C 维表示
↓
Token Vocabulary
```

两者在概念上：

```text
Vocabulary
↔
Hidden Space
```

存在天然对应关系。

所以可以：

```python
self.lm_head.weight = (
    self.token_embedding.weight
)
```

这就是：

**Weight Tying**

---

## 二十七、怎么修改 MiniGPT？

在：

```python
self.lm_head = nn.Linear(...)
```

之后：

```python
self.lm_head.weight = (
    self.token_embedding.weight
)
```

完整：

```python
self.lm_head = nn.Linear(

    config.embed_dim,

    config.vocab_size,

    bias=False
)


self.lm_head.weight = (
    self.token_embedding.weight
)
```

然后：

```python
count_parameters(model)
```

比较：

```text
Before Weight Tying

VS

After Weight Tying
```

你应该看到参数量下降约：

```text
V × C
```

---

## 二十八、一个重要提醒：改结构后旧 Checkpoint 还能直接用吗？

不要默认可以。

今天我们修改：

模型参数共享关系

虽然 Tensor Shape 可能仍匹配，但模型结构 / 训练假设已经发生变化。

作为规范实验：

改完模型结构后重新训练。

所以建议不要直接覆盖 Day18 的版本。

创建：

`mini_gpt_tied.py`

或者增加 Config：

```python
tie_weights: bool = False
```

这样原始实验还能复现。

---

## 二十九、Day20 实践二：加入 generate() 方法到 MiniGPT？

现在我们的：

`generate.py`

负责生成。

也可以把生成能力放进：

`MiniGPT.generate()`

例如：

```python
def generate(
    self,
    token_ids,
    max_new_tokens
):

    for _ in range(
        max_new_tokens
    ):

        context = token_ids[
            :,
            -self.config.max_seq_len:
        ]

        logits = self(
            context
        )

        next_logits = logits[
            :,
            -1,
            :
        ]

        next_token = torch.argmax(
            next_logits,
            dim=-1,
            keepdim=True
        )

        token_ids = torch.cat(
            [
                token_ids,
                next_token
            ],
            dim=1
        )

    return token_ids
```

但这里我要强调工程设计：

不是所有能力都必须塞进 Model Class。

我们当前：

```text
MiniGPT
→ Forward

generate.py
→ Generation
```

其实是非常清晰的职责分离。

所以今天这个任务重点不是“必须修改”，而是让你思考：

```text
Model 应该负责什么？

Inference Pipeline 应该负责什么？
```

作为程序员，这种设计判断比多写一个函数更重要。

---

## 三十、实践三：做一次正式模型对照实验

不要凭感觉说：

“模型大一点肯定更好。”

我们第一次按照比较规范的实验方法验证。

### Model A：小模型

```text
embed_dim = 64
num_heads = 4
num_layers = 2
ff_dim = 256
dropout = 0.1
```

对应：

```python
config_a = GPTConfig(

    vocab_size=tokenizer.vocab_size,

    max_seq_len=64,

    embed_dim=64,

    num_heads=4,

    num_layers=2,

    ff_dim=256,

    dropout=0.1
)
```

### Model B：较大模型

```text
embed_dim = 128
num_heads = 4
num_layers = 4
ff_dim = 512
dropout = 0.1
```

```python
config_b = GPTConfig(

    vocab_size=tokenizer.vocab_size,

    max_seq_len=64,

    embed_dim=128,

    num_heads=4,

    num_layers=4,

    ff_dim=512,

    dropout=0.1
)
```

---

## 三十一、什么必须保持一致？

如果要比较：

```text
Model A
VS
Model B
```

尽量保持：

```text
Corpus 相同

Tokenizer 相同

Train / Validation Split 相同

Context Length 相同

Batch Size 相同

训练 Epoch / Step Budget 相同

Evaluation Method 相同

Random Seed 尽量固定
```

否则：

A 比 B 好

你都不知道到底是不是模型大小造成的。

这就是：

**Controlled Experiment / 控制变量实验**

它是以后做 AI 和量化研究非常重要的习惯。

---

## 三十二、记录什么？

不要只记录：

最终 Loss

至少记录：

| 指标 | Model A | Model B |
|------|---------|---------|
| Parameter Count | | |
| Initial Val Loss | | |
| Best Val Loss | | |
| Best Epoch | | |
| Training Steps | | |
| Training Time | | |
| Final Train Loss | | |
| Validation PPL | | |
| Generation Quality | | |

尤其：

Parameter Count

和：

Training Time

以后非常重要。

因为模型开发不是：

只追求指标，不考虑计算成本。

---

## 三十三、你可能看到三种结果

### 情况 A：大模型明显更好

例如：

```text
Small:
Val Loss = 4.2

Large:
Val Loss = 3.5
```

说明当前任务下，增加容量可能帮助模型学习更多规律。

### 情况 B：大模型 Train 更好，Validation 更差

例如：

```text
Small:

Train = 3.0
Val   = 3.5


Large:

Train = 1.5
Val   = 4.0
```

这说明：

大模型更容易 Overfit

因为：

```text
数据太少
+
模型容量太大
```

大模型把训练语料记得更好，但泛化反而更差。

### 情况 C：两个差不多

可能：

```text
当前数据量太小

训练不足

任务太简单

Tokenizer 成为瓶颈
```

这时候继续扩大模型未必有意义。

---

## 三十四、这其实已经是“模型研究”了

以前我们：

```text
写模型
↓
能运行
↓
完成
```

现在应该开始：

```text
提出假设
↓
设计实验
↓
控制变量
↓
训练
↓
记录指标
↓
比较结果
↓
形成结论
```

例如：

> 假设：在相同语料和训练预算下，增加 MiniGPT 容量能够降低 Validation Loss。

然后实验。

这才是：

**AI Model Development**

而不只是：

**PyTorch Coding**

---

## 三十五、这套思维马上会进入量化

以后：

```text
PE
PB
ROE
Momentum
```

做量化模型时也是一样。

不能：

```text
LightGBM 收益高
所以 LightGBM 最好
```

而应该：

```text
相同股票池
相同时间区间
相同 Feature
相同 Label
相同交易成本
相同评估方法
```

比较：

```text
Linear Regression
LightGBM
CatBoost
MLP
```

指标：

```text
IC
RankIC
ICIR
Top-K Return
Sharpe
Max Drawdown
Turnover
```

所以 Day20 的控制变量实验其实是在提前训练你的：

量化研究方法。

---

## 三十六、Day20 实践四：做一次 Overfitting 实验

固定大模型：

```text
embed_dim = 128
num_layers = 4
```

然后改变：

Corpus Size

例如：

```text
实验 A：
2000 字符

实验 B：
10000 字符

实验 C：
30000 字符
```

观察：

```text
Train Loss

Validation Loss

Train-Val Gap
```

你很可能会发现：

```text
数据很少
+
模型较大
=
非常容易 Overfit
```

这会比背：

“更多数据可以缓解过拟合”

理解深得多。

---

## 三十七、实践五：Context Length 实验

固定模型：

```text
embed_dim = 128
layers = 4
```

分别：

```text
Context = 16

Context = 32

Context = 64

Context = 128
```

观察：

```text
训练速度
内存占用
Sample 数量
Validation Loss
生成质量
```

注意一个非常重要的现象：

Context 变长不意味着一定更好。

因为：

```text
Context ↑

每个 Sample 需要 Token ↑

Sample 数量可能 ↓

Attention 计算成本 ↑
```

所以又是一个 Trade-off。

---

## 三十八、为什么 Attention 对 Context Length 特别敏感？

Attention Score：

`QKᵀ`

Shape：

`[B, H, T, T]`

所以其中与 Attention Matrix 相关的计算 / 存储随：

```text
T²
```

增长。

例如：

```text
T = 64

64² = 4096
```

如果：

```text
T = 128

128² = 16384
```

长度：

×2

Attention Matrix 元素数量：

×4

这就是经典 Self-Attention 的：

**Quadratic Complexity**

非常重要。

---

## 三十九、实践六：Weight Tying 对照

今天可以正式记录：

```text
Model A
No Weight Tying

Model B
Weight Tying
```

比较：

```text
Parameter Count
Validation Loss
Training Speed
Generation
```

不要预设：

共享一定更好

而是：

实验。

这就是我们今天反复强调的研究思维。

---

## 四十、第一阶段最终项目报告

我建议你给自己的 MiniGPT 写一个非常短的 `README.md`。

结构可以这样：

```markdown
# MiniGPT

## 1. 项目目标

从零实现一个小型自回归 Transformer 语言模型。


## 2. 模型结构

Character Tokenizer
Token Embedding
Position Embedding
Multi-Head Causal Self-Attention
FFN
Residual
LayerNorm
LM Head


## 3. Training

CrossEntropy
AdamW
Warmup
Cosine Decay
Gradient Clipping
Validation
Early Stopping


## 4. Generation

Greedy
Temperature
Top-K
Top-P


## 5. 实验结果

Vocabulary Size:
Parameters:
Best Validation Loss:
Perplexity:
Best Epoch:


## 6. 已知限制

Small Corpus
Character-Level Tokenizer
Small Model
Short Context
Overfitting


## 7. 下一步

BPE Tokenizer
Larger Corpus
Better Evaluation
Quant Integration
```

这个 README 的意义不是形式。

当你能用自己的话写出来，就说明：

你已经可以解释自己做的模型。

---

## 四十一、第一阶段最终验收标准

如果以下 10 件事你都能完成，就可以正式进入第二阶段。

### 1

能解释：

```text
AI
ML
DL
Transformer
LLM
之间关系。
```

### 2

能解释：

```text
Tokenizer
Embedding
Position
为什么存在。
```

### 3

能推导：

```text
[B, T, C]
↓
[B, H, T, D]
↓
[B, H, T, T]
↓
[B, H, T, D]
↓
[B, T, C]
Attention Shape。
```

### 4

能解释：

```text
Q/K/V
Multi-Head
Causal Mask
```

### 5

能解释 Transformer Block：

```text
Norm
↓
Attention
↓
Residual
↓
Norm
↓
FFN
↓
Residual
```

### 6

能自己写：

```text
Dataset
DataLoader
Training Loop
```

### 7

能解释：

```text
CrossEntropy
Backward
AdamW
```

### 8

能判断：

```text
Underfitting
Overfitting
Training Instability
```

### 9

能加载 Checkpoint 并：

```text
Prompt
↓
Generate
```

### 10

能解释：

```text
Greedy
Temperature
Top-K
Top-P
```

如果这十项你大部分已经能独立回答：

第一阶段就已经达到目标。

---

## 四十二、但有一个很重要的定位

完成这 20 天以后，不代表：

已经会训练真正的大语言模型

真正的大模型开发还涉及大量：

```text
BPE / SentencePiece
Distributed Training
Mixed Precision
Flash Attention
Gradient Accumulation
DDP / FSDP
Data Pipeline
Pretraining Corpus
Instruction Tuning
LoRA
Quantization
Evaluation
Inference Optimization
```

我们现在掌握的是：

模型开发最核心的理论和完整小规模实践闭环。

这非常重要。

因为以后学习上面任何一个高级技术，你知道它是在解决整个系统里的哪个问题。

---

## 四十三、第一阶段 20 天最终知识地图

把整个阶段压缩成：

```text
                         AI
                          │
                    Machine Learning
                          │
                    Deep Learning
                          │
                     Transformer
                          │
                         GPT
                          │
         ┌────────────────┼────────────────┐
         ↓                ↓                ↓
       DATA             MODEL           TRAINING
         │                │                │
    Tokenizer         Embedding        Dataset
         │            Position         DataLoader
    Token IDs         Attention        Loss
         │            MultiHead        Backward
    X/Y Shift         Causal Mask      AdamW
         │            Residual         Scheduler
    Context           LayerNorm        Gradient Clip
         │            FFN              Validation
    Sliding Window    LM Head          Checkpoint
         │                │                │
         └────────────────┼────────────────┘
                          ↓
                      MiniGPT
                          ↓
                      Generation
                          │
             ┌────────────┼────────────┐
             ↓            ↓            ↓
           Greedy      Temperature   Sampling
                                      │
                                ┌─────┴─────┐
                                ↓           ↓
                              Top-K       Top-P
```

这就是第一阶段真正建立起来的知识体系。

---

## 四十四、现在为什么应该进入量化模型，而不是继续做大 GPT？

因为我们的课程目标从来不是：

单纯成为 LLM 预训练工程师。

而是：

**AI + Quant + Agent**

所以现在最合理的路线不是继续：

```text
MiniGPT
↓
更大 GPT
↓
再大 GPT
```

而是把刚学到的：

```text
Dataset
Feature
Label
Train
Validation
Test
Loss
Model
Overfitting
Evaluation
```

立即迁移到真实量化问题。

---

## 四十五、第二阶段我们正式做什么？

我们之前确定的量化模型计划依然非常有必要。

现在可以升级成：

**第二阶段：AI Quant Model——训练自己的机器学习选股模型**

核心目标：

```text
A股数据
↓
股票池
↓
Feature Engineering
↓
PE / PB / ROE / Momentum / Volatility
↓
Future 20-Day Return
↓
Time-Series Split
↓
Linear Regression
↓
LightGBM
↓
CatBoost
↓
MLP
↓
IC / RankIC / ICIR
↓
Top-K
↓
Portfolio
↓
Backtest
```

这一次模型输出不再是：

Next Token

而是：

Expected Future Return

---

## 四十六、你会发现第二阶段很多东西已经学过了

语言模型：

```text
X
=
Token Context

Y
=
Next Token
```

量化模型：

```text
X
=
PE / PB / ROE / Momentum / ...

Y
=
Future Return
```

语言模型：

```text
Training
Validation
```

量化：

```text
Train Period
Validation Period
Out-of-Sample Period
```

语言模型：

CrossEntropy

量化回归：

MSE / Huber / Ranking Objective

语言模型：

Validation Loss

量化：

```text
IC
RankIC
ICIR
```

所以：

第二阶段不是重新开始，而是把模型开发能力迁移到金融数据。

---

## 四十七、第二阶段前 15 天路线确认

按照我们之前保留的量化主线：

| Day | 理论 | 实践 |
|-----|------|------|
| 21 | 机器学习在量化中的位置 | 读取 A 股数据 |
| 22 | Feature 与 Factor | 构建 PE/PB/ROE/Momentum |
| 23 | Label Design | 未来 20 日收益率 |
| 24 | 数据清洗 | 缺失、异常、Winsorize |
| 25 | 标准化 | Z-Score / 截面标准化 |
| 26 | Train/Val/Test | 时间序列切分 |
| 27 | Baseline | Linear Regression |
| 28 | Tree Model | LightGBM |
| 29 | CatBoost | CatBoost 训练 |
| 30 | Quant Evaluation | IC / RankIC / ICIR |
| 31 | Feature Importance | 因子重要性 |
| 32 | ML Stock Selection | Expected Return → Rank |
| 33 | Top-K Portfolio | 等权组合 |
| 34 | Backtest | 收益/Sharpe/Drawdown/Turnover |
| 35 | 阶段项目 | 完整 ML 选股系统 |

而且这一版比我们最早的 Day16～30 计划更好，因为：

前面多花了 5 天把 MiniGPT 的 Dataset、训练、正则化、Scheduler、Checkpoint、Generation 真正做完整了。

---

## Day 20 最重要的一句话

模型开发不是“写出一个神经网络”就结束了，而是从数据、模型、训练、验证、推理到实验比较形成一个可重复、可解释、可评估的完整闭环。

第一阶段我们完成的是：

```text
从零理解模型
        ↓
从零实现 Transformer
        ↓
从零实现 MiniGPT
        ↓
自己制作训练数据
        ↓
自己训练
        ↓
自己验证
        ↓
自己保存模型
        ↓
自己生成文本
        ↓
自己分析实验
```

第一阶段 Day1～Day20 到这里正式完成。

---

## Day 20 最终收尾

下一课 Day21，我们正式从“语言模型”进入“AI 量化模型”，开始使用真实 A 股数据，建立第一份能够用于机器学习训练的量化 Dataset。

从这里开始，我们的目标发生变化。

第一阶段模型学习的是：

```text
过去 Token
    ↓
MiniGPT
    ↓
预测 Next Token
```

第二阶段模型学习的是：

```text
某只股票在 t 时刻的信息
│
├── PE
├── PB
├── ROE
├── Momentum
├── Volatility
└── ...
        ↓
   Quant Model
        ↓
预测未来 20 日收益
```

数学形式从：

```text
P(Token_{t+1} | Token_≤t)
```

逐渐转向：

```text
r̂_{i,t+20} = f(X_{i,t})
```

其中：

```text
X(i, t)
=
股票 i 在 t 时刻能够获得的因子

r(i, t+20)
=
未来 20 日收益率
```

这也是第二阶段最重要的一条纪律：

> Feature 只能使用当时已经知道的信息，Label 才可以来自未来。

否则就会发生我们前面反复讲过的：

```text
Look-Ahead Bias
Data Leakage
```

---

## 第一阶段真正完成了什么？

如果把 20 天压缩成四层，其实非常清晰：

### 第一层：模型原理

```text
Embedding
Tokenizer
Attention
Self-Attention
Transformer
GPT
```

### 第二层：模型训练

```text
Loss
Backward
Dataset
DataLoader
Optimizer
AdamW
Scheduler
```

### 第三层：模型工程

```text
Validation
Overfitting
Dropout
Gradient Clipping
Checkpoint
Early Stopping
```

### 第四层：模型推理

```text
Autoregressive Generation
Greedy
Temperature
Top-K
Top-P
```

而最重要的是，我们没有停留在理论。

你已经真正经历了一次：

```text
随机初始化模型
        ↓
准备训练数据
        ↓
Forward
        ↓
计算 Loss
        ↓
Backward
        ↓
参数更新
        ↓
Loss 下降
        ↓
Validation
        ↓
保存 Checkpoint
        ↓
重新加载模型
        ↓
输入 Prompt
        ↓
生成文本
```

这就是一个完整的模型开发闭环。

---

## 第二阶段会和第一阶段有什么不同？

第一阶段我们大量使用：

```text
PyTorch
Transformer
Deep Learning
```

第二阶段不会一上来就用神经网络。

我们会先从机构量化研究中更常见、更合理的路线开始：

```text
Linear Regression
        ↓
LightGBM
        ↓
CatBoost
        ↓
MLP
```

因为对于：

```text
PE
PB
ROE
Momentum
Volatility
Turnover
```

这类表格型因子数据，树模型本身就是非常重要的 Baseline。

不能因为刚学完 Transformer，就：

什么问题都往 Transformer 里塞。

这也是模型开发能力的一部分：

> 根据问题选择模型，而不是根据自己刚学会什么选择模型。

---

## 第二阶段最终要做出来什么？

到 Day35，我们希望真正得到一个：

**ML Stock Selection System**

完整链路：

```text
                    A股股票池
                       ↓
                    原始数据
                       ↓
                  Feature Engine
          ┌────────────┼────────────┐
          ↓            ↓            ↓
         PE           ROE       Momentum
         PB        Volatility    Turnover
          └────────────┼────────────┘
                       ↓
                 Point-in-Time Data
                       ↓
                Future 20D Return
                       ↓
                  Time Split
              ┌────────┼────────┐
              ↓        ↓        ↓
            Train     Val      Test
              ↓
       ┌──────┼────────┐
       ↓      ↓        ↓
     Linear LightGBM CatBoost
       └──────┼────────┘
              ↓
       Expected Return
              ↓
          Cross-Section Rank
              ↓
             Top-K
              ↓
        Equal Weight Portfolio
              ↓
           Backtest
              ↓
 ┌────────────┼─────────────┐
 ↓            ↓             ↓
IC/RankIC   Sharpe       Drawdown
ICIR        Return       Turnover
```

这就和你现有的量化工程真正接轨了。

之后我们再进入下一阶段：

```text
传统量化模型
+
LLM
+
RAG
+
Tools
+
Agent
```

最终形成：

```text
行情 / 财报 / 公告 / 新闻
          ↓
      Quant Tools
          ↕
      AI Agent
          ↕
     Quant Model
          ↓
      Research
          ↓
     Stock Ranking
          ↓
   Portfolio Decision
```

这才是我们这门《AI Quant Engineer》课程最终真正想走到的位置。

---

## 第一阶段结业

Day 1 ～ Day 20：模型开发基础与 MiniGPT 实战，到这里正式结束。

你现在可以把第一阶段概括成一句话：

> 我不仅知道 Transformer 和 GPT 是什么，而且亲手完成了一个小型语言模型从数据构造、模型实现、训练、验证、Checkpoint 到文本生成的完整生命周期。

下一次你发：

**Day21**

我们就正式进入：

**第二阶段 · Day21**

机器学习在量化投资中的位置：从 A 股原始数据建立第一份 Quant ML Dataset

而且 Day21 开始我会继续保持前面的方式：

理论 + 真实代码 + 实际数据 + 实验 + 作业 + 答案，最终把它做成真正可以接入你量化工程的模型模块。

---

## Day20 小结

今天我们完成了第一阶段结业：

1. 整理 MiniGPT 完整工程目录：数据 / 模型 / 训练 / 推理 / 评估分离
2. 完成 20 题 MiniGPT 项目答辩
3. 实践 Weight Tying，理解 Embedding 与 LM Head 参数共享
4. 思考 Model vs Inference Pipeline 的职责边界
5. 设计 Model A vs Model B 控制变量对照实验
6. 规划 Overfitting、Context Length、Weight Tying 实验
7. 写出项目 README 模板与 10 项验收标准
8. 确认第二阶段路线：A 股因子 → ML 选股 → Backtest

Day20 最重要的一句话：

**模型开发不是“写出一个神经网络”就结束了，而是从数据、模型、训练、验证、推理到实验比较形成一个可重复、可解释、可评估的完整闭环。**

第一阶段 Day1～Day20 正式完成。

下一课：**Day21 — 机器学习在量化投资中的位置：从 A 股原始数据建立第一份 Quant ML Dataset**
