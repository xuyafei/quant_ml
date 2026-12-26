# Day 19：让 MiniGPT 真正生成文字——Greedy、Temperature、Top-K、Top-P 与模型评估

Day18，我们第一次真正训练了自己的 MiniGPT：

```text
corpus.txt
    ↓
Tokenizer
    ↓
Dataset
    ↓
MiniGPT
    ↓
CrossEntropy
    ↓
Backward
    ↓
AdamW
    ↓
best_model.pt
```

今天要做一件非常有成就感的事情：

> 把昨天保存的模型重新加载，然后给它一句话，让它自己一个 Token 一个 Token 地往后写。

同时，我们还要回答一个非常重要的问题：

> 同一个模型，为什么有时候生成结果死板重复，有时候又天马行空？

这就涉及：

- Greedy Decoding
- Temperature
- Top-K Sampling
- Top-P / Nucleus Sampling

今天最后还会读取：

`training_history.pt`

画出：

- Training Loss
- Validation Loss
- Learning Rate
- Gradient Norm

真正分析一次自己的模型训练过程。

---

## 一、先理解：模型其实不会“生成一整句话”

假设 Prompt：

```text
公司预计
```

Tokenizer：

```text
[12, 57, 31, 82]
```

送给 MiniGPT：

```text
[12, 57, 31, 82]
      ↓
   MiniGPT
      ↓
[T, V]
```

假设：

```text
T = 4
V = 800
```

模型输出：

```text
[4, 800]
```

什么意思？

每一个位置都有：

800 个 Token 的 Logits

但生成下一个 Token 时，我们真正关心的是：

最后一个位置。

所以：

```python
next_token_logits = logits[
    :,
    -1,
    :
]
```

Shape：

```text
[B, V]
```

如果 B=1：

```text
[1, 800]
```

这就是模型对：

“公司预计”后面应该出现什么

的预测。

---

## 二、生成一个 Token 之后怎么办？

假设模型预测：

```text
公司预计
    ↓
净
```

现在文本变成：

```text
公司预计净
```

重新送进模型：

```text
公司预计净
    ↓
MiniGPT
    ↓
下一个 Token
    ↓
利
```

继续：

```text
公司预计净利
    ↓
润
```

继续：

```text
公司预计净利润
    ↓
同
```

于是：

```text
Prompt
↓
预测 1 个 Token
↓
Append
↓
再预测
↓
Append
↓
再预测
↓
...
```

这就是：

**Autoregressive Generation**

Day8 学过的“自回归”，今天真正写成代码。

---

## 三、最简单的生成方法：Greedy Decoding

假设下一个 Token：

```text
Token A    5.2
Token B    4.1
Token C    2.7
Token D   -0.3
```

Greedy：

每次永远选 Logit 最大的那个。

代码：

```python
next_token = torch.argmax(
    next_token_logits,
    dim=-1,
    keepdim=True
)
```

于是：

永远选 A

---

## 四、Greedy 的优点和缺点

优点：

- 简单
- 确定性强
- 每次结果一样

缺点：

- 容易重复
- 容易死板
- 缺少多样性
- 局部最优不一定带来最自然的长文本

尤其我们这种小模型，很可能出现：

```text
公司公司公司公司公司……
```

或者：

```text
净利润同比增长增长增长增长……
```

这并不奇怪。

---

## 五、为什么需要 Sampling？

假设模型认为：

```text
增长    40%
下降    25%
保持    20%
改善    10%
其他     5%
```

Greedy：

永远选择：

增长

Sampling：

按照概率抽样

所以可能：

增长

也可能：

下降

或者：

保持

这让文本具有多样性。

PyTorch：

```python
next_token = torch.multinomial(
    probabilities,
    num_samples=1
)
```

---

## 六、Temperature 是什么？

这是生成模型最重要的参数之一。

公式：

```text
z'_i = z_i / T
```

其中：

```text
z = Logits
T = Temperature
```

代码：

```python
logits = (
    logits
    /
    temperature
)
```

---

## 七、Temperature < 1 会怎样？

例如：

```python
temperature = 0.5
```

相当于：

Logits × 2

原来：

```text
3
2
1
```

变成：

```text
6
4
2
```

经过 Softmax 后：

最大概率 Token 会更加突出。

所以：

```text
Temperature ↓

概率分布更尖锐

↓

更保守
更确定
随机性更低
```

---

## 八、Temperature > 1 呢？

例如：

```python
temperature = 2
```

原来：

```text
3
2
1
```

变成：

```text
1.5
1
0.5
```

概率差距缩小。

所以：

```text
Temperature ↑

概率分布更平坦

↓

更多 Token 有机会被抽中

↓

更多样
也更容易胡言乱语
```

可以粗略记：

```text
低 Temperature
=
保守

高 Temperature
=
发散
```

---

## 九、Temperature = 0 可以吗？

公式：

```text
logits / temperature
```

显然不能除以 0。

工程上如果你想完全确定性：

直接使用 Greedy。

而不是：

```python
temperature=0
```

---

## 十、Top-K Sampling

假设 Vocabulary：

5000 Token

即使模型认为某个 Token：

```text
Probability = 0.000001
```

普通 Sampling 理论上仍然可能抽到它。

于是可能出现非常离谱的 Token。

Top-K 的思想：

只允许概率最高的 K 个 Token 参加抽样。

例如：

```text
K = 5
```

原来：

```text
Token1   30%
Token2   25%
Token3   15%
Token4   10%
Token5    8%
Token6    4%
Token7    3%
...
```

只保留：

Token1～Token5

剩下全部：

禁止

然后重新归一化、抽样。

---

## 十一、Top-K 实现

```python
values, indices = torch.topk(
    logits,
    k=top_k
)
```

找到第 K 大值：

```python
threshold = values[
    :,
    -1
].unsqueeze(-1)
```

然后：

```python
logits = logits.masked_fill(
    logits < threshold,
    float("-inf")
)
```

Softmax 后：

```text
被 Mask 的 Token 概率
=
0
```

---

## 十二、Top-K 的问题

固定：

```text
K = 50
```

并不总是合理。

例如某一步模型非常确定：

```text
公司净利
```

后面：

```text
润 = 95%
```

其他 Token 几乎都没意义。

你仍然强制留下：

50 个 Token

没有必要。

反过来，有时候模型比较不确定：

50 个候选 Token

可能又太少。

于是出现：

**Top-P**

---

## 十三、Top-P / Nucleus Sampling

Top-P 不规定：

固定保留多少 Token

而规定：

保留累计概率达到 P 的最小 Token 集合。

例如：

```text
Token A   40%
Token B   30%
Token C   15%
Token D    8%
Token E    4%
...
```

如果：

```text
top_p = 0.9
```

累计：

```text
A = 40%

A+B = 70%

A+B+C = 85%

A+B+C+D = 93%
```

那么保留：

A B C D

其他 Token：

概率 = 0

---

## 十四、为什么叫 Nucleus Sampling？

因为不是固定：

Top 10

Top 50

而是动态寻找：

构成主要概率质量的“核心候选集合”。

所以叫：

```text
Nucleus
=
核心
```

---

## 十五、四种策略对比

| 方法 | 核心思想 | 特点 |
|------|----------|------|
| Greedy | 永远最大概率 | 稳定但容易重复 |
| Temperature | 调整概率尖锐程度 | 控制随机性 |
| Top-K | 只留 K 个候选 | 简单有效 |
| Top-P | 保留累计概率 P 的候选 | 动态候选集合 |

实际生成经常组合：

```text
Temperature
+
Top-K
+
Top-P
+
Sampling
```

而不是四选一。

---

## 十六、先写一个 Sampling 函数

创建：

`generate.py`

先写：

```python
import torch
import torch.nn.functional as F
```

然后：

```python
def sample_next_token(
    logits,
    temperature=1.0,
    top_k=None,
    top_p=None
):

    # ========================================================
    # Temperature
    # ========================================================

    if temperature <= 0:

        raise ValueError(
            "temperature must be > 0"
        )


    logits = (
        logits
        /
        temperature
    )


    # ========================================================
    # Top-K
    # ========================================================

    if top_k is not None:

        top_k = min(
            top_k,
            logits.size(-1)
        )


        values, _ = torch.topk(
            logits,
            k=top_k
        )


        threshold = values[
            :,
            -1
        ].unsqueeze(-1)


        logits = logits.masked_fill(
            logits < threshold,
            float("-inf")
        )


    # ========================================================
    # Top-P
    # ========================================================

    if top_p is not None:

        # ----------------------------------------------------
        # 按 Logit 从大到小排序
        # ----------------------------------------------------

        sorted_logits, sorted_indices = (
            torch.sort(
                logits,
                descending=True,
                dim=-1
            )
        )


        # ----------------------------------------------------
        # 转概率
        # ----------------------------------------------------

        sorted_probs = F.softmax(
            sorted_logits,
            dim=-1
        )


        # ----------------------------------------------------
        # 累计概率
        # ----------------------------------------------------

        cumulative_probs = torch.cumsum(
            sorted_probs,
            dim=-1
        )


        # ----------------------------------------------------
        # 找到累计概率超过 top_p 的位置
        # ----------------------------------------------------

        sorted_mask = (
            cumulative_probs
            >
            top_p
        )


        # ----------------------------------------------------
        # 右移一位
        #
        # 保证第一个让累计概率超过 top_p 的 Token
        # 仍然被保留。
        # ----------------------------------------------------

        sorted_mask[
            :,
            1:
        ] = sorted_mask[
            :,
            :-1
        ].clone()


        sorted_mask[
            :,
            0
        ] = False


        # ----------------------------------------------------
        # 在排序后的 Logits 上 Mask
        # ----------------------------------------------------

        sorted_logits = (
            sorted_logits.masked_fill(
                sorted_mask,
                float("-inf")
            )
        )


        # ----------------------------------------------------
        # 再放回原 Vocabulary 顺序
        # ----------------------------------------------------

        filtered_logits = torch.full_like(
            logits,
            float("-inf")
        )


        filtered_logits.scatter_(
            dim=-1,
            index=sorted_indices,
            src=sorted_logits
        )


        logits = filtered_logits


    # ========================================================
    # Softmax
    # ========================================================

    probabilities = F.softmax(
        logits,
        dim=-1
    )


    # ========================================================
    # Sampling
    # ========================================================

    next_token = torch.multinomial(
        probabilities,
        num_samples=1
    )


    return next_token
```

---

## 十七、Top-P 为什么要“右移一位”？

这一小段很容易不理解：

```python
sorted_mask[:, 1:] = (
    sorted_mask[:, :-1].clone()
)

sorted_mask[:, 0] = False
```

举例：

```text
Probability:

0.40
0.30
0.15
0.08
0.04
```

累计：

```text
0.40
0.70
0.85
0.93
0.97
```

`top_p=0.9`。

第一次超过：

0.9

的是：

0.93

对应第 4 个 Token。

我们希望：

前 4 个都保留

而不是只保留前三个：

累计 85%

所以 Mask 需要右移一位。

---

## 十八、真正的 generate()

现在写生成循环：

```python
def generate(
    model,
    tokenizer,
    prompt,
    device,
    max_new_tokens=100,
    temperature=1.0,
    top_k=None,
    top_p=None,
    greedy=False
):

    # ========================================================
    # Encode Prompt
    # ========================================================

    token_ids = tokenizer.encode(
        prompt
    )


    tokens = torch.tensor(

        [token_ids],

        dtype=torch.long,

        device=device
    )


    # ========================================================
    # Generation Mode
    # ========================================================

    model.eval()


    # ========================================================
    # Auto-Regressive Loop
    # ========================================================

    with torch.no_grad():


        for _ in range(
            max_new_tokens
        ):


            # =================================================
            # Context Window
            # =================================================
            #
            # 如果已经超过模型最大上下文，
            # 只保留最后 max_seq_len 个 Token。
            # =================================================

            context = tokens[
                :,
                -model.config.max_seq_len:
            ]


            # =================================================
            # Forward
            # =================================================

            logits = model(
                context
            )


            # =================================================
            # 只取最后一个位置
            #
            # [B, T, V]
            #
            # ->
            #
            # [B, V]
            # =================================================

            next_token_logits = logits[
                :,
                -1,
                :
            ]


            # =================================================
            # Greedy
            # =================================================

            if greedy:

                next_token = torch.argmax(

                    next_token_logits,

                    dim=-1,

                    keepdim=True
                )


            # =================================================
            # Sampling
            # =================================================

            else:

                next_token = sample_next_token(

                    next_token_logits,

                    temperature=temperature,

                    top_k=top_k,

                    top_p=top_p
                )


            # =================================================
            # Append
            # =================================================

            tokens = torch.cat(

                [
                    tokens,
                    next_token
                ],

                dim=1
            )


    # ========================================================
    # Decode
    # ========================================================

    generated_ids = (
        tokens[0]
        .detach()
        .cpu()
        .tolist()
    )


    return tokenizer.decode(
        generated_ids
    )
```

---

## 十九、为什么生成时只保留最后 max_seq_len？

假设：

```python
max_seq_len = 64
```

已经生成：

200 Token

我们的 Position Embedding 只支持：

0～63

所以不能把：

200 Token

全部送进去。

我们使用：

```python
context = tokens[
    :,
    -64:
]
```

也就是：

只让模型看到最近 64 个 Token。

但注意：

完整的：

`tokens`

仍然保留。

只是模型每一步的 Context 被截断。

---

## 二十、这意味着模型“忘记”更早的内容吗？

从当前模型的直接输入来说：

是的。

例如已经生成：

200 Token

当前只输入：

Token 136～199

那么：

Token 0～135

已经不在当前 Context Window 中。

所以模型不能直接 Attention 到它们。

这就是：

**Context Window**

真正对生成能力的限制。

---

## 二十一、加载昨天训练好的模型

现在继续 `generate.py`。

```python
from mini_gpt import (
    GPTConfig,
    MiniGPT
)

from tokenizer import (
    CharacterTokenizer
)
```

设备：

```python
if torch.backends.mps.is_available():

    device = torch.device(
        "mps"
    )

else:

    device = torch.device(
        "cpu"
    )


print(
    "Device:",
    device
)
```

加载 Tokenizer：

```python
tokenizer = CharacterTokenizer.load(
    "checkpoints/tokenizer.json"
)
```

加载 Checkpoint：

```python
checkpoint = torch.load(

    "checkpoints/best_model.pt",

    map_location=device
)
```

恢复 Config：

```python
config = GPTConfig(
    **checkpoint["config"]
)
```

模型：

```python
model = MiniGPT(
    config
)
```

加载 Weight：

```python
model.load_state_dict(

    checkpoint[
        "model_state_dict"
    ]
)
```

设备：

```python
model = model.to(
    device
)

model.eval()
```

---

## 二十二、第一次让自己的 GPT 生成

例如：

```python
prompt = "公司"
```

Greedy：

```python
text = generate(

    model=model,

    tokenizer=tokenizer,

    prompt=prompt,

    device=device,

    max_new_tokens=100,

    greedy=True
)


print(
    text
)
```

可能生成：

```text
公司发布年度业绩公告，公司公司公司公司……
```

也可能：

```text
公司预计净利润同比增长，公司预计净利润同比增长……
```

甚至完全不通顺。

这都正常。

因为我们的模型：

- 参数很少
- 训练语料很小
- Character-Level Tokenizer
- Context 只有 64
- 训练时间很短

它和真正的大模型完全不是一个数量级。

今天最重要的不是：

“它写得像不像 ChatGPT？”

而是：

> 这句话确实是我们自己写的 Transformer，根据自己训练得到的参数，一个 Token 一个 Token 生成出来的。

---

## 二十三、为什么 Greedy 特别容易重复？

假设某个上下文：

```text
公司发布
```

模型认为：

```text
公    40%
年    20%
重    15%
业    10%
...
```

Greedy 永远：

公

于是：

```text
公司发布公
```

模型又可能认为：

司

最可能。

变成：

```text
公司发布公司
```

然后这种局部模式可能形成循环：

```text
公司
↓
公司
↓
公司
↓
公司
```

Greedy 没有任何随机性逃出这个局部循环。

---

## 二十四、第二次实验：Temperature Sampling

改成：

```python
text = generate(

    model=model,

    tokenizer=tokenizer,

    prompt="公司",

    device=device,

    max_new_tokens=100,

    temperature=0.8,

    greedy=False
)
```

这时：

不是永远选最大概率

而是：

根据概率随机抽样

你可能发现：

- 重复减少
- 多样性增加

但也可能：

- 奇怪字符增加
- 句子更不稳定

---

## 二十五、比较不同 Temperature

建议你真正运行：

```text
0.3
0.7
1.0
1.5
```

例如：

```python
for temperature in [
    0.3,
    0.7,
    1.0,
    1.5
]:

    text = generate(

        model=model,

        tokenizer=tokenizer,

        prompt="公司",

        device=device,

        max_new_tokens=100,

        temperature=temperature
    )


    print(
        f"\nTemperature={temperature}"
    )

    print(
        text
    )
```

通常可以粗略预期：

```text
0.3
→ 非常保守
→ 重复概率高

0.7
→ 相对稳定

1.0
→ 原始分布

1.5
→ 更随机
→ 更容易胡言乱语
```

但不要机械认为：

0.7 永远最好

它取决于模型本身。

---

## 二十六、第三次实验：Top-K

例如：

```python
text = generate(

    model=model,

    tokenizer=tokenizer,

    prompt="公司",

    device=device,

    max_new_tokens=100,

    temperature=0.8,

    top_k=20
)
```

现在每一步：

```text
Vocabulary
例如 800 Token

↓

Temperature

↓

只保留 Top20

↓

Softmax

↓

Sampling
```

那些概率极低、非常离谱的字符：

直接没有机会被抽中

所以 Top-K 经常能在：

多样性

和：

稳定性

之间取得更好的平衡。

---

## 二十七、比较不同 Top-K

试：

```text
top_k = 5

top_k = 20

top_k = 50

top_k = None
```

粗略：

```text
K 很小
↓
非常保守
候选少
可能重复

K 较大
↓
更多样

K=None
↓
整个 Vocabulary 都可以参与
```

我们的 Vocabulary 本身可能只有几百，所以：

```text
top_k=50
```

已经可能比较宽松。

---

## 二十八、第四次实验：Top-P

例如：

```python
text = generate(

    model=model,

    tokenizer=tokenizer,

    prompt="公司",

    device=device,

    max_new_tokens=100,

    temperature=0.8,

    top_p=0.9
)
```

意思：

每一步动态保留累计概率达到约 90% 的主要候选 Token。

如果模型很确定：

```text
润 90%
率 5%
...
```

候选集合可能很小。

如果模型很不确定：

很多 Token

各占几个百分点

候选集合自动变大。

这就是 Top-P 相比固定 Top-K 的灵活之处。

---

## 二十九、Temperature + Top-K + Top-P 可以一起用吗？

可以。

例如：

```python
text = generate(

    model=model,

    tokenizer=tokenizer,

    prompt="公司",

    device=device,

    max_new_tokens=200,

    temperature=0.8,

    top_k=50,

    top_p=0.9
)
```

处理顺序：

```text
Raw Logits
    ↓
Temperature
    ↓
Top-K Filter
    ↓
Top-P Filter
    ↓
Softmax
    ↓
Sampling
```

不过对于我们的 MiniGPT：

不必一上来把参数全开。

先分别实验，更容易理解每个参数的作用。

---

## 三十、一个非常重要的问题：Prompt 必须出现在 Vocabulary 中

我们的 CharacterTokenizer 是根据：

`corpus.txt`

建立的。

假设训练语料从没出现：

量

你输入：

```python
prompt = "量化投资"
```

当前 `encode()`：

```python
self.stoi[char]
```

会直接：

`KeyError`

因为 Day17 教学版 Tokenizer 没有：

`<UNK>`

---

## 三十一、为什么之前情感分类有 UNK，MiniGPT 却没有？

情感分类 Day11：

```text
<PAD>
<UNK>
```

因为我们需要处理任意输入文本。

MiniGPT Day17 为了：

尽量简化训练机制

使用：

```text
Corpus 中所有字符 = Vocabulary。
```

所以没有特殊 Token。

这在教学上没问题。

但工程上显然不够完整。

---

## 三十二、可以给 CharacterTokenizer 加 UNK 吗？

可以。

比如：

```text
<UNK> = 0
```

其他字符从 1 开始。

但注意：

一旦修改 Vocabulary，必须重新训练模型。

因为原来的：

Token ID

全部可能变化。

所以 Day19 不要修改昨天训练模型使用的 Tokenizer。

否则：

`best_model.pt`

和：

`tokenizer.json`

不匹配。

这是一个非常重要的模型工程原则：

> 训练完成以后，Vocabulary Mapping 不能随意改变。

## 三十三、现在给出完整 generate.py

为了避免你再自己拼接，下面是今天可以直接运行的完整版本。

```python
import torch
import torch.nn.functional as F

from mini_gpt import (
    GPTConfig,
    MiniGPT
)

from tokenizer import (
    CharacterTokenizer
)


# ============================================================
# 1. Device
# ============================================================

if torch.backends.mps.is_available():

    device = torch.device(
        "mps"
    )

else:

    device = torch.device(
        "cpu"
    )


print(
    "Device:",
    device
)


# ============================================================
# 2. Sampling Function
# ============================================================

def sample_next_token(
    logits,
    temperature=1.0,
    top_k=None,
    top_p=None
):


    # --------------------------------------------------------
    # Temperature
    # --------------------------------------------------------

    if temperature <= 0:

        raise ValueError(
            "temperature must be > 0"
        )


    logits = (
        logits
        /
        temperature
    )


    # --------------------------------------------------------
    # Top-K
    # --------------------------------------------------------

    if top_k is not None:


        top_k = min(
            top_k,
            logits.size(-1)
        )


        values, _ = torch.topk(

            logits,

            k=top_k,

            dim=-1
        )


        threshold = values[
            :,
            -1
        ].unsqueeze(-1)


        logits = logits.masked_fill(

            logits < threshold,

            float("-inf")
        )


    # --------------------------------------------------------
    # Top-P
    # --------------------------------------------------------

    if top_p is not None:


        if not (
            0.0
            <
            top_p
            <=
            1.0
        ):

            raise ValueError(
                "top_p must be in (0, 1]"
            )


        # Sort

        sorted_logits, sorted_indices = (
            torch.sort(

                logits,

                descending=True,

                dim=-1
            )
        )


        # Probability

        sorted_probs = F.softmax(

            sorted_logits,

            dim=-1
        )


        # Cumulative Probability

        cumulative_probs = torch.cumsum(

            sorted_probs,

            dim=-1
        )


        # Mask

        sorted_mask = (

            cumulative_probs

            >

            top_p
        )


        # Shift Right
        #
        # 保留第一个使累计概率超过 top_p 的 Token

        sorted_mask[
            :,
            1:
        ] = (

            sorted_mask[
                :,
                :-1
            ].clone()
        )


        sorted_mask[
            :,
            0
        ] = False


        # Apply Mask

        sorted_logits = (
            sorted_logits.masked_fill(

                sorted_mask,

                float("-inf")
            )
        )


        # Restore Vocabulary Order

        filtered_logits = torch.full_like(

            logits,

            float("-inf")
        )


        filtered_logits.scatter_(

            dim=-1,

            index=sorted_indices,

            src=sorted_logits
        )


        logits = filtered_logits


    # --------------------------------------------------------
    # Softmax
    # --------------------------------------------------------

    probabilities = F.softmax(

        logits,

        dim=-1
    )


    # --------------------------------------------------------
    # Sampling
    # --------------------------------------------------------

    next_token = torch.multinomial(

        probabilities,

        num_samples=1
    )


    return next_token


# ============================================================
# 3. Generate
# ============================================================

def generate(
    model,
    tokenizer,
    prompt,
    device,
    max_new_tokens=100,
    temperature=1.0,
    top_k=None,
    top_p=None,
    greedy=False
):


    # --------------------------------------------------------
    # Prompt -> Token IDs
    # --------------------------------------------------------

    token_ids = tokenizer.encode(
        prompt
    )


    if len(token_ids) == 0:

        raise ValueError(
            "Prompt cannot be empty."
        )


    # --------------------------------------------------------
    # Tensor
    #
    # [T]
    #
    # ->
    #
    # [1, T]
    # --------------------------------------------------------

    tokens = torch.tensor(

        [token_ids],

        dtype=torch.long,

        device=device
    )


    # --------------------------------------------------------
    # Evaluation Mode
    # --------------------------------------------------------

    model.eval()


    # --------------------------------------------------------
    # Generation
    # --------------------------------------------------------

    with torch.no_grad():


        for _ in range(
            max_new_tokens
        ):


            # =================================================
            # Context Window
            # =================================================

            context = tokens[
                :,
                -model.config.max_seq_len:
            ]


            # =================================================
            # Forward
            # =================================================

            logits = model(
                context
            )


            # =================================================
            # Last Position
            #
            # [B, T, V]
            #
            # ->
            #
            # [B, V]
            # =================================================

            next_token_logits = logits[
                :,
                -1,
                :
            ]


            # =================================================
            # Greedy
            # =================================================

            if greedy:


                next_token = torch.argmax(

                    next_token_logits,

                    dim=-1,

                    keepdim=True
                )


            # =================================================
            # Sampling
            # =================================================

            else:


                next_token = sample_next_token(

                    next_token_logits,

                    temperature=temperature,

                    top_k=top_k,

                    top_p=top_p
                )


            # =================================================
            # Append
            # =================================================

            tokens = torch.cat(

                [
                    tokens,
                    next_token
                ],

                dim=1
            )


    # --------------------------------------------------------
    # Tensor -> CPU -> List
    # --------------------------------------------------------

    generated_ids = (

        tokens[0]

        .detach()

        .cpu()

        .tolist()
    )


    # --------------------------------------------------------
    # Decode
    # --------------------------------------------------------

    return tokenizer.decode(
        generated_ids
    )


# ============================================================
# 4. Load Tokenizer
# ============================================================

tokenizer = CharacterTokenizer.load(

    "checkpoints/tokenizer.json"
)


print(
    "Vocabulary Size:",
    tokenizer.vocab_size
)


# ============================================================
# 5. Load Checkpoint
# ============================================================

checkpoint = torch.load(

    "checkpoints/best_model.pt",

    map_location=device
)


# ============================================================
# 6. Restore Config
# ============================================================

config = GPTConfig(

    **checkpoint[
        "config"
    ]
)


# ============================================================
# 7. Restore Model
# ============================================================

model = MiniGPT(
    config
)


model.load_state_dict(

    checkpoint[
        "model_state_dict"
    ]
)


model = model.to(
    device
)


model.eval()


print(
    "Checkpoint Epoch:",
    checkpoint["epoch"]
)


print(
    "Validation Loss:",
    checkpoint["val_loss"]
)


# ============================================================
# 8. Prompt
# ============================================================

prompt = "公司"


# ============================================================
# 9. Greedy
# ============================================================

print(
    "\n=============================="
)

print(
    "Greedy"
)

print(
    "==============================\n"
)


greedy_text = generate(

    model=model,

    tokenizer=tokenizer,

    prompt=prompt,

    device=device,

    max_new_tokens=100,

    greedy=True
)


print(
    greedy_text
)


# ============================================================
# 10. Temperature Sampling
# ============================================================

print(
    "\n=============================="
)

print(
    "Temperature = 0.8"
)

print(
    "==============================\n"
)


temperature_text = generate(

    model=model,

    tokenizer=tokenizer,

    prompt=prompt,

    device=device,

    max_new_tokens=100,

    temperature=0.8
)


print(
    temperature_text
)


# ============================================================
# 11. Top-K
# ============================================================

print(
    "\n=============================="
)

print(
    "Temperature 0.8 + Top-K 20"
)

print(
    "==============================\n"
)


top_k_text = generate(

    model=model,

    tokenizer=tokenizer,

    prompt=prompt,

    device=device,

    max_new_tokens=100,

    temperature=0.8,

    top_k=20
)


print(
    top_k_text
)


# ============================================================
# 12. Top-P
# ============================================================

print(
    "\n=============================="
)

print(
    "Temperature 0.8 + Top-P 0.9"
)

print(
    "==============================\n"
)


top_p_text = generate(

    model=model,

    tokenizer=tokenizer,

    prompt=prompt,

    device=device,

    max_new_tokens=100,

    temperature=0.8,

    top_p=0.9
)


print(
    top_p_text
)


# ============================================================
# 13. Top-K + Top-P
# ============================================================

print(
    "\n=============================="
)

print(
    "Temperature 0.8 + Top-K 20 + Top-P 0.9"
)

print(
    "==============================\n"
)


combined_text = generate(

    model=model,

    tokenizer=tokenizer,

    prompt=prompt,

    device=device,

    max_new_tokens=100,

    temperature=0.8,

    top_k=20,

    top_p=0.9
)


print(
    combined_text
)
```

到这里，今天的文本生成主程序完整了。

---

## 三十四、现在做第二件事：分析训练过程

Day18 保存了：

`checkpoints/training_history.pt`

里面：

- `train_loss`
- `val_loss`
- `lr`
- `grad_norm`

今天把它画出来。

创建：

`plot_training.py`

---

## 三十五、完整 plot_training.py

```python
import torch

import matplotlib.pyplot as plt


# ============================================================
# 1. Load Training History
# ============================================================

history = torch.load(

    "checkpoints/training_history.pt",

    map_location="cpu"
)


# ============================================================
# 2. Read Data
# ============================================================

train_loss = history[
    "train_loss"
]

val_loss = history[
    "val_loss"
]

learning_rate = history[
    "lr"
]

grad_norm = history[
    "grad_norm"
]


print(
    "Training Steps:",
    len(train_loss)
)


print(
    "Validation Points:",
    len(val_loss)
)


# ============================================================
# 3. Training Loss Curve
# ============================================================

plt.figure(
    figsize=(9, 5)
)


plt.plot(
    train_loss
)


plt.xlabel(
    "Training Step"
)


plt.ylabel(
    "Loss"
)


plt.title(
    "MiniGPT Training Loss"
)


plt.grid(
    True,
    alpha=0.3
)


plt.tight_layout()


plt.show()


# ============================================================
# 4. Validation Loss Curve
# ============================================================
#
# Day18 每个 Epoch 做一次 Validation，
# 所以横坐标这里使用 Epoch。
# ============================================================

plt.figure(
    figsize=(9, 5)
)


plt.plot(
    range(
        1,
        len(val_loss) + 1
    ),
    val_loss,
    marker="o"
)


plt.xlabel(
    "Epoch"
)


plt.ylabel(
    "Validation Loss"
)


plt.title(
    "MiniGPT Validation Loss"
)


plt.grid(
    True,
    alpha=0.3
)


plt.tight_layout()


plt.show()


# ============================================================
# 5. Learning Rate Curve
# ============================================================

plt.figure(
    figsize=(9, 5)
)


plt.plot(
    learning_rate
)


plt.xlabel(
    "Training Step"
)


plt.ylabel(
    "Learning Rate"
)


plt.title(
    "Warmup + Cosine Learning Rate"
)


plt.grid(
    True,
    alpha=0.3
)


plt.tight_layout()


plt.show()


# ============================================================
# 6. Gradient Norm Curve
# ============================================================

plt.figure(
    figsize=(9, 5)
)


plt.plot(
    grad_norm
)


plt.xlabel(
    "Training Step"
)


plt.ylabel(
    "Gradient Norm"
)


plt.title(
    "Gradient Norm"
)


plt.grid(
    True,
    alpha=0.3
)


plt.tight_layout()


plt.show()
```

运行：

```bash
python plot_training.py
```

今天不要只看生成结果。

这四张图其实是在回答：

模型到底是怎么学会的？

## 三十六、第一张图：Training Loss 怎么看？

比较健康的情况可能：

```text
Loss
│\
│ \
│  \_
│    \__
│       \____
│
└──────────────── Step
```

它不需要：

每一步严格下降

Mini-Batch Training 完全可能：

```text
4.2
3.9
4.1
3.7
3.8
3.4
...
```

存在波动。

真正应该看：

整体趋势是否下降。

---

## 三十七、为什么 Training Loss 会抖？

因为每一个 Batch：

包含的文本不同

例如：

Batch A
模型已经比较熟悉

Loss = 2.1

下一个：

Batch B
文本模式更难

Loss = 3.4

所以：

Mini-Batch Loss
本身就带有噪声。

这并不等于训练失败。

---

## 三十八、可以画平滑 Loss

如果曲线太抖，可以做 Moving Average。

例如：

```python
def moving_average(
    values,
    window=20
):

    if len(values) < window:

        return values


    result = []


    for i in range(
        len(values)
        -
        window
        +
        1
    ):

        average = sum(
            values[
                i:i + window
            ]
        ) / window


        result.append(
            average
        )


    return result
```

然后：

```python
smooth_loss = moving_average(
    train_loss,
    window=20
)


plt.plot(
    smooth_loss
)

plt.show()
```

这样更容易观察：

长期趋势

---

## 三十九、第二张图：Validation Loss

这张比 Training Loss 更重要。

理想：

```text
Validation Loss
│\
│ \
│  \
│   \__
│      \__
│
└──────────── Epoch
```

说明模型对：

没有参与训练的文本
也越来越好。

如果：

```text
Validation Loss
│\
│ \
│  \__
│     \__
│        \__
│           \____
│                \
│                 ↑
│                  \___
│                      ↑
└────────────────────── Epoch
```

先降后升：

Overfitting

Day14 的知识现在可以真正用在 GPT 上。

---

## 四十、第三张图：Learning Rate

Day15 我们设计：

Warmup
+
Cosine Decay

所以应该大致：

```text
LR
│
│        /\
│       /  \
│      /    \
│     /      ╲
│    /        ╲
│   /          ╲
│  /            ╲___
│ /
│/
└──────────────────── Step
```

如果不是这样，就检查：

- `global_step`
- `total_steps`
- `warmup_steps`
- `get_lr()`

有没有写错。

---

## 四十一、第四张图：Gradient Norm

Gradient Norm 不要求：

越来越小

它可能：

```text
0.8
1.2
0.7
1.8
0.9
...
```

关键观察：

- 是否长期极大？
- 是否突然爆炸？
- 是否出现 NaN？
- 是否长期接近 0？

例如：

```text
1
2
3
100
10000
NaN
```

明显不健康。

---

## 四十二、注意 Day18 记录的是“裁剪前 Grad Norm”

我们写：

```python
grad_norm = torch.nn.utils.clip_grad_norm_(
    model.parameters(),
    max_norm=1.0
)
```

这个函数返回：

裁剪前的 Total Gradient Norm。

所以曲线上完全可能出现：

GradNorm = 2.7

甚至：

10

虽然：

max_norm = 1.0

并不矛盾。

因为：

```text
2.7
=
裁剪前

实际进入 optimizer.step() 的梯度
=
已经被按比例裁剪
```

这是一个很容易误解的细节。

---

## 四十三、现在谈一个新的指标：Perplexity

语言模型除了 Cross Entropy，经常还会看到：

Perplexity

简称：

PPL

对于平均 Cross Entropy：

```text
PPL = e^Loss
```

例如：

Loss = 4

那么：

```text
PPL = e^4 ≈ 54.6
```

---

## 四十四、Perplexity 怎么理解？

可以非常粗略地理解为：

模型在每一步大概像是在多少个“有效候选”之间犹豫。

例如：

PPL = 100
说明不确定性比较高。

如果：

PPL = 5
模型预测更集中。

所以一般在同一数据、同一 Tokenizer、同一评估设置下：

```text
Loss ↓
↓
Perplexity ↓
通常意味着 Next-Token Prediction 改善。
```

---

## 四十五、计算我们 MiniGPT 的 PPL

假设最佳：

Val Loss = 3.2

那么：

```python
import math


val_loss = 3.2


perplexity = math.exp(
    val_loss
)


print(
    perplexity
)
```

约：

24.5

如果训练前：

Loss ≈ log(V)

那么：

```text
PPL ≈ V
```

这也很好理解。

随机模型面对 V 个 Token：

基本像在整个 Vocabulary 里瞎猜

---

## 四十六、但不要跨 Tokenizer 随便比较 PPL

这点非常重要。

比如：

```text
Model A
Character Tokenizer

Model B
BPE Tokenizer
```

两者一个 Token 表示的信息量完全不同。

所以：

```text
PPL A = 10

PPL B = 15
```

不能简单宣布：

A 一定比 B 强

Perplexity 的比较需要考虑：

- Tokenizer
- Dataset
- Tokenization 粒度
- Evaluation Protocol

---

## 四十七、我们的 MiniGPT 应该怎么评估？

今天这个教学模型，我建议从四个层面看。

### ① Training Loss

回答：

模型有没有学会训练语料？

### ② Validation Loss / PPL

回答：

模型对没直接参与训练的文本预测怎么样？

### ③ Generation Quality

观察：

- 语句是否像训练语料？
- 是否大量重复？
- 是否存在局部合理词组？
- 是否完全乱码？

### ④ Memorization

特别检查：

它是不是只在背训练语料？

比如拿生成文本搜索：

是不是直接复制 `corpus.txt` 中的长段落？

如果是，说明：

泛化能力有限

---

## 四十八、第一次训练结果不好，应该改什么？

不要一次修改十个参数。

按照工程实验思路，一次改变一个变量。

推荐顺序：

第一优先：
增加高质量 Corpus

第二：
训练更充分

第三：
检查 Validation / Overfitting

第四：
调整 Learning Rate

第五：
调整 Model Size

第六：
调整 Context Length

第七：
调整 Dropout / Weight Decay

第八：
改进 Tokenizer

对于我们现在这个项目：

数据量往往比把 4 层 Transformer 改成 8 层更值得优先处理。

---

## 四十九、如果模型严重重复怎么办？

例如：

公司发布公司发布公司发布公司发布……

可能来自：

- 训练数据太小 / 重复
- 模型过拟合
- Greedy Decoding
- Temperature 太低
- Top-K 太小
- 模型本身能力有限

可以分别实验：

```text
Greedy
↓

Temperature 0.8
↓

Top-K 20
↓

Top-P 0.9
```

看看是否改善。

但 Sampling 只能：

改变生成策略。

它不能把一个没训练好的模型 magically 变聪明。

---

## 五十、如果模型生成大量乱码怎么办？

例如：

公司净利。，资增告股险期司……

可能：

- 训练不足
- Temperature 太高
- Vocabulary 太小 / 语料不足
- 模型太小
- 上下文规律没学好

先试：

```text
temperature = 0.5
top_k = 10
```

如果仍然完全乱码，更应该回到：

- 训练
- 数据
- 模型

而不是继续疯狂调 Sampling。

---

## 五十一、一个非常重要的区别

今天要真正理解：

Training Parameters
和：
Generation Parameters

完全不同。

训练参数：

- Learning Rate
- Batch Size
- Epoch
- Weight Decay
- Dropout
- Warmup
- Model Size

它们会：

改变模型本身。

生成参数：

- Temperature
- Top-K
- Top-P
- Greedy

它们：

不改变模型参数，只改变如何从模型预测分布中选择下一个 Token。

这两类参数一定不要混。

---

## 五十二、建议做一个生成对照实验

固定：

Prompt = "公司"

然后：

| 实验 | Temperature | Top-K | Top-P | Greedy |
|------|-------------|-------|-------|--------|
| A | — | — | — | Yes |
| B | 0.5 | — | — | No |
| C | 0.8 | 20 | — | No |
| D | 0.8 | — | 0.9 | No |
| E | 0.8 | 20 | 0.9 | No |
| F | 1.2 | 50 | 0.95 | No |

把每个结果保存下来。

然后比较：

- 重复度
- 通顺程度
- 多样性
- 离谱程度

这比只运行一次生成有价值很多。

---

## 五十三、为什么同一个 Sampling 配置每次结果不同？

因为：

```python
torch.multinomial(...)
```

本身是随机抽样。

所以：

同一个模型
+
同一个 Prompt
+
同一个 Temperature

仍可能生成不同文本。

如果实验时想复现：

```python
torch.manual_seed(
    42
)
```

再生成。

这样更方便比较不同策略。

---

## 五十四、Greedy 为什么每次都一样？

因为：

```python
torch.argmax(...)
```

没有随机性。

只要：

- 模型相同
- Prompt 相同
- 推理状态相同

结果通常就是确定的。

所以 Greedy 很适合：

- Debug
- Regression Test
- 模型版本比较

因为不会受到随机 Sampling 干扰。

---

## 五十五、今天的工程目录

Day19 完成以后：

```text
mini_gpt_project/
│
├── mini_gpt.py
├── tokenizer.py
├── lm_dataset.py
├── corpus.txt
├── train.py
│
├── generate.py
├── plot_training.py
│
└── checkpoints/
    ├── best_model.pt
    ├── tokenizer.json
    └── training_history.pt
```

现在整个系统已经形成：

```text
DATA
├── corpus
├── tokenizer
└── dataset

MODEL
└── MiniGPT

TRAINING
├── loss
├── AdamW
├── scheduler
├── validation
└── checkpoint

INFERENCE
├── greedy
├── temperature
├── top-k
└── top-p

ANALYSIS
├── train loss
├── val loss
├── LR
├── grad norm
└── perplexity
```

这已经是一个真正的小型语言模型项目结构。

---

## 五十六、Day19 今日作业

1. 为什么生成时只使用最后一个位置的 Logits？
2. 什么叫 Autoregressive Generation？
3. Greedy Decoding 的优点和缺点是什么？
4. Temperature < 1 和 > 1 分别会产生什么效果？
5. 为什么 Temperature 不能等于 0？
6. Top-K 和 Top-P 最大区别是什么？
7. 为什么 Top-P 的候选 Token 数量不是固定的？
8. 为什么生成超过 max_seq_len 后要截断 Context？
9. Training Parameter 和 Generation Parameter 有什么本质区别？
10. 什么是 Perplexity？它和 Cross Entropy 有什么关系？
11. 为什么不能跨不同 Tokenizer 简单比较 PPL？
12. 如果生成文本大量重复，你应该从哪些方向排查？

---

## 五十七、作业参考答案

### 1. 为什么只用最后位置 Logits？

输入：

公司预计

模型会输出每个位置：

```text
公 → 下一个 Token 分布
司 → 下一个 Token 分布
预 → 下一个 Token 分布
计 → 下一个 Token 分布
```

但当前生成需要回答：

整个 Prompt 后面应该接什么？

所以使用：

```python
logits[:, -1, :]
```

即最后一个位置。

### 2. Autoregressive Generation

自回归生成：

每次生成一个 Token，再把生成结果加入上下文，继续预测下一个 Token。

```text
Prompt
↓
Token1
↓
Prompt + Token1
↓
Token2
↓
Prompt + Token1 + Token2
↓
...
```

因此模型自己的输出会成为下一步输入的一部分。

### 3. Greedy

优点：

- 简单
- 确定
- 容易 Debug

缺点：

- 缺乏多样性
- 容易陷入局部重复
- 不一定得到整体更自然的序列

### 4. Temperature

T < 1
概率分布更尖锐：

- 更保守
- 更确定

而：

T > 1
概率更平坦：

- 更多样
- 更随机
- 更容易出现低概率内容

### 5. 为什么不能等于 0？

因为：

```text
logits' = logits / T
```

T = 0 会发生除零。

如果需要完全确定性：

使用 Greedy
即可。

### 6. Top-K vs Top-P

Top-K：

固定保留概率最高的 K 个 Token。

Top-P：

动态保留累计概率达到 P 的最小候选集合。

所以：

```text
Top-K
控制数量

Top-P
控制概率质量
```

### 7. 为什么 Top-P 的候选数量是动态的？

刚才说到，如果模型不确定：

```text
A  10%
B   9%
C   8%
D   7%
E   6%
F   5%
...
```

如果：

top_p = 0.9

可能需要保留很多 Token 才能累计到 90%。

而如果：

```text
A  80%
B  12%
C   3%
...
```

那么：

A + B = 92%

可能只需要：

2 个 Token

所以 Top-P：

根据当前模型的概率分布，动态决定候选集合大小。

这就是它与固定 Top-K 最核心的区别。

### 8. 为什么超过 max_seq_len 后要截断 Context？

我们的模型：

max_seq_len = 64

Position Embedding 只定义：

Position 0～63

所以不能直接送入：

100 个 Token

我们：

```python
context = tokens[
    :,
    -model.config.max_seq_len:
]
```

只保留最近的 64 个 Token。

因此：

完整生成文本
可以超过 64 Token，但：

模型每一步实际看到的上下文
最多只有 64 Token。

### 9. Training Parameters 和 Generation Parameters 有什么区别？

训练参数：

- Learning Rate
- Batch Size
- Epoch
- Dropout
- Weight Decay
- Model Size
- Warmup

会影响：

模型参数到底学成什么样。

也就是会改变：

Weights

而生成参数：

- Temperature
- Top-K
- Top-P
- Greedy

不会重新训练模型。

它们只决定：

如何从已经训练好的模型输出分布中选择下一个 Token。

可以记：

```text
Training
=
改变模型

Generation
=
使用模型
```

### 10. 什么是 Perplexity？

Perplexity：

```text
PPL = e^Loss
```

其中 Loss 通常是平均 Token Cross Entropy。

例如：

Loss = 3

那么：

```text
PPL = e^3 ≈ 20.1
```

可以粗略理解：

模型每一步的预测不确定程度。

在同一 Tokenizer、同一数据和同一评估方式下：

```text
Loss ↓
↓
PPL ↓
通常意味着 Next-Token Prediction 改善。
```

### 11. 为什么不能跨 Tokenizer 简单比较 PPL？

因为不同 Tokenizer 的：

- Token 粒度
- Vocabulary
- 每 Token 信息量

完全不同。

例如：

Character Tokenizer：

```text
人工智能
=
4 Token
```

另一个 Tokenizer 可能：

```text
人工智能
=
1～2 Token
```

预测任务本身已经不同。

所以：

PPL = 10
和另一个模型：
PPL = 15

如果 Tokenizer、Dataset、评估方法不同，不能简单据此判断模型优劣。

### 12. 如果生成文本大量重复，应该检查什么？

可以分两层。

第一层：
Generation

检查：

- 是不是用了 Greedy？
- Temperature 是否太低？
- Top-K 是否太小？

可以尝试：

```text
Temperature = 0.7～1.0

Top-K = 20～50

Top-P = 0.9～0.95
```

但第二层更重要：
Model / Training

检查：

- Corpus 是不是太小？
- Corpus 是不是大量重复？
- 模型是否严重 Overfit？
- 训练是否充分？
- Validation Loss 怎么样？
- 模型容量是否合理？

Sampling 只能调整：

怎么选 Token

不能修复一个没有学好的模型。

---

## 五十八、今天建议你真正做的三个实验

Day19 不应该只运行一次。

### 实验一：固定 Prompt 比较生成策略

固定：

Prompt：

公司

依次运行：

- Greedy
- Temperature 0.5
- Temperature 0.8
- Temperature 1.2
- Temperature 0.8 + Top-K 20
- Temperature 0.8 + Top-P 0.9
- Temperature 0.8 + Top-K 20 + Top-P 0.9

然后自己判断：

- 哪一个重复最多？
- 哪一个最稳定？
- 哪一个最丰富？
- 哪一个最容易乱码？

这比死记 Sampling 定义有效得多。

### 实验二：换 Prompt

例如训练语料里存在这些字符，可以尝试：

- 公司
- 净利润
- 营业收入
- 投资者
- 风险
- 股票
- 业绩

观察模型是否根据不同 Prompt：

进入不同的局部语言模式

例如：

净利润
后面可能更容易出现：

- 同比
- 增长
- 下降

如果真的出现这种倾向：

说明模型已经开始利用 Context，而不只是无条件随机生成。

### 实验三：看四张训练曲线

运行：

```bash
python plot_training.py
```

然后自己回答：

- Training Loss 是否整体下降？
- Validation Loss 最低在哪个 Epoch？
- 有没有 Overfitting？
- Warmup 是否正确？
- Cosine Decay 是否正确？
- Gradient Norm 有没有异常？

这实际上是一次：

MiniGPT Training Review

---

## 五十九、一个很重要的实验：Random Model VS Trained Model

这个实验我特别建议做。

创建一个全新的：

```python
random_model = MiniGPT(
    config
).to(device)
```

不要加载 Checkpoint。

然后同样：

Prompt = "公司"

生成 100 Token。

你很可能看到：

公司利险收投润股营预司增……

几乎乱码。

然后换成：

trained model

可能：

公司发布年度业绩公告……

即使并不完美，通常也会开始出现训练语料中的：

- 字符组合
- 词语组合
- 句式结构

这就是最直观的：

Training 到底改变了什么。

---

## 六十、你甚至可以观察一个 Prompt 的概率变化

这是更进阶但非常值得做的实验。

例如：

Prompt：

净利

训练前模型：

下一个字符概率：

```text
润 0.1%
公 0.2%
风 0.1%
……
几乎随机。
```

训练后：

```text
润 70%
率 5%
增 3%
……
```

如果出现这种变化，就说明模型真的学到了：

净利 → 润

这种语言统计关系。

---

## 六十一、可以写一个 Top Token 查看函数

加入：

```python
def show_top_tokens(
    model,
    tokenizer,
    prompt,
    device,
    top_n=10
):

    token_ids = tokenizer.encode(
        prompt
    )


    tokens = torch.tensor(

        [token_ids],

        dtype=torch.long,

        device=device
    )


    context = tokens[
        :,
        -model.config.max_seq_len:
    ]


    model.eval()


    with torch.no_grad():

        logits = model(
            context
        )


        last_logits = logits[
            0,
            -1,
            :
        ]


        probabilities = F.softmax(

            last_logits,

            dim=-1
        )


        values, indices = torch.topk(

            probabilities,

            k=top_n
        )


    print(
        f"\nPrompt: {prompt}"
    )


    for probability, token_id in zip(
        values,
        indices
    ):

        char = tokenizer.decode(
            [token_id.item()]
        )


        print(

            repr(char),

            f"{probability.item():.2%}"
        )
```

然后：

```python
show_top_tokens(

    model,

    tokenizer,

    "净利",

    device,

    top_n=10
)
```

你就能直接看到：

```text
'润'   65.32%
'率'    8.11%
'增'    4.20%
...
```

具体数值取决于你的模型。

这个实验特别有价值，因为它把：

```text
Logits
↓
Softmax
↓
Next Token Distribution
```

真正可视化成人能看懂的结果。

---

## 六十二、现在重新理解“语言模型”

经过 Day16～19，你应该不再把语言模型理解成：

“输入问题，它神奇地回答问题。”

从底层看，我们自己的 MiniGPT 做的始终只有：

```text
Context
↓
Transformer
↓
Vocabulary Logits
↓
Next Token Distribution
```

然后：

```text
选择一个 Token
↓
Append
↓
重新 Forward
↓
再选一个 Token
```

不断重复。

最终才出现：

- 一句话
- 一段文字

这就是：

复杂生成行为如何从 Next-Token Prediction 中产生。

---

## 六十三、但真正的 ChatGPT 为什么强这么多？

我们的 MiniGPT：

- 百万级参数
- 几千 / 几万字符
- 字符级 Tokenizer
- 64 Context
- 从零训练

现代大型语言模型则涉及远大得多的：

- 模型规模
- 训练数据规模
- Tokenizer 质量
- 训练计算量
- Context Length
- 数据清洗
- 训练稳定性工程
- 后训练
- 指令微调
- 偏好 / 对齐训练
- 工具使用
- 推理系统

所以：

我们今天不是“复制了一个 ChatGPT”。

而是亲手实现了：

现代自回归 Transformer Language Model 最核心的机制。

这个区别非常重要。

---

## 六十四、这对后面的 Agent 学习有什么意义？

非常大。

以后 Agent 里你会写：

```text
User
↓
LLM
↓
Tool Call
↓
Tool Result
↓
LLM
↓
Final Answer
```

很多人学 Agent 时，只知道：

```python
client.chat(...)
```

模型内部完全是黑盒。

而你现在已经知道：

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
Sampling
↓
Token
```

所以以后我们讲：

- System Prompt
- Context
- Tool Schema
- Function Calling
- Memory
- RAG
- Agent Loop

你会更容易理解：

Agent 本质上是在围绕语言模型建立一个外部执行系统。

---

## 六十五、这对后面的量化有什么意义？

同样很大。

以后我们的量化 AI Agent 可能：

```text
行情
公告
新闻
财报
因子
持仓
↓
Agent
↓
调用量化工具
↓
分析
↓
生成研究结论
```

但核心 LLM：

依然是模型

而量化预测模型：

- CatBoost
- LightGBM
- MLP
- Transformer

又是另一层。

最终我们想做的其实是：

```text
                 Quant Agent
                     │
        ┌────────────┼────────────┐
        ↓            ↓            ↓
      LLM         Quant Model     Tools
        │            │            │
   理解/推理      收益预测      数据/回测
        └────────────┼────────────┘
                     ↓
                Research System
```

所以第一阶段学 MiniGPT 并不是绕远路。

它是在建立整个 AI Quant Engineer 课程最底层的模型认知。

---

## 六十六、Day19 最重要的一句话

训练决定模型“学到了什么”，生成策略决定我们“怎样从模型学到的概率分布中选择下一个 Token”。

因此一定区分：

```text
训练不好
≠
靠 Temperature 救回来

生成不好
≠
一定要重新训练
```

你要先判断问题到底发生在：

Model / Training
还是：
Decoding / Sampling

这是非常重要的模型工程思维。

---

## 六十七、Day19 完成状态

现在我们的 MiniGPT：

```text
Tokenizer           ✅
Dataset             ✅
Transformer         ✅
Causal Attention    ✅
Loss                ✅
Backward            ✅
AdamW               ✅
Scheduler           ✅
Gradient Clip       ✅
Validation          ✅
Checkpoint          ✅
Greedy              ✅
Temperature         ✅
Top-K               ✅
Top-P               ✅
Text Generation     ✅
Training Analysis   ✅
```

也就是说：

我们已经从零完成了一个小型语言模型的完整生命周期。

只剩第一阶段最后一天：

**Day20：MiniGPT 第一阶段综合项目答辩**

Day20 我建议不再堆新的模型知识，而是做一次真正的项目验收。

我们会把 Day16～19 整理成最终工程，并要求你能够从头解释：

- 文本为什么要 Tokenizer？
- Embedding 为什么需要？
- 为什么要 Position？
- Q/K/V 是什么？
- 为什么要 Multi-Head？
- 为什么必须 Causal Mask？
- Residual 和 LayerNorm 干什么？
- FFN 为什么存在？
- 为什么输出 [B, T, V]？
- X/Y 为什么 Shift？
- CrossEntropy 怎么训练？
- Backward 做什么？
- AdamW 做什么？
- 为什么 Warmup？
- 为什么 Gradient Clipping？
- 为什么 Validation？
- 为什么 Checkpoint？
- 为什么只取最后一个 Logit 生成？
- Temperature / Top-K / Top-P 有什么区别？

然后再做一个小型模型改造任务，作为第一阶段真正的结业项目。

到 Day20 完成后，我们就可以正式进入下一阶段：

用真实金融数据训练自己的量化预测模型——PE、PB、ROE、Momentum → Future Return → IC/RankIC → Top-K → Backtest。

---

## Day19 小结

今天我们完成了 MiniGPT 从训练到生成的最后一环：

1. 理解 Autoregressive Generation：只取最后一个位置的 Logits，逐 Token 追加
2. 实现 Greedy Decoding：确定性强，但容易重复
3. 实现 Temperature Sampling：控制概率分布尖锐程度
4. 实现 Top-K / Top-P：过滤低质量候选，动态或固定保留核心集合
5. 写出完整 `generate.py`，加载 `best_model.pt` 真正生成文字
6. 写出 `plot_training.py`，分析 Train Loss / Val Loss / LR / Grad Norm
7. 引入 Perplexity：`PPL = e^Loss`
8. 分清 Training Parameters 与 Generation Parameters
9. 通过对照实验理解：训练决定学到什么，解码决定怎么选下一个 Token

Day19 最重要的一句话：

**训练决定模型“学到了什么”，生成策略决定我们“怎样从模型学到的概率分布中选择下一个 Token”。**

下一课：**Day20 — MiniGPT 第一阶段综合项目答辩**
