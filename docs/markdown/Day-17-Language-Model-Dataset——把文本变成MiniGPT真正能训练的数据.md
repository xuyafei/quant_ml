# Day 17：Language Model Dataset——把文本变成 MiniGPT 真正能训练的数据

Day16，我们已经完成了第一阶段最重要的模型：

```python
class MiniGPT(nn.Module):
    ...
```

现在它能够：

```text
Token IDs [B, T]
      ↓
    MiniGPT
      ↓
Logits [B, T, V]
```

但目前它仍然是一个随机模型。

今天我们要解决训练前最后一个问题：

> GPT 到底拿什么数据训练？一篇文章怎么变成 X 和 Y？

今天会重点掌握：

```text
Tokenizer
    ↓
Token Stream
    ↓
Context Length
    ↓
Sliding Window
    ↓
X / Y Shift
    ↓
Dataset
    ↓
DataLoader
    ↓
[B, T] → MiniGPT → [B, T, V]
```

这节课结束以后，Day18 就可以真正开始训练自己的 MiniGPT。

---

## 一、先从最核心的问题开始

假设训练文本只有：

```text
我喜欢学习人工智能
```

暂时假设 Tokenizer 得到：

```text
我        → 10
喜欢      → 20
学习      → 30
人工智能  → 40
```

所以：

```text
[10, 20, 30, 40]
```

GPT 的任务是什么？

Day8 已经学过：

**Next Token Prediction**

也就是：

看到：

```text
我
```

预测：

```text
喜欢
```

继续：

看到：

```text
我 喜欢
```

预测：

```text
学习
```

继续：

看到：

```text
我 喜欢 学习
```

预测：

```text
人工智能
```

---

## 二、其实不需要构造三条独立训练数据

我们可以直接：

```text
原始：

[10, 20, 30, 40]
```

构造：

```text
X:

[10, 20, 30]
```

和：

```text
Y:

[20, 30, 40]
```

也就是：

```python
x = tokens[:-1]

y = tokens[1:]
```

Y 相对于 X：

向左错开一个 Token。

这就是语言模型训练中最重要的数据构造方式之一：

**X / Y Shift**

---

## 三、一个 X / Y 实际上包含多个训练目标

假设：

```text
X = [10, 20, 30]

Y = [20, 30, 40]
```

并不是只有：

```text
[10, 20, 30] → 40
```

一个训练目标。

实际上：

**位置 0：**

```text
X = 10
Y = 20

模型学习：
我 → 喜欢
```

**位置 1：**

```text
X = 10 20
Y = 30

模型学习：
我 喜欢 → 学习
```

**位置 2：**

```text
X = 10 20 30
Y = 40

模型学习：
我 喜欢 学习 → 人工智能
```

之所以可以同时训练，是因为 Day6 的：

**Causal Mask**

保证位置 0：

看不到位置 1、2

位置 1：

看不到位置 2

所以一个长度为：

```text
T
```

的训练 Sample，实际上提供：

```text
T 个 Next Token Prediction
```

目标。

这点非常重要。

---

## 四、把 Day6、Day10、Day17 连起来

现在终于可以看到整个逻辑：

```text
                X
          [10, 20, 30]
               ↓
            MiniGPT
               ↓
       Logits [T, V]
               ↓
        Causal Mask 保证
        每个位置看不到未来
               ↓
      ┌────────┼────────┐
      ↓        ↓        ↓
    Pos0      Pos1      Pos2
      ↓        ↓        ↓
    预测 20   预测 30   预测 40
      ↑        ↑        ↑
      └────────┼────────┘
               ↓
        Target Y
        [20, 30, 40]
               ↓
        CrossEntropy
               ↓
             Loss
```

Day6 的 Mask 到今天才真正体现出训练意义。

---

## 五、但真实文章可能非常长

比如我们有一篇：

10 万 Token

MiniGPT：

```python
max_seq_len = 128
```

显然不能：

```text
100000 Token
↓
一次全部送进模型
```

所以需要把长 Token Stream 切成很多：

**Context Window**

例如：

```text
原始：

0 1 2 3 4 5 6 7 8 9 10 11 ...
```

如果：

```text
context_length = 4
```

可以切：

```text
X1:
0 1 2 3

Y1:
1 2 3 4
```

然后：

```text
X2:
4 5 6 7

Y2:
5 6 7 8
```

继续：

```text
X3:
8 9 10 11

Y3:
9 10 11 12
```

---

## 六、什么是 Context Length？

Context Length：

模型一次看到多少个 Token。

例如：

```python
context_length = 128
```

意味着一个训练 Sample：

```text
X.shape = [128]

Y.shape = [128]
```

经过 DataLoader：

```text
Batch Size = 32
```

变成：

```text
X:

[32, 128]

Y:

[32, 128]
```

进入 MiniGPT：

```text
[32, 128]
↓
MiniGPT
↓
[32, 128, V]
```

然后：

```text
Logits:
[B, T, V]

Targets:
[B, T]
```

正好就是 Day10 学过的结构。

---

## 七、Context Length 和 max_seq_len

Day16：

```python
GPTConfig(
    max_seq_len=128
)
```

Day17：

```python
context_length = 128
```

通常需要：

```text
context_length
<=
max_seq_len
```

否则 Dataset 给模型：

256 Token

而 Position Embedding 只支持：

128

模型就会报错。

所以：

Model Config

和：

Dataset Config

不是完全独立的。

---

## 八、什么是 Sliding Window？

如果 Token：

```text
[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
```

Context：

```text
4
```

最简单切法：

```text
0 1 2 3
4 5 6 7
```

这叫：

```text
stride = 4
```

即：

每次窗口移动 4 个 Token。

但也可以：

```text
stride = 1
```

得到：

```text
Window1:
0 1 2 3

Window2:
1 2 3 4

Window3:
2 3 4 5

Window4:
3 4 5 6
...
```

这就是：

**Sliding Window**

---

## 九、Stride 有什么作用？

假设：

```text
context_length = 128
stride = 128
```

```text
Window1:
0～127

Window2:
128～255
```

几乎没有重叠。

优点：

- 样本少
- 训练快
- 重复少

```text
stride = 64
```

```text
Window1:
0～127

Window2:
64～191
```

重叠：

64 Token

```text
stride = 1
```

大量重叠：

```text
0～127
1～128
2～129
3～130
...
```

样本数量巨大。

优点：

充分利用数据

缺点：

- 重复非常多
- 训练成本大
- 样本高度相关

所以：

> Stride 也是 Dataset 的重要超参数。

---

## 十、先手写一个数字版 Dataset

今天先不碰真实文本。

创建：

`day17_sliding_window.py`

```python
import torch

from torch.utils.data import Dataset


class LanguageModelDataset(Dataset):

    def __init__(
        self,
        token_ids,
        context_length,
        stride
    ):

        self.inputs = []

        self.targets = []


        # ====================================================
        # Sliding Window
        # ====================================================

        for start in range(
            0,
            len(token_ids)
            -
            context_length,
            stride
        ):

            # ------------------------------------------------
            # Input
            # ------------------------------------------------

            x = token_ids[
                start:
                start + context_length
            ]


            # ------------------------------------------------
            # Target
            #
            # 相对于 Input 向右移动一个 Token
            # ------------------------------------------------

            y = token_ids[
                start + 1:
                start + context_length + 1
            ]


            self.inputs.append(
                torch.tensor(
                    x,
                    dtype=torch.long
                )
            )


            self.targets.append(
                torch.tensor(
                    y,
                    dtype=torch.long
                )
            )


    def __len__(self):

        return len(
            self.inputs
        )


    def __getitem__(
        self,
        index
    ):

        return (
            self.inputs[index],
            self.targets[index]
        )


# ============================================================
# Test
# ============================================================

tokens = list(
    range(20)
)


dataset = LanguageModelDataset(

    token_ids=tokens,

    context_length=4,

    stride=4
)


print(
    "Dataset Size:",
    len(dataset)
)


for i in range(
    len(dataset)
):

    x, y = dataset[i]

    print(
        f"\nSample {i}"
    )

    print(
        "X:",
        x
    )

    print(
        "Y:",
        y
    )
```

你应该看到类似：

```text
Sample 0

X:
[0, 1, 2, 3]

Y:
[1, 2, 3, 4]
```

然后：

```text
Sample 1

X:
[4, 5, 6, 7]

Y:
[5, 6, 7, 8]
```

这就是 GPT Dataset 最核心的结构。

---

## 十一、把 stride=4 改成 stride=1

```python
dataset = LanguageModelDataset(
    token_ids=tokens,
    context_length=4,
    stride=1
)
```

现在：

```text
Sample0

X:
0 1 2 3

Y:
1 2 3 4
```

Sample1：

```text
X:
1 2 3 4

Y:
2 3 4 5
```

Sample2：

```text
X:
2 3 4 5

Y:
3 4 5 6
```

你会非常直观地理解：

Sliding Window 到底是什么。

---

## 十二、但是现在 Dataset 有个工程问题

刚才我们在 `__init__()` 里把所有：

X

Y

提前生成并保存：

```python
self.inputs
self.targets
```

小数据没问题。

如果：

10 亿 Token

就非常浪费内存。

更合理的 Dataset：

只保存原始 Token Stream，`__getitem__()` 时再切片。

这是更工程化的写法。

---

## 十三、升级版 LanguageModelDataset

```python
class LanguageModelDataset(Dataset):

    def __init__(
        self,
        token_ids,
        context_length,
        stride
    ):

        self.token_ids = torch.tensor(
            token_ids,
            dtype=torch.long
        )

        self.context_length = (
            context_length
        )

        self.stride = (
            stride
        )


        # ====================================================
        # 可以产生多少 Window
        # ====================================================

        available = (

            len(token_ids)

            -
            context_length

            -
            1
        )


        if available < 0:

            self.num_samples = 0

        else:

            self.num_samples = (

                available
                //
                stride

                +
                1
            )


    def __len__(self):

        return self.num_samples


    def __getitem__(
        self,
        index
    ):

        start = (
            index
            *
            self.stride
        )


        end = (
            start
            +
            self.context_length
        )


        x = self.token_ids[
            start:end
        ]


        y = self.token_ids[
            start + 1:
            end + 1
        ]


        return (
            x,
            y
        )
```

这个版本更值得保留。

---

## 十四、验证 Dataset 长度公式

假设：

```text
Token Count = 20

Context = 4

Stride = 4
```

需要每个 Sample 至少：

4 个 Input

+

后面 1 个 Target Token

有效起点：

```text
0
4
8
12
```

所以：

4 个 Sample

公式：

```text
available
=
20 - 4 - 1
=
15
```

然后：

```text
15 // 4 + 1
=
4
```

正确。

---

## 十五、为什么最后需要多一个 Token？

这是一个非常好的检查题。

如果：

```text
context_length = 4
```

X：

```text
[10, 20, 30, 40]
```

Y 必须：

```text
[20, 30, 40, 50]
```

所以至少需要：

5 Token

才能产生：

4 个训练位置

也就是：

```text
context_length + 1
```

个原始 Token。

---

## 十六、接入 DataLoader

```python
from torch.utils.data import DataLoader


loader = DataLoader(

    dataset,

    batch_size=2,

    shuffle=True
)
```

然后：

```python
for x, y in loader:

    print(
        "X Shape:",
        x.shape
    )

    print(
        "Y Shape:",
        y.shape
    )

    break
```

得到：

```text
X Shape:
[2, 4]

Y Shape:
[2, 4]
```

现在：

```text
B = 2
T = 4
```

这已经完全符合 MiniGPT 输入。

---

## 十七、第一次把 Day16 和 Day17 接起来

现在可以：

```python
logits = model(
    x
)
```

如果：

```python
vocab_size = 100
```

那么：

```text
x:

[2, 4]
```

经过：

MiniGPT

得到：

```text
logits:

[2, 4, 100]
```

Target：

```text
y:

[2, 4]
```

然后：

```python
loss = F.cross_entropy(

    logits.reshape(
        -1,
        vocab_size
    ),

    y.reshape(-1)
)
```

Shape：

```text
Logits:

[2, 4, 100]
↓
[8, 100]


Target:

[2, 4]
↓
[8]
```

也就是：

8 次 100 分类任务。

这就是 GPT Training Loss。

## 十八、今天做一次 Forward + Loss，但不训练

这是 Day17 非常重要的实践。

创建：

`day17_model_dataset_test.py`

假设：

```text
day17/
├── mini_gpt.py
├── lm_dataset.py
└── day17_model_dataset_test.py
```

`mini_gpt.py` 直接使用 Day16。

`lm_dataset.py` 放今天的 LanguageModelDataset。

测试：

```python
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader

from mini_gpt import (
    GPTConfig,
    MiniGPT
)

from lm_dataset import (
    LanguageModelDataset
)


# ============================================================
# 1. 模拟 Token Stream
# ============================================================

token_ids = [

    i % 100

    for i in range(1000)
]


# ============================================================
# 2. Config
# ============================================================

config = GPTConfig(

    vocab_size=100,

    max_seq_len=32,

    embed_dim=64,

    num_heads=4,

    num_layers=2,

    ff_dim=256,

    dropout=0.1
)


# ============================================================
# 3. Dataset
# ============================================================

dataset = LanguageModelDataset(

    token_ids=token_ids,

    context_length=32,

    stride=32
)


# ============================================================
# 4. DataLoader
# ============================================================

loader = DataLoader(

    dataset,

    batch_size=4,

    shuffle=True
)


# ============================================================
# 5. Model
# ============================================================

model = MiniGPT(
    config
)


# ============================================================
# 6. 取一个 Batch
# ============================================================

x, y = next(
    iter(loader)
)


print(
    "X Shape:",
    x.shape
)


print(
    "Y Shape:",
    y.shape
)


# ============================================================
# 7. Forward
# ============================================================

logits = model(
    x
)


print(
    "Logits Shape:",
    logits.shape
)


# ============================================================
# 8. Cross Entropy
# ============================================================

loss = F.cross_entropy(

    logits.reshape(
        -1,
        config.vocab_size
    ),

    y.reshape(-1)
)


print(
    "Loss:",
    loss.item()
)
```

运行以后应该：

```text
X Shape:
[4, 32]

Y Shape:
[4, 32]

Logits Shape:
[4, 32, 100]

Loss:
大约某个数值
```

---

## 十九、随机模型的 Loss 大概应该是多少？

这是今天一个很有意思的新知识。

假设：

```text
Vocabulary Size = 100
```

随机模型如果对所有 Token 差不多：

```text
P(correct)
≈
1/100
```

Cross Entropy：

```text
-log(1/100) = log(100)
```

约：

```text
4.605
```

是非常合理的。

如果：

```text
V = 5000
```

那么：

```text
log(5000) ≈ 8.52
```

所以随机模型初始 Loss 大约：

```text
8.5
```

也很正常。

这个知识非常实用。

以后 Day18 训练时，如果：

```text
Vocabulary = 5000

初始 Loss ≈ 8～9
```

不用慌。

但如果一开始：

```text
Loss = 10000
```

或者：

```text
NaN
```

就应该检查：

- Dataset
- Target Shift
- Model
- Learning Rate
- 数值稳定性

---

## 二十、为什么 log(V) 是一个很好的 Sanity Check？

假设完全随机猜：

100 个 Token

每个：

1%

正确 Token：

```text
p = 0.01
```

Cross Entropy：

```text
-log(0.01) = 4.605
```

所以：

> 随机语言模型的初始 Loss 应该大致和词表大小有关。

这是训练 LLM 时非常好用的第一层检查。

---

## 二十一、现在开始使用真正文本

前面的：

```python
token_ids = [
    i % 100
    for i in range(1000)
]
```

只是为了验证数据管线。

真正训练应该：

```text
Text
↓
Tokenizer
↓
Token IDs
↓
LanguageModelDataset
```

今天我们先做一个教学版字符级 Tokenizer。

这样 Day18 可以真正训练，而不依赖外部 Tokenizer。

---

## 二十二、为什么先使用 Character-Level Tokenizer？

例如：

```text
人工智能正在改变世界
```

直接：

```text
人
工
智
能
正
在
改
变
世
界
```

每个字符一个 Token。

优点：

- 实现简单
- 完全可控
- 非常适合学习 GPT 训练
- 中文天然容易观察

缺点：

- 效率不高
- 语义单位比较粗糙
- 词表设计不够好
- 与现代 LLM Tokenizer 差距较大

但我们的目标是：

自己训练 MiniGPT，理解完整过程。

所以非常合适。

---

## 二十三、实现 CharacterTokenizer

创建：

`tokenizer.py`

```python
class CharacterTokenizer:

    def __init__(
        self,
        text
    ):

        # ====================================================
        # 获取所有不同字符
        # ====================================================

        characters = sorted(
            list(
                set(text)
            )
        )


        # ====================================================
        # Character -> ID
        # ====================================================

        self.stoi = {

            char: index

            for index, char
            in enumerate(
                characters
            )
        }


        # ====================================================
        # ID -> Character
        # ====================================================

        self.itos = {

            index: char

            for char, index
            in self.stoi.items()
        }


        # ====================================================
        # Vocabulary Size
        # ====================================================

        self.vocab_size = len(
            characters
        )


    def encode(
        self,
        text
    ):

        return [

            self.stoi[char]

            for char in text
        ]


    def decode(
        self,
        token_ids
    ):

        return "".join(

            self.itos[token_id]

            for token_id
            in token_ids
        )
```

---

## 二十四、测试 Tokenizer

```python
text = (
    "人工智能正在改变世界。"
    "人工智能也正在改变软件开发。"
)


tokenizer = CharacterTokenizer(
    text
)


print(
    "Vocabulary Size:",
    tokenizer.vocab_size
)


token_ids = tokenizer.encode(
    "人工智能"
)


print(
    "Token IDs:",
    token_ids
)


decoded = tokenizer.decode(
    token_ids
)


print(
    "Decoded:",
    decoded
)
```

应该：

```text
人工智能
↓
若干 Token IDs
↓
人工智能
```

也就是满足：

```python
tokenizer.decode(
    tokenizer.encode(text)
)
==
text
```

---

## 二十五、训练语料应该准备多少？

我们 Day18 是教学实验，不是训练真正的大模型。

所以不需要：

TB 级语料

但也不能只有：

一句话

否则模型只会背一句话。

建议第一次实验：

几千～几万中文字符

就足够观察：

- Loss 下降
- 模型开始生成类似训练语料的文本

你的 Mac 完全可以承担这种 MiniGPT 实验。

---

## 二十六、训练什么文本最合适？

我们这门课程最终偏量化，我建议 Day18 做两个实验层次。

### 第一版：普通中文小语料

目的是：

验证模型真的能学会文本模式

比如一小段公开 / 自写文本。

### 第二版：金融小语料

例如自己准备：

```text
公司发布年度业绩预告，预计归母净利润同比增长。
公司收到重大合同，预计将对未来营业收入产生积极影响。
公司发布风险提示公告，近期股价波动较大。
公司预计本年度净利润同比下降。
……
```

然后让 MiniGPT 学习：

金融文本的局部语言模式

这样和我们的 Quant AI 主线保持一致。

注意：

这个 MiniGPT 的目标不是用几千字符训练成真正的金融大模型。

它只是为了让你亲手完成：

```text
模型设计
↓
数据构建
↓
训练
↓
生成
```

整个闭环。

---

## 二十七、训练集和验证集怎么切？

Day14 已经学过不能只看 Training Loss。

所以 Token Stream：

全部 Token

可以按顺序：

```text
90%
↓
Training

10%
↓
Validation
```

例如：

```python
split_index = int(
    len(token_ids)
    *
    0.9
)


train_tokens = token_ids[
    :split_index
]


val_tokens = token_ids[
    split_index:
]
```

这里不要：

```python
random.shuffle(token_ids)
```

因为：

Token Stream 的顺序就是语言结构的一部分。

---

## 二十八、注意：Dataset 的 shuffle=True 和打乱 Token Stream 不一样

这个区别非常重要。

错误：

```text
原始：

人工智能正在改变世界

↓

随机打乱字符：

界人能改世智工变在正
```

这会直接破坏语言。

绝对不行。

但是已经切成：

```text
Sample1
X = 一段连续文本

Sample2
X = 另一段连续文本

Sample3
X = 另一段连续文本
```

以后：

```python
DataLoader(
    train_dataset,
    shuffle=True
)
```

只是改变：

```text
Sample1
Sample2
Sample3
```

的训练顺序。

每个 Sample 内部：

Token 顺序没有变化

这是可以的。

一定区分：

```text
打乱 Token 顺序 ❌

打乱训练 Window 顺序 ✓
```

---

## 二十九、创建 Train / Validation Dataset

```python
train_dataset = LanguageModelDataset(

    token_ids=train_tokens,

    context_length=64,

    stride=64
)


val_dataset = LanguageModelDataset(

    token_ids=val_tokens,

    context_length=64,

    stride=64
)
```

然后：

```python
train_loader = DataLoader(

    train_dataset,

    batch_size=16,

    shuffle=True
)


val_loader = DataLoader(

    val_dataset,

    batch_size=16,

    shuffle=False
)
```

为什么 Validation：

```python
shuffle=False
```

因为没有训练需求，保持确定性更方便调试和评估。

---

## 三十、今天最终的数据管线

现在终于完整了：

```text
                 corpus.txt
                     │
                     ↓
             CharacterTokenizer
                     │
                     ↓
                Token Stream
                     │
            ┌────────┴────────┐
            ↓                 ↓
        Train 90%          Val 10%
            │                 │
            ↓                 ↓
LanguageModelDataset   LanguageModelDataset
            │                 │
            ↓                 ↓
      Sliding Window     Sliding Window
            │                 │
            ↓                 ↓
     Train DataLoader    Val DataLoader
            │                 │
            ↓                 ↓
         X / Y              X / Y
        [B, T]              [B, T]
```

Day18：

```text
X
↓
MiniGPT
↓
Logits
↓
CrossEntropy(Y)
↓
Loss
↓
Backward
↓
AdamW
```

就可以真正训练。

## 三十一、今天完整的 lm_dataset.py

为了避免代码分散，最终保留这个版本：

```python
import torch

from torch.utils.data import Dataset


class LanguageModelDataset(Dataset):

    """
    把一条连续 Token Stream
    转换成 GPT 训练需要的：

    X:
    [token_0, token_1, ..., token_T-1]

    Y:
    [token_1, token_2, ..., token_T]
    """


    def __init__(
        self,
        token_ids,
        context_length,
        stride
    ):

        # ----------------------------------------------------
        # 保存 Token Stream
        # ----------------------------------------------------

        self.token_ids = torch.tensor(

            token_ids,

            dtype=torch.long
        )


        self.context_length = (
            context_length
        )


        self.stride = (
            stride
        )


        # ----------------------------------------------------
        # 参数检查
        # ----------------------------------------------------

        if context_length <= 0:

            raise ValueError(
                "context_length must be > 0"
            )


        if stride <= 0:

            raise ValueError(
                "stride must be > 0"
            )


        # ----------------------------------------------------
        # 至少需要：
        #
        # context_length + 1
        #
        # 个 Token 才能产生一个 Sample。
        # ----------------------------------------------------

        available = (

            len(self.token_ids)

            -
            self.context_length

            -
            1
        )


        if available < 0:

            self.num_samples = 0

        else:

            self.num_samples = (

                available

                //

                self.stride

                +

                1
            )


    def __len__(
        self
    ):

        return self.num_samples


    def __getitem__(
        self,
        index
    ):

        # ----------------------------------------------------
        # 当前 Window 起点
        # ----------------------------------------------------

        start = (

            index

            *

            self.stride
        )


        # ----------------------------------------------------
        # Input 结束位置
        # ----------------------------------------------------

        end = (

            start

            +

            self.context_length
        )


        # ----------------------------------------------------
        # X
        # ----------------------------------------------------

        x = self.token_ids[
            start:end
        ]


        # ----------------------------------------------------
        # Y
        #
        # 相对于 X 向后错一位
        # ----------------------------------------------------

        y = self.token_ids[
            start + 1:
            end + 1
        ]


        return (
            x,
            y
        )
```

这就是 Day18 可以直接使用的正式 Dataset。

---

## 三十二、今天完整的 tokenizer.py

也保留：

```python
class CharacterTokenizer:

    """
    教学版 Character-Level Tokenizer。

    一个 Unicode 字符就是一个 Token。
    """


    def __init__(
        self,
        text
    ):

        # ----------------------------------------------------
        # Vocabulary
        # ----------------------------------------------------

        characters = sorted(
            set(text)
        )


        # ----------------------------------------------------
        # Character -> Token ID
        # ----------------------------------------------------

        self.stoi = {

            char: index

            for index, char
            in enumerate(
                characters
            )
        }


        # ----------------------------------------------------
        # Token ID -> Character
        # ----------------------------------------------------

        self.itos = {

            index: char

            for char, index
            in self.stoi.items()
        }


        # ----------------------------------------------------
        # Vocabulary Size
        # ----------------------------------------------------

        self.vocab_size = len(
            characters
        )


    def encode(
        self,
        text
    ):

        return [

            self.stoi[char]

            for char in text
        ]


    def decode(
        self,
        token_ids
    ):

        return "".join(

            self.itos[int(token_id)]

            for token_id
            in token_ids
        )
```

---

## 三十三、Day17 工程目录

现在建议整理成：

```text
day17/
│
├── mini_gpt.py
│      ↑
│     Day16
│
├── tokenizer.py
│
├── lm_dataset.py
│
├── corpus.txt
│
└── test_pipeline.py
```

其中：

```text
mini_gpt.py
=
模型

tokenizer.py
=
文字 ↔ Token ID

lm_dataset.py
=
Token Stream → X / Y

corpus.txt
=
训练语料

test_pipeline.py
=
验证整个数据管线
```

这个工程拆分已经开始非常像一个真正的模型项目。

---

## 三十四、最终 test_pipeline.py

建议你今天真正运行：

```python
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader

from tokenizer import CharacterTokenizer

from lm_dataset import LanguageModelDataset

from mini_gpt import (
    GPTConfig,
    MiniGPT
)


# ============================================================
# 1. Read Corpus
# ============================================================

with open(
    "corpus.txt",
    "r",
    encoding="utf-8"
) as file:

    text = file.read()


print(
    "Character Count:",
    len(text)
)


# ============================================================
# 2. Tokenizer
# ============================================================

tokenizer = CharacterTokenizer(
    text
)


print(
    "Vocabulary Size:",
    tokenizer.vocab_size
)


# ============================================================
# 3. Encode
# ============================================================

token_ids = tokenizer.encode(
    text
)


print(
    "Token Count:",
    len(token_ids)
)


# ============================================================
# 4. Train / Validation Split
# ============================================================

split_index = int(

    len(token_ids)

    *
    0.9
)


train_tokens = token_ids[
    :split_index
]


val_tokens = token_ids[
    split_index:
]


# ============================================================
# 5. Config
# ============================================================

CONTEXT_LENGTH = 64


config = GPTConfig(

    vocab_size=tokenizer.vocab_size,

    max_seq_len=CONTEXT_LENGTH,

    embed_dim=64,

    num_heads=4,

    num_layers=2,

    ff_dim=256,

    dropout=0.1
)


# ============================================================
# 6. Dataset
# ============================================================

train_dataset = LanguageModelDataset(

    token_ids=train_tokens,

    context_length=CONTEXT_LENGTH,

    stride=CONTEXT_LENGTH
)


val_dataset = LanguageModelDataset(

    token_ids=val_tokens,

    context_length=CONTEXT_LENGTH,

    stride=CONTEXT_LENGTH
)


print(
    "Train Samples:",
    len(train_dataset)
)


print(
    "Validation Samples:",
    len(val_dataset)
)


# ============================================================
# 7. DataLoader
# ============================================================

train_loader = DataLoader(

    train_dataset,

    batch_size=8,

    shuffle=True
)


# ============================================================
# 8. Model
# ============================================================

model = MiniGPT(
    config
)


# ============================================================
# 9. One Batch
# ============================================================

x, y = next(
    iter(train_loader)
)


print(
    "X Shape:",
    x.shape
)


print(
    "Y Shape:",
    y.shape
)


# ============================================================
# 10. Forward
# ============================================================

model.eval()


with torch.no_grad():

    logits = model(
        x
    )


print(
    "Logits Shape:",
    logits.shape
)


# ============================================================
# 11. Loss
# ============================================================

loss = F.cross_entropy(

    logits.reshape(
        -1,
        config.vocab_size
    ),

    y.reshape(-1)
)


print(
    "Initial Loss:",
    loss.item()
)


# ============================================================
# 12. Random Model Expected Loss
# ============================================================
#
# 一个随机模型如果对所有 Token
# 给出近似均匀概率：
#
# expected_loss ≈ log(vocab_size)
# ============================================================

expected_loss = torch.log(

    torch.tensor(
        float(
            config.vocab_size
        )
    )
)


print(
    "Expected Random Loss:",
    expected_loss.item()
)


# ============================================================
# 13. Decode 第一个 Sample
# ============================================================

print(
    "\n============================"
)

print(
    "First Training Sample"
)

print(
    "============================"
)


first_x = x[0].tolist()

first_y = y[0].tolist()


print(
    "\nX:"
)

print(
    tokenizer.decode(
        first_x
    )
)


print(
    "\nY:"
)

print(
    tokenizer.decode(
        first_y
    )
)


# ============================================================
# 14. 验证 X / Y Shift
# ============================================================

print(
    "\n============================"
)

print(
    "X / Y Shift"
)

print(
    "============================"
)


for i in range(
    min(
        10,
        len(first_x)
    )
):

    input_char = tokenizer.decode(
        [first_x[i]]
    )

    target_char = tokenizer.decode(
        [first_y[i]]
    )

    print(
        repr(input_char),
        "->",
        repr(target_char)
    )
```

这样 `test_pipeline.py` 就完整了。

---

## 三十五、运行后你应该重点看什么？

运行：

```bash
python test_pipeline.py
```

你应该看到类似：

```text
Character Count:
10000

Vocabulary Size:
xxx

Token Count:
10000

Train Samples:
...

Validation Samples:
...

X Shape:
torch.Size([8, 64])

Y Shape:
torch.Size([8, 64])

Logits Shape:
torch.Size([8, 64, V])

Initial Loss:
...

Expected Random Loss:
...
```

具体数值取决于你的 `corpus.txt`。

---

## 三十六、最重要的是检查三个 Shape

如果：

```text
Batch = 8
Context = 64
Vocabulary = 500
```

那么必须：

```text
X

[8, 64]
```

Target：

```text
Y

[8, 64]
```

MiniGPT：

```text
Logits

[8, 64, 500]
```

这三个 Shape 对上以后：

```text
Dataset
+
MiniGPT
+
CrossEntropy
```

就已经接通了。

---

## 三十七、然后看 X / Y 文本

假设 X 打印：

```text
人工智能正在改变软件开发，越来越多的程序员开始使用AI辅助
```

Y 应该类似：

```text
工智能正在改变软件开发，越来越多的程序员开始使用AI辅助编
```

注意：

```text
X：

人 工 智 能 正 在 ...

Y：
工 智 能 正 在 改 ...
```

严格错一位。

如果你发现：

```text
X == Y
```

那 Dataset 就写错了。

因为模型会变成：

预测当前 Token

而不是：

预测下一个 Token。

---

## 三十八、Day17 最值得 Debug 的地方

在：

```python
x, y = next(
    iter(train_loader)
)
```

打断点。

观察：

```python
x.shape

y.shape
```

然后：

```python
x[0]
y[0]
```

再：

```python
tokenizer.decode(
    x[0]
)

tokenizer.decode(
    y[0]
)
```

你一定要亲眼确认：

Y 就是 X 向后移动一个 Token。

这是 Day17 最核心的实验。

---

## 三十九、一个容易犯的错误：Validation 太短

假设：

```text
corpus
=
1000 Token
```

90 / 10 切：

```text
Train = 900

Validation = 100
```

但是：

```python
context_length = 128
```

Validation 连一个 Sample 都造不出来。

于是：

```python
len(val_dataset)
```

可能：

```text
0
```

所以必须满足至少：

```text
Validation Token Count
>=
context_length + 1
```

如果语料太小：

增加语料

或者：

降低 Context Length

例如：

```text
64
32
```

---

## 四十、Context Length 越大越好吗？

不是。

假设：

```text
Context = 32
```

优点：

- 训练快
- 显存小
- Sample 更多

缺点：

只能学习较短上下文

如果：

```text
Context = 512
```

模型一次看到更多上下文。

但是：

```text
Attention Matrix
=
512 × 512
```

而 32：

```text
32 × 32
```

经典 Attention 计算 / 存储中，与序列长度相关的部分增长非常快。

所以我们的 MiniGPT 第一次训练建议：

```text
Context Length
=
64
```

足够教学，而且 Mac 上训练轻量。

---

## 四十一、Stride 怎么选择？

第一次训练建议：

```python
context_length = 64

stride = 64
```

也就是：

基本不重叠

这样：

- 训练快
- 逻辑简单

等模型跑通以后，可以尝试：

```python
stride = 32
```

产生 50% overlap。

比较：

- Sample 数量
- 训练时间
- Loss

这就是一个很好的实验。

---

## 四十二、为什么不建议第一次就 stride=1？

假设：

```text
100000 Token

Context = 64
```

`stride=64`：

约 1562 个 Sample

而：

`stride=1`

接近：

99936 个 Sample

大量 Window 高度重叠：

```text
ABCDE...
BCDEF...
CDEFG...
```

第一次教学训练没必要付出这么大的重复计算成本。

---

## 四十三、训练语料越多越好吗？

一般来说，更多高质量、多样的数据有利于学习，但不能简单说：

```text
数据越多
=
模型一定越好
```

还涉及：

- 数据质量
- 数据重复
- 噪声
- 领域分布
- 模型容量
- 训练预算
- Tokenizer

对于我们的 MiniGPT：

> 先用小而干净的语料跑通整个训练闭环，比一开始追求大数据更重要。

---

## 四十四、今天与量化的联系

以后我们训练量化模型，也会做类似的数据窗口。

例如：

```text
过去 20 日行情
↓
预测未来 5 日收益
```

数据可能：

```text
X：

Day1
Day2
...
Day20


Y：

未来 5 日收益
```

然后 Sliding Window：

```text
Window1:
Day1～20
→ Day21～25 收益

Window2:
Day2～21
→ Day22～26 收益

...
```

这和今天语言模型：

```text
Token Window
↓
Next Token
```

思维非常相似。

---

## 四十五、但是量化 Window 更容易产生 Leakage

例如：

```text
X:
Day1～Day20

Label:
Day21～Day40 收益
```

下一个 Sample：

```text
X:
Day2～Day21
```

这里已经包含：

Day21

如果 Train / Test 切分处理不慎，重叠窗口很容易跨越边界产生泄漏。

所以今天学：

Sliding Window

以后量化阶段会再次遇到，而且要求更严格。

---

## 四十六、Day17 今日作业

1. GPT 的 X 和 Y 是什么关系？
2. 为什么一个长度 T 的 Sample 可以产生 T 个训练目标？
3. Causal Mask 在语言模型训练中起什么作用？
4. 什么是 Context Length？
5. `context_length` 和模型 `max_seq_len` 有什么关系？
6. 什么是 Sliding Window？
7. Stride 越小会发生什么？
8. 为什么一个 Context=64 的 Sample 至少需要 65 个原始 Token？
9. 为什么不能随机打乱原始 Token Stream？
10. `DataLoader(shuffle=True)` 为什么又可以？
11. Vocabulary Size = 100 时，随机模型初始 Cross Entropy 为什么大约是 4.605？
12. LanguageModelDataset、Tokenizer、MiniGPT 分别负责什么？

---

## 四十七、作业参考答案

### 1. X / Y

Y 是 X：

向后错一个 Token。

例如：

```text
Tokens:

10 20 30 40 50
```

则：

```text
X:

10 20 30 40

Y:

20 30 40 50
```

### 2. 为什么有 T 个目标？

因为模型在每一个位置都预测：

下一个 Token

例如：

```text
位置0
10 → 20

位置1
10 20 → 30

位置2
10 20 30 → 40
```

所以长度 T 的输入可以同时计算 T 个 Next-Token Loss。

### 3. Causal Mask

保证每个位置：

只能看自己和过去

不能：

偷看未来 Target

否则模型训练会发生信息泄漏。

### 4. Context Length

模型一个训练 Sample 中能够看到的 Token 数量。

例如：

```text
Context = 64
```

意味着：

```text
X.shape = [64]
```

Batch 后：

```text
[B, 64]
```

### 5. 与 max_seq_len

必须通常满足：

```text
context_length
<=
max_seq_len
```

因为模型的位置表示和 Attention Mask 等结构只支持配置的最大长度。

### 6. Sliding Window

在长 Token Stream 上不断移动一个固定长度的窗口，构造多个训练 Sample。

例如：

```text
0 1 2 3

↓

1 2 3 4

↓

2 3 4 5
```

### 7. Stride 越小

意味着：

- 窗口重叠更多
- Sample 数量更多
- 数据利用更充分
- 训练成本更高
- Sample 相关性更强

### 8. 为什么至少 65 个？

因为：

X

需要：

64 Token

而最后一个位置还需要：

第 65 个 Token

作为 Target。

所以：

```text
64 + 1 = 65
```

### 9. 为什么不能打乱 Token Stream？

因为语言依赖：

顺序

例如：

```text
人工智能正在发展
```

随机打乱成：

```text
能发人在智展工
```

语言结构被破坏。

模型就无法学习正确的 Next Token 关系。

### 10. 为什么 DataLoader 可以 Shuffle？

DataLoader Shuffle 打乱的是：

完整 Window 的训练顺序

而不是：

Window 内部 Token 顺序

例如：

```text
Sample3
Sample1
Sample2
```

没有破坏任何 Sample 内部的语言。

### 11. 为什么约 4.605？

随机模型：

100 Token

每个大约：

1/100

正确 Token 概率：

```text
p = 0.01
```

Cross Entropy：

```text
-log(0.01) = log(100) ≈ 4.605
```

所以：

```text
Random Loss
≈
log(V)
```

### 12. 三个模块职责

**Tokenizer**

```text
Text
↔
Token IDs
```

**LanguageModelDataset**

```text
Long Token Stream
↓
Sliding Window
↓
X / Y
```

**MiniGPT**

```text
X [B, T]
↓
Model
↓
Logits [B, T, V]
```

三个模块组合：

```text
Text
↓
Tokenizer
↓
Token Stream
↓
Dataset
↓
X / Y
↓
MiniGPT
↓
Logits
```

---

## 四十八、今天你真正应该保留的工程

现在项目已经发展成：

```text
mini_gpt_project/
│
├── mini_gpt.py
│      └── MiniGPT
│
├── tokenizer.py
│      └── CharacterTokenizer
│
├── lm_dataset.py
│      └── LanguageModelDataset
│
├── corpus.txt
│
└── test_pipeline.py
```

现在状态：

```text
Tokenizer       ✅

Dataset         ✅

DataLoader      ✅

MiniGPT         ✅

Forward         ✅

Loss            ✅

Backward        ❌

Optimizer       ❌

Training        ❌

Checkpoint      ❌

Generation      ❌
```

而明天 Day18：

- Backward
- AdamW
- Warmup
- Gradient Clipping
- Validation
- Checkpoint

会全部进来。

---

## Day 17 最重要的一句话

> 语言模型训练数据的核心，就是把连续 Token Stream 切成 Context Window，并让 Target 相对于 Input 向后移动一个 Token，从而把语言学习变成大量 Next-Token Prediction。

如果只记代码，就是：

```python
x = tokens[
    start:start + context_length
]

y = tokens[
    start + 1:
    start + context_length + 1
]
```

这两行就是今天最核心的内容。

Day17 到这里完整结束。

---

## 预告：Day 18

下一课：

**Day18：真正训练我们自己的 MiniGPT**

我们会第一次把现在的四个文件真正组合起来：

```text
corpus.txt
↓
Tokenizer
↓
Dataset / DataLoader
↓
MiniGPT
↓
CrossEntropy
↓
AdamW
↓
Warmup + Cosine
↓
Gradient Clipping
↓
Validation
↓
Checkpoint
```

并实际观察：

```text
Random Loss
≈ log(V)

↓

训练

↓

Loss 不断下降
```

也就是说，Day18 开始，我们自己写的 GPT 将第一次真正从随机参数开始学习文本。

