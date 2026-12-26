# Day 18：真正训练自己的 MiniGPT——让随机参数第一次学会语言

终于到了第一阶段最关键的一天之一。

Day16，我们造出了模型：

```text
Token IDs
   ↓
MiniGPT
   ↓
Logits
```

Day17，我们造出了数据：

```text
corpus.txt
   ↓
Tokenizer
   ↓
Token Stream
   ↓
LanguageModelDataset
   ↓
X / Y
```

今天终于把两条线接起来：

```text
                    corpus.txt
                        ↓
                    Tokenizer
                        ↓
                 Train / Validation
                        ↓
                Dataset / DataLoader
                        ↓
                       X
                        ↓
                    MiniGPT
                        ↓
                     Logits
                        ↓
                Cross Entropy
                  ↑          ↑
               Logits        Y
                        ↓
                      Loss
                        ↓
                    Backward
                        ↓
               Gradient Clipping
                        ↓
                     AdamW
                        ↓
               Parameter Update
                        ↓
               Warmup + Cosine
                        ↓
                   Next Batch
```

今天结束以后，你第一次可以真正说：

> “这个 Transformer / GPT 模型是我自己写的，而且我自己把它训练起来了。”

---

## 一、先明确今天不做什么

今天主要解决：

**Training**

Day19 再解决：

**Generation**

所以今天暂时不深入：

- Temperature
- Top-K
- Top-P
- Sampling

今天我们只关心：

```text
随机模型
↓
训练
↓
Loss 下降
↓
保存最佳模型
```

---

## 二、现在项目应该是什么样子？

把 Day16、17 的文件放在同一个项目：

```text
mini_gpt_project/
│
├── mini_gpt.py
│
├── tokenizer.py
│
├── lm_dataset.py
│
├── corpus.txt
│
├── train.py
│
└── checkpoints/
```

其中：

```text
mini_gpt.py
→ Day16 的模型

tokenizer.py
→ Day17 的字符级 Tokenizer

lm_dataset.py
→ Day17 的 LanguageModelDataset

corpus.txt
→ 训练文本

train.py
→ 今天正式写
```

今天的主角就是：

`train.py`

---

## 三、训练前先准备 corpus.txt

这是一个容易被忽视、但非常重要的部分。

如果语料只有：

```text
人工智能很好。
```

然后重复 1000 次：

```text
人工智能很好。
人工智能很好。
人工智能很好。
……
```

模型确实可以把 Loss 训练得非常低。

但它主要学会的是：

背诵这一句话。

所以第一次建议准备：

```text
5000～30000+
```

个中文字符左右。

不用追求很大。

---

## 四、我们偏量化，可以准备一个金融小语料

例如 `corpus.txt`：

```text
公司发布年度业绩预告，预计归属于上市公司股东的净利润同比增长。

公司收到重大项目合同，预计该项目将对未来营业收入产生积极影响。

公司发布风险提示公告，近期股票价格波动幅度较大，投资者应注意交易风险。

公司预计年度营业收入保持增长，主营业务经营情况总体稳定。

受原材料价格上涨影响，公司生产成本有所增加，利润水平受到一定影响。

公司发布回购股份公告，计划使用自有资金进行股份回购。

公司披露季度报告，营业收入同比增长，归母净利润保持稳定。

受市场需求变化影响，公司部分产品销量下降，经营业绩存在一定压力。

公司正在持续推进研发投入，新产品已经进入市场推广阶段。

公司发布重大资产重组进展公告，相关事项仍在推进过程中。
```

但这显然还是太少。

你可以继续自己扩展几十、几百段类似文本。

我们的目标不是训练一个能选股的金融 GPT。

今天只是让模型学习：

```text
公司
业绩
增长
公告
利润
营业收入
风险
...
```

这些文本中的局部语言模式。

---

## 五、一个重要问题：Tokenizer 怎么保存？

Day17 的：

```python
tokenizer = CharacterTokenizer(
    text
)
```

词表是根据 `corpus.txt` 建立的。

训练完成以后，如果 Day19 重新：

```python
CharacterTokenizer(
    另一份文本
)
```

Token ID 映射可能改变。

那模型就废了。

例如训练时：

```text
公 → 10
司 → 20
```

生成时变成：

```text
公 → 57
司 → 8
```

模型当然无法使用。

所以：

> Tokenizer Vocabulary 也是模型的一部分。

今天我们需要把 Tokenizer 一起保存。

---

## 六、升级 tokenizer.py：增加保存和加载

在 Day17 版本基础上升级：

```python
import json


class CharacterTokenizer:

    def __init__(
        self,
        text=None,
        stoi=None
    ):

        # ====================================================
        # 从已有 Vocabulary 创建
        # ====================================================

        if stoi is not None:

            self.stoi = stoi

        # ====================================================
        # 从训练文本建立 Vocabulary
        # ====================================================

        elif text is not None:

            characters = sorted(
                set(text)
            )

            self.stoi = {

                char: index

                for index, char
                in enumerate(
                    characters
                )
            }

        else:

            raise ValueError(
                "text or stoi must be provided"
            )


        # ====================================================
        # ID -> Character
        # ====================================================

        self.itos = {

            index: char

            for char, index
            in self.stoi.items()
        }


        self.vocab_size = len(
            self.stoi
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


    # ========================================================
    # Save Vocabulary
    # ========================================================

    def save(
        self,
        path
    ):

        with open(
            path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(

                self.stoi,

                file,

                ensure_ascii=False,

                indent=2
            )


    # ========================================================
    # Load Vocabulary
    # ========================================================

    @classmethod
    def load(
        cls,
        path
    ):

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            stoi = json.load(
                file
            )


        return cls(
            stoi=stoi
        )
```

于是训练时：

```python
tokenizer.save(
    "checkpoints/tokenizer.json"
)
```

Day19：

```python
tokenizer = CharacterTokenizer.load(
    "checkpoints/tokenizer.json"
)
```

确保完全相同。

---

## 七、开始写 train.py

今天我们分块写，最后会给出完整版本。

首先导入：

```python
import math
import os
import copy

import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader

from mini_gpt import (
    GPTConfig,
    MiniGPT,
    count_parameters
)

from tokenizer import (
    CharacterTokenizer
)

from lm_dataset import (
    LanguageModelDataset
)
```

---

## 八、选择 Mac 设备

你是在 Apple Silicon Mac 上学习，所以：

```python
def get_device():

    if torch.backends.mps.is_available():

        return torch.device(
            "mps"
        )

    return torch.device(
        "cpu"
    )


device = get_device()


print(
    "Device:",
    device
)
```

如果环境正常：

```text
Device: mps
```

表示使用：

Apple Metal Performance Shaders

进行训练。

如果没有：

```text
cpu
```

也能训练，只是慢一些。

---

## 九、读取 Corpus

```python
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
```

建议检查：

```python
if len(text) < 1000:

    print(
        "Warning: corpus is very small."
    )
```

因为文本太少很容易：

迅速 Overfit

---

## 十、建立 Tokenizer

```python
tokenizer = CharacterTokenizer(
    text=text
)
```

查看：

```python
print(
    "Vocabulary Size:",
    tokenizer.vocab_size
)
```

例如：

```text
Vocabulary Size:
800
```

意味着我们的语言模型实际上是在做：

800 分类

而不是现代 LLM 的几万词表。

---

## 十一、保存 Tokenizer

先：

```python
os.makedirs(
    "checkpoints",
    exist_ok=True
)
```

然后：

```python
tokenizer.save(
    "checkpoints/tokenizer.json"
)
```

这样 Day19 可以直接加载。

---

## 十二、Text → Token IDs

```python
token_ids = tokenizer.encode(
    text
)
```

Character-Level Tokenizer：

```text
Character Count
≈
Token Count
```

打印：

```python
print(
    "Token Count:",
    len(token_ids)
)
```

---

## 十三、Train / Validation Split

按照 Day17：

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

注意：

这里不能先随机打乱 Token Stream。

否则语言顺序被破坏。

---

## 十四、MiniGPT 配置

第一次训练不要太大。

我建议：

```python
CONTEXT_LENGTH = 64


config = GPTConfig(

    vocab_size=tokenizer.vocab_size,

    max_seq_len=CONTEXT_LENGTH,

    embed_dim=128,

    num_heads=4,

    num_layers=4,

    ff_dim=512,

    dropout=0.1
)
```

这是一个非常小的 GPT。

但是已经完整拥有：

- 4 层 Transformer
- 4 Head Attention
- 128 维 Hidden State
- FFN 512
- Causal Mask
- Dropout

对于学习足够了。

---

## 十五、Dataset

```python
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
```

检查：

```python
print(
    "Train Samples:",
    len(train_dataset)
)

print(
    "Validation Samples:",
    len(val_dataset)
)
```

如果：

```text
Validation Samples = 0
```

不要继续训练。

应该：

增加 corpus

或者：

降低 `CONTEXT_LENGTH`

---

## 十六、DataLoader

```python
BATCH_SIZE = 16


train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True
)


val_loader = DataLoader(

    val_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False
)
```

现在：

```text
Train Dataset
↓
Shuffle Window
↓
Batch
↓
[B, 64]
```

---

## 十七、创建 MiniGPT

```python
model = MiniGPT(
    config
)
```

移动设备：

```python
model = model.to(
    device
)
```

打印参数量：

```python
parameter_count = count_parameters(
    model
)


print(
    "Parameter Count:",
    f"{parameter_count:,}"
)


print(
    "Million Parameters:",
    f"{parameter_count / 1_000_000:.2f}M"
)
```

你现在训练的是一个：

真正拥有百万级参数的、自己实现的 Transformer Language Model。

---

## 十八、随机模型初始 Loss

Day17 已经知道：

```text
Loss_random ≈ log(V)
```

所以：

```python
expected_random_loss = math.log(
    tokenizer.vocab_size
)


print(
    "Expected Random Loss:",
    expected_random_loss
)
```

假设：

```text
V = 800
```

那么：

```text
log(800)
≈
6.68
```

如果初始 Validation Loss：

```text
6～7
```

很正常。

---

## 十九、Optimizer：AdamW

Day13 已经学过：

```python
optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=3e-4,

    weight_decay=0.01
)
```

这里：

```text
3e-4
=
0.0003
```

是 Transformer 小模型常见的一个合理起始实验值，但不是万能最优参数。

---

## 二十、训练多少 Epoch？

第一次：

```python
EPOCHS = 30
```

即可。

如果语料很小：

30 Epoch

可能已经严重过拟合。

所以真正决定是否继续的不是 Epoch 本身，而是：

**Validation Loss**

---

## 二十一、计算 Total Steps

```python
steps_per_epoch = len(
    train_loader
)


total_steps = (
    EPOCHS
    *
    steps_per_epoch
)
```

Warmup：

```python
warmup_steps = max(

    1,

    int(
        total_steps
        *
        0.1
    )
)
```

也就是：

前 10%

训练 Steps 做 Warmup。

---

## 二十二、Warmup + Cosine

Day15 的函数直接拿回来：

```python
MAX_LR = 3e-4

MIN_LR = 3e-5


def get_lr(
    step
):

    # ========================================================
    # Warmup
    # ========================================================

    if step < warmup_steps:

        return (

            MAX_LR

            *
            (step + 1)

            /
            warmup_steps
        )


    # ========================================================
    # Cosine Decay
    # ========================================================

    progress = (

        step
        -
        warmup_steps

    ) / (

        total_steps
        -
        warmup_steps
    )


    progress = min(
        max(progress, 0.0),
        1.0
    )


    cosine = (

        0.5

        *

        (
            1.0
            +
            math.cos(
                math.pi
                *
                progress
            )
        )
    )


    return (

        MIN_LR

        +

        (
            MAX_LR
            -
            MIN_LR
        )

        *
        cosine
    )
```

---

## 二十三、写一个通用 Loss 函数

训练和 Validation 都需要：

```text
X
↓
Model
↓
Logits
↓
CrossEntropy
```

所以：

```python
def compute_loss(
    model,
    x,
    y,
    vocab_size
):

    logits = model(
        x
    )


    loss = F.cross_entropy(

        logits.reshape(
            -1,
            vocab_size
        ),

        y.reshape(-1)
    )


    return loss
```

---

## 二十四、为什么要 Flatten？

再复习一次：

```text
Logits:

[B, T, V]
```

Target：

```text
[B, T]
```

例如：

```text
[16, 64, 800]
```

reshape：

```text
[1024, 800]
```

Target：

```text
[16, 64]
```

reshape：

```text
[1024]
```

所以本质：

1024 次 800 分类。

---

## 二十五、Validation 函数

```python
def evaluate(
    model,
    data_loader,
    device,
    vocab_size
):


    # ========================================================
    # Evaluation Mode
    # ========================================================

    model.eval()


    total_loss = 0.0

    total_tokens = 0


    # ========================================================
    # No Gradient
    # ========================================================

    with torch.no_grad():


        for x, y in data_loader:


            x = x.to(
                device
            )


            y = y.to(
                device
            )


            logits = model(
                x
            )


            loss = F.cross_entropy(

                logits.reshape(
                    -1,
                    vocab_size
                ),

                y.reshape(-1),

                reduction="sum"
            )


            total_loss += (
                loss.item()
            )


            total_tokens += (
                y.numel()
            )


    # ========================================================
    # 恢复 Train Mode
    # ========================================================

    model.train()


    return (

        total_loss

        /

        total_tokens
    )
```

这里我们使用：

```python
reduction="sum"
```

最后：

所有 Token Loss 总和

/

Token 总数

得到真正的：

平均 Token Loss

---

## 二十六、为什么 Validation 按 Token 平均？

因为最后一个 Batch 可能：

```text
Batch Size = 5
```

而前面的：

```text
Batch Size = 16
```

如果直接：

Batch Loss 求平均

每个 Batch 权重一样，不够严谨。

按：

Token Count

加权更准确。

这和 Day12 的 Sample Weighted Loss 是同一个思想。

---

## 二十七、Checkpoint 保存什么？

很多初学者只保存：

```python
model.state_dict()
```

今天我们做得更完整。

保存：

- Model State
- Optimizer State
- Config
- Epoch
- Global Step
- Validation Loss

例如：

```python
checkpoint = {

    "model_state_dict":
        model.state_dict(),

    "optimizer_state_dict":
        optimizer.state_dict(),

    "config":
        config.__dict__,

    "epoch":
        epoch,

    "global_step":
        global_step,

    "val_loss":
        val_loss
}
```

然后：

```python
torch.save(
    checkpoint,
    "checkpoints/best_model.pt"
)
```

---

## 二十八、为什么 Optimizer State 也要保存？

Day13 学过，AdamW 不只是：

Learning Rate

它还为每个参数保存：

```text
First Moment   m
Second Moment  v
Step Count
```

也就是说：

AdamW

是有记忆的。

如果训练到：

Epoch 20

只保存：

```python
model.state_dict()
```

然后重新创建 AdamW：

```python
optimizer = AdamW(...)
```

模型参数虽然恢复了，但：

Optimizer 的历史状态

丢失。

所以如果目的是：

断点续训 Resume Training

最好同时保存：

```python
optimizer.state_dict()
```

如果只是：

加载模型做推理

通常只需要模型参数和必要的配置 / Tokenizer。

---

## 二十九、终于进入真正的 Training Loop

现在所有东西齐了：

- `train_loader`
- `model`
- `optimizer`
- `get_lr()`
- `compute_loss()`
- `evaluate()`
- checkpoint

Training Loop：

```python
global_step = 0

best_val_loss = float(
    "inf"
)


for epoch in range(
    EPOCHS
):

    model.train()


    for x, y in train_loader:

        ...
```

这就是我们自己 MiniGPT 的真正训练入口。

---

## 三十、第一步：把 Batch 移到设备

DataLoader 默认：

CPU Tensor

模型如果：

MPS

那么必须：

```python
x = x.to(
    device
)

y = y.to(
    device
)
```

否则会报：

Tensor 和 Model 不在同一设备

---

## 三十一、第二步：设置当前 Learning Rate

```python
current_lr = get_lr(
    global_step
)


for param_group in (
    optimizer.param_groups
):

    param_group["lr"] = (
        current_lr
    )
```

所以 LR：

```text
Step 0
很小

↓

Warmup

↓

3e-4

↓

Cosine Decay

↓

3e-5
```

---

## 三十二、第三步：清空 Gradient

```python
optimizer.zero_grad()
```

Day11 已经非常熟悉：

PyTorch 默认累加 Gradient，所以每个普通 Training Step 前清空。

---

## 三十三、第四步：Forward + Loss

```python
loss = compute_loss(

    model,

    x,

    y,

    config.vocab_size
)
```

内部：

```text
X [B, T]
↓
MiniGPT
↓
Logits [B, T, V]
↓
CrossEntropy
↑
Y [B, T]
↓
Loss
```

---

## 三十四、第五步：检查 NaN / Inf

Day15 学过：

```python
if not torch.isfinite(
    loss
):

    raise RuntimeError(
        f"Non-finite loss "
        f"at step {global_step}: "
        f"{loss.item()}"
    )
```

如果训练突然：

```text
Loss = NaN
```

直接停止。

不要：

```text
NaN
↓
继续训练 5000 步
```

---

## 三十五、第六步：Backward

```python
loss.backward()
```

现在：

- Embedding
- Attention
- FFN
- LayerNorm
- LM Head

所有可训练参数都会获得：

`.grad`

这是我们第一次真正对自己写的 Transformer 反向传播。

---

## 三十六、第七步：Gradient Clipping

```python
grad_norm = (
    torch.nn.utils
    .clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )
)
```

顺序：

```text
Backward
↓
Gradient 产生
↓
Clip
↓
Optimizer Step
```

一定不能反。

---

## 三十七、第八步：更新 MiniGPT 参数

```python
optimizer.step()
```

这一刻非常重要。

因为 Day16：

随机初始化的 MiniGPT

从这一行开始第一次真正：

学习。

也就是：

```text
Token Embedding 改变

Position Embedding 改变

Q / K / V 改变

FFN 改变

LayerNorm 参数改变

LM Head 改变
```

下一次 Forward 已经不是同一个模型了。

---

## 三十八、第九步：Global Step

```python
global_step += 1
```

现在：

`global_step`

代表：

已经执行过多少次参数更新。

它贯穿：

- Warmup
- Scheduler
- Logging
- Checkpoint

---

## 三十九、完整 Batch Training Step

最终就是：

```python
for x, y in train_loader:


    # Device

    x = x.to(
        device
    )

    y = y.to(
        device
    )


    # Learning Rate

    current_lr = get_lr(
        global_step
    )

    for param_group in (
        optimizer.param_groups
    ):

        param_group["lr"] = (
            current_lr
        )


    # Clear Gradient

    optimizer.zero_grad()


    # Forward + Loss

    loss = compute_loss(
        model,
        x,
        y,
        config.vocab_size
    )


    # Check

    if not torch.isfinite(
        loss
    ):

        raise RuntimeError(
            "Loss is NaN or Inf"
        )


    # Backward

    loss.backward()


    # Gradient Clipping

    grad_norm = (
        torch.nn.utils
        .clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )
    )


    # Update

    optimizer.step()


    # Step

    global_step += 1
```

如果你能完全看懂这段代码：

Day10～Day18 的训练主线已经真正连起来了。

---

## 四十、一个 Epoch 结束后做 Validation

每个 Epoch 结束：

```python
val_loss = evaluate(

    model,

    val_loader,

    device,

    config.vocab_size
)
```

然后：

```python
print(
    f"Epoch={epoch:3d} "
    f"Val Loss={val_loss:.4f}"
)
```

我们真正关心：

Train Loss

和

Validation Loss

一起怎么变化。

---

## 四十一、保存最佳模型

```python
if val_loss < best_val_loss:

    best_val_loss = (
        val_loss
    )


    checkpoint = {

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "config":
            config.__dict__,

        "epoch":
            epoch,

        "global_step":
            global_step,

        "val_loss":
            val_loss
    }


    torch.save(

        checkpoint,

        "checkpoints/best_model.pt"
    )


    print(
        "Best model saved."
    )
```

注意我们不是：

每次都覆盖，因为到了最后一个 Epoch

而是：

只有 Validation Loss 创新低时才保存。

这就是 Day14 的：

**Model Selection**

真正进入项目。

---

## 四十二、增加 Early Stopping

我们再加入：

```python
PATIENCE = 5

bad_epochs = 0
```

Validation 变好：

```python
if val_loss < best_val_loss:

    bad_epochs = 0
```

否则：

```python
else:

    bad_epochs += 1
```

如果：

```python
if bad_epochs >= PATIENCE:

    print(
        "Early stopping."
    )

    break
```

于是：

```text
Train Loss 继续下降
但是
Validation 连续 5 个 Epoch 没改善
↓
停止
```

Day14 的知识也真正进来了。

---

## 四十三、记录训练曲线

训练前：

```python
train_loss_history = []

val_loss_history = []

lr_history = []

grad_norm_history = []
```

每个 Step：

```python
train_loss_history.append(
    loss.item()
)

lr_history.append(
    current_lr
)

grad_norm_history.append(
    float(
        grad_norm
    )
)
```

每个 Epoch：

```python
val_loss_history.append(
    val_loss
)
```

Day19 我们会正式把这些曲线画出来分析。

## 四十四、现在给你完整 train.py

下面这份就是 Day18 最重要的代码，可以直接和 Day16 / 17 的三个模块组合运行。

```python
import math
import os

import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader

from mini_gpt import (
    GPTConfig,
    MiniGPT,
    count_parameters
)

from tokenizer import (
    CharacterTokenizer
)

from lm_dataset import (
    LanguageModelDataset
)


# ============================================================
# 1. Random Seed
# ============================================================

torch.manual_seed(42)


# ============================================================
# 2. Device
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
# 3. Checkpoint Directory
# ============================================================

os.makedirs(
    "checkpoints",
    exist_ok=True
)


# ============================================================
# 4. Read Corpus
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


if len(text) < 1000:

    print(
        "Warning: corpus is very small."
    )


# ============================================================
# 5. Tokenizer
# ============================================================

tokenizer = CharacterTokenizer(
    text=text
)


print(
    "Vocabulary Size:",
    tokenizer.vocab_size
)


# 保存训练时的 Vocabulary

tokenizer.save(
    "checkpoints/tokenizer.json"
)


# ============================================================
# 6. Encode
# ============================================================

token_ids = tokenizer.encode(
    text
)


print(
    "Token Count:",
    len(token_ids)
)


# ============================================================
# 7. Train / Validation Split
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
# 8. Hyperparameters
# ============================================================

CONTEXT_LENGTH = 64

BATCH_SIZE = 16

EPOCHS = 30

PATIENCE = 5


MAX_LR = 3e-4

MIN_LR = 3e-5


# ============================================================
# 9. Model Config
# ============================================================

config = GPTConfig(

    vocab_size=tokenizer.vocab_size,

    max_seq_len=CONTEXT_LENGTH,

    embed_dim=128,

    num_heads=4,

    num_layers=4,

    ff_dim=512,

    dropout=0.1
)


# ============================================================
# 10. Dataset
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


if len(train_dataset) == 0:

    raise RuntimeError(
        "Training dataset is empty."
    )


if len(val_dataset) == 0:

    raise RuntimeError(
        "Validation dataset is empty. "
        "Increase corpus size or reduce context length."
    )


# ============================================================
# 11. DataLoader
# ============================================================

train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True
)


val_loader = DataLoader(

    val_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False
)


# ============================================================
# 12. Model
# ============================================================

model = MiniGPT(
    config
)


model = model.to(
    device
)


parameter_count = count_parameters(
    model
)


print(
    "Parameter Count:",
    f"{parameter_count:,}"
)


print(
    "Parameters:",
    f"{parameter_count / 1_000_000:.2f}M"
)


# ============================================================
# 13. Random Baseline
# ============================================================

expected_random_loss = math.log(
    config.vocab_size
)


print(
    "Expected Random Loss:",
    f"{expected_random_loss:.4f}"
)


# ============================================================
# 14. Optimizer
# ============================================================

optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=MAX_LR,

    weight_decay=0.01
)


# ============================================================
# 15. Training Steps
# ============================================================

steps_per_epoch = len(
    train_loader
)


total_steps = (

    EPOCHS

    *

    steps_per_epoch
)


warmup_steps = max(

    1,

    int(
        total_steps
        *
        0.1
    )
)


print(
    "Steps per Epoch:",
    steps_per_epoch
)


print(
    "Total Steps:",
    total_steps
)


print(
    "Warmup Steps:",
    warmup_steps
)


# ============================================================
# 16. Learning Rate
# ============================================================

def get_lr(
    step
):


    # --------------------------------------------------------
    # Warmup
    # --------------------------------------------------------

    if step < warmup_steps:

        return (

            MAX_LR

            *
            (step + 1)

            /
            warmup_steps
        )


    # --------------------------------------------------------
    # Cosine Decay
    # --------------------------------------------------------

    progress = (

        step
        -
        warmup_steps

    ) / max(

        1,

        total_steps
        -
        warmup_steps
    )


    progress = min(
        max(progress, 0.0),
        1.0
    )


    cosine = (

        0.5

        *

        (
            1.0

            +

            math.cos(
                math.pi
                *
                progress
            )
        )
    )


    return (

        MIN_LR

        +

        (
            MAX_LR
            -
            MIN_LR
        )

        *
        cosine
    )


# ============================================================
# 17. Loss Function
# ============================================================

def compute_loss(
    model,
    x,
    y,
    vocab_size
):


    logits = model(
        x
    )


    loss = F.cross_entropy(

        logits.reshape(
            -1,
            vocab_size
        ),

        y.reshape(-1)
    )


    return loss


# ============================================================
# 18. Evaluation
# ============================================================

def evaluate(
    model,
    data_loader
):


    model.eval()


    total_loss = 0.0

    total_tokens = 0


    with torch.no_grad():


        for x, y in data_loader:


            x = x.to(
                device
            )


            y = y.to(
                device
            )


            logits = model(
                x
            )


            loss = F.cross_entropy(

                logits.reshape(
                    -1,
                    config.vocab_size
                ),

                y.reshape(-1),

                reduction="sum"
            )


            total_loss += (
                loss.item()
            )


            total_tokens += (
                y.numel()
            )


    model.train()


    return (

        total_loss

        /

        total_tokens
    )


# ============================================================
# 19. Initial Validation
# ============================================================

initial_val_loss = evaluate(

    model,

    val_loader
)


print(
    "Initial Validation Loss:",
    f"{initial_val_loss:.4f}"
)


# ============================================================
# 20. Training State
# ============================================================

global_step = 0


best_val_loss = float(
    "inf"
)


bad_epochs = 0


train_loss_history = []

val_loss_history = []

lr_history = []

grad_norm_history = []


# ============================================================
# 21. Training Loop
# ============================================================

print(
    "\nTraining Started...\n"
)


for epoch in range(
    EPOCHS
):


    model.train()


    epoch_loss_sum = 0.0

    epoch_token_count = 0


    # ========================================================
    # Batch Loop
    # ========================================================

    for x, y in train_loader:


        # ----------------------------------------------------
        # Device
        # ----------------------------------------------------

        x = x.to(
            device
        )


        y = y.to(
            device
        )


        # ----------------------------------------------------
        # Current LR
        # ----------------------------------------------------

        current_lr = get_lr(
            global_step
        )


        for param_group in (
            optimizer.param_groups
        ):

            param_group["lr"] = (
                current_lr
            )


        # ----------------------------------------------------
        # Clear Gradient
        # ----------------------------------------------------

        optimizer.zero_grad()


        # ----------------------------------------------------
        # Forward + Loss
        # ----------------------------------------------------

        loss = compute_loss(

            model,

            x,

            y,

            config.vocab_size
        )


        # ----------------------------------------------------
        # NaN / Inf Check
        # ----------------------------------------------------

        if not torch.isfinite(
            loss
        ):

            raise RuntimeError(

                f"Non-finite loss "
                f"at step {global_step}: "
                f"{loss.item()}"
            )


        # ----------------------------------------------------
        # Backward
        # ----------------------------------------------------

        loss.backward()


        # ----------------------------------------------------
        # Gradient Clipping
        #
        # 返回的是裁剪前的 Gradient Norm。
        # ----------------------------------------------------

        grad_norm = (
            torch.nn.utils
            .clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )
        )


        # ----------------------------------------------------
        # Update Parameters
        # ----------------------------------------------------

        optimizer.step()


        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

        token_count = (
            y.numel()
        )


        epoch_loss_sum += (

            loss.item()

            *

            token_count
        )


        epoch_token_count += (
            token_count
        )


        # ----------------------------------------------------
        # History
        # ----------------------------------------------------

        train_loss_history.append(
            loss.item()
        )


        lr_history.append(
            current_lr
        )


        grad_norm_history.append(
            float(
                grad_norm
            )
        )


        # ----------------------------------------------------
        # Logging
        # ----------------------------------------------------

        if global_step % 20 == 0:

            print(

                f"Epoch={epoch:2d} "

                f"Step={global_step:5d} "

                f"Loss={loss.item():.4f} "

                f"LR={current_lr:.8f} "

                f"GradNorm="
                f"{float(grad_norm):.4f}"
            )


        # ----------------------------------------------------
        # Global Step
        # ----------------------------------------------------

        global_step += 1


    # ========================================================
    # Epoch Training Loss
    # ========================================================

    train_loss = (

        epoch_loss_sum

        /

        epoch_token_count
    )


    # ========================================================
    # Validation
    # ========================================================

    val_loss = evaluate(

        model,

        val_loader
    )


    val_loss_history.append(
        val_loss
    )


    # ========================================================
    # Epoch Summary
    # ========================================================

    print(
        "\n"
        f"Epoch {epoch:2d} Finished | "
        f"Train Loss={train_loss:.4f} | "
        f"Val Loss={val_loss:.4f}"
    )


    # ========================================================
    # Best Model Checkpoint
    # ========================================================

    if val_loss < best_val_loss:


        best_val_loss = (
            val_loss
        )


        bad_epochs = 0


        checkpoint = {

            # ------------------------------------------------
            # Model
            # ------------------------------------------------

            "model_state_dict":
                model.state_dict(),


            # ------------------------------------------------
            # Optimizer
            # ------------------------------------------------

            "optimizer_state_dict":
                optimizer.state_dict(),


            # ------------------------------------------------
            # Model Config
            # ------------------------------------------------

            "config":
                config.__dict__,


            # ------------------------------------------------
            # Training State
            # ------------------------------------------------

            "epoch":
                epoch,


            "global_step":
                global_step,


            "val_loss":
                val_loss
        }


        torch.save(

            checkpoint,

            "checkpoints/best_model.pt"
        )


        print(
            "✓ Best model saved."
        )


    else:


        bad_epochs += 1


        print(

            f"Validation did not improve. "

            f"Patience: "
            f"{bad_epochs}/{PATIENCE}"
        )


    # ========================================================
    # Early Stopping
    # ========================================================

    if bad_epochs >= PATIENCE:


        print(
            "\nEarly stopping triggered."
        )


        break


# ============================================================
# 22. Training Finished
# ============================================================

print(
    "\n=============================="
)

print(
    "Training Finished"
)

print(
    "=============================="
)


print(
    "Best Validation Loss:",
    f"{best_val_loss:.4f}"
)


print(
    "Total Training Steps:",
    global_step
)


print(
    "\nBest model:"
)

print(
    "checkpoints/best_model.pt"
)


print(
    "\nTokenizer:"
)

print(
    "checkpoints/tokenizer.json"
)


# ============================================================
# Save Training History
# ============================================================

torch.save(

    {
        "train_loss":
            train_loss_history,

        "val_loss":
            val_loss_history,

        "lr":
            lr_history,

        "grad_norm":
            grad_norm_history
    },

    "checkpoints/training_history.pt"
)


print(
    "Training history saved."
)
```

到这里，Day18 的：

`train.py`

终于完整了。

（完整版里已经把第五节「保存训练曲线」加在 Training Finished 之后，和原文第 55～56 节建议一致。）

## 四十五、现在真正运行自己的 GPT

进入项目：

```bash
cd mini_gpt_project
```

运行：

```bash
python train.py
```

如果 Apple Silicon + PyTorch MPS 正常，你应该首先看到：

```text
Device: mps
```

然后类似：

```text
Character Count: 15000
Vocabulary Size: 700
Token Count: 15000

Train Samples: ...
Validation Samples: ...

Parameter Count: ...
Parameters: ...M

Expected Random Loss: 6.5511

Initial Validation Loss: 6.6...
```

注意：

Initial Validation Loss

和：

`log(V)`

应该在相似数量级。

不要求完全相等。

---

## 四十六、训练开始以后应该看到什么？

例如：

```text
Epoch= 0 Step=    0 Loss=6.64
LR=0.00001000 GradNorm=2.31

Epoch= 0 Step=   20 Loss=5.91
LR=0.00021000 GradNorm=1.87

Epoch 0 Finished
Train Loss=6.02
Val Loss=5.74

✓ Best model saved.
```

继续：

```text
Epoch 1

Train Loss=5.31
Val Loss=5.20
```

继续：

```text
Epoch 5

Train Loss=3.81
Val Loss=4.12
```

具体数值会因你的：

- corpus
- vocabulary
- 模型配置
- 随机初始化

不同而不同。

真正要观察的是：

Loss 有没有整体下降？

---

## 四十七、如果 Loss 从 6.5 降到 3，意味着什么？

Cross Entropy：

```text
6.5
↓
3.0
```

意味着模型给真实 Next Token 分配的概率整体明显提高了。

换句话说：

模型开始从文本里学到规律了。

例如随机模型：

```text
“公”
后面是什么？

完全不知道
```

训练后可能逐渐学到：

```text
公 → 司

净 → 利

利 → 润

营 → 业

股 → 份
```

更深层以后还可能学习：

```text
公司发布
公司预计
营业收入
净利润同比
风险提示
```

这样的局部上下文模式。

---

## 四十八、Loss 下降是不是等于“理解金融”？

不是。

这是一定要区分的。

我们的模型：

- 几百万参数
- 几千～几万字符
- Character Tokenizer

即使：

Loss 非常低

也很可能主要是在学习：

- 字符组合
- 词语组合
- 句式
- 训练文本模式
- 甚至 Memorization

而不是：

- 真正理解公司基本面
- 真正理解投资逻辑
- 真正预测股价

所以今天训练 MiniGPT 的目的不是造一个可实盘的金融模型。

真正目的：

> 完整理解一个语言模型到底是怎样从随机参数训练出来的。

---

## 四十九、怎么判断有没有 Overfitting？

例如：

```text
Epoch 1

Train 5.2
Val   5.4
```

Epoch 5：

```text
Train 3.5
Val   3.8
```

很好。

Epoch 10：

```text
Train 2.1
Val   3.1
```

差距开始扩大。

Epoch 15：

```text
Train 1.0
Val   4.0
```

典型：

**Overfitting**

模型：

越来越会背 Training Corpus

但是：

面对 Validation Corpus

越来越差

Day14 的知识现在真正进入 GPT 训练。

---

## 五十、为什么保存 Best Model，而不是 Last Model？

假设：

```text
Epoch 5
Val Loss = 3.1

Epoch 10
Val Loss = 2.7  ← 最好

Epoch 15
Val Loss = 3.2

Epoch 20
Val Loss = 4.0
```

如果保存：

最后 Epoch

你得到的是：

```text
Val = 4.0
```

但最佳模型其实在：

Epoch 10

所以：

```python
if val_loss < best_val_loss:
    torch.save(...)
```

非常重要。

---

## 五十一、Checkpoint 文件里面到底是什么？

训练结束：

```text
checkpoints/
│
├── best_model.pt
└── tokenizer.json
```

`best_model.pt` 里面：

- `model_state_dict`
- `optimizer_state_dict`
- `config`
- `epoch`
- `global_step`
- `val_loss`

而：

`tokenizer.json`

保存：

```text
Character
↓
Token ID
```

映射。

所以真正可复现的模型不是只有：

Weights

至少还需要：

- Architecture Config
- Tokenizer

这是非常重要的模型工程概念。

---

## 五十二、如何加载 Checkpoint？

今天先学加载，Day19 会真正使用。

```python
checkpoint = torch.load(

    "checkpoints/best_model.pt",

    map_location=device
)
```

拿配置：

```python
config = GPTConfig(
    **checkpoint["config"]
)
```

重新创建模型：

```python
model = MiniGPT(
    config
)
```

加载参数：

```python
model.load_state_dict(
    checkpoint[
        "model_state_dict"
    ]
)
```

移动设备：

```python
model = model.to(
    device
)

model.eval()
```

于是：

随机 MiniGPT

重新变成：

训练后的 MiniGPT

---

## 五十三、如果要 Resume Training 呢？

还要：

```python
optimizer.load_state_dict(

    checkpoint[
        "optimizer_state_dict"
    ]
)
```

恢复：

```python
global_step = checkpoint[
    "global_step"
]
```

以及：

```python
start_epoch = (
    checkpoint["epoch"]
    +
    1
)
```

这样才能真正：

从中断的位置继续训练。

以后做大型模型训练，这是必须的工程能力。

---

## 五十四、一个很重要的问题：我们的 Scheduler State 为什么没保存？

因为今天的 Scheduler：

不是 PyTorch Scheduler Object

而是：

```python
get_lr(global_step)
```

纯函数。

只要恢复：

`global_step`

就能重新算：

当前 LR

所以不需要单独保存 Scheduler State。

如果以后使用：

```python
torch.optim.lr_scheduler...
```

并希望精确 Resume，通常也应该保存 / 恢复它的：

```python
scheduler.state_dict()
```

---

## 五十五、今天建议增加训练曲线保存

我们已经记录：

- `train_loss_history`
- `val_loss_history`
- `lr_history`
- `grad_norm_history`

但程序退出以后这些 List 就没了。

可以训练结束后：

```python
torch.save(

    {
        "train_loss":
            train_loss_history,

        "val_loss":
            val_loss_history,

        "lr":
            lr_history,

        "grad_norm":
            grad_norm_history
    },

    "checkpoints/training_history.pt"
)
```

这样 Day19 可以直接读取画图。

建议把它加在：

Training Finished

之前。

完整 `train.py` 末尾已经包含这段保存逻辑。

于是：

```text
checkpoints/
│
├── best_model.pt
├── tokenizer.json
└── training_history.pt
```

非常清楚。

---

## 五十七、如果 MPS 训练报错怎么办？

我们的模型只使用比较基础的 PyTorch 操作，Apple Silicon 一般可以运行。

如果遇到某个 MPS Operator 不支持，可以先：

```text
Device = CPU
```

验证代码逻辑。

例如临时：

```python
device = torch.device(
    "cpu"
)
```

我们的 MiniGPT 很小，所以 CPU 也可以训练，只是更慢。

不要为了使用 MPS 而改变模型逻辑。

---

## 五十八、Mac 上训练时建议观察什么？

第一次不要一启动就离开。

至少观察前：

100～200 Steps

重点：

- Loss
- LR
- GradNorm

例如：

```text
Step 0

Loss      6.7
LR        很小
GradNorm  2.1
```

Warmup：

```text
Step 100

Loss      5.8
LR        上升
GradNorm  1.4
```

继续：

```text
Step 500

Loss      4.2
LR        开始下降
GradNorm  0.9
```

这种整体趋势通常比只看最终 Loss 有意义。

---

## 五十九、几个典型故障

### 1. Loss 完全不下降

例如：

```text
6.7
6.7
6.7
6.7
```

检查：

- X / Y Shift 对不对？
- `optimizer.step()` 有没有执行？
- Learning Rate 是否太小？
- 参数 `requires_grad` 是否正常？
- Corpus 是否异常？

### 2. Loss 很快 NaN

检查：

- Learning Rate 是否太大？
- Gradient Norm 是否爆炸？
- 输入是否存在异常？
- MPS 数值问题？

### 3. Train Loss 很低，Val Loss 很高

Overfitting

考虑：

- 增加语料
- 降低模型大小
- 增加 Dropout
- Weight Decay
- Early Stopping

### 4. Loss 下降特别快

比如：

```text
6
↓
1
↓
0.1
```

别急着高兴。

可能你的：

corpus

重复度极高。

模型只是快速：

Memorize

所以一定看 Validation。

---

## 六十、Day18 今日作业

1. 为什么随机语言模型的初始 Loss 大约是 `log(vocab_size)`？
2. 为什么 MiniGPT 训练使用 AdamW？
3. Warmup 在今天的训练中解决什么问题？
4. 为什么训练时要 Gradient Clipping？
5. `optimizer.step()` 执行的那一刻发生了什么？
6. 为什么 Validation 不能执行 `backward()`？
7. 为什么应该保存 Best Model，而不是简单保存 Last Model？
8. 为什么保存模型时还要保存 Config 和 Tokenizer？
9. `model.state_dict()` 和 `optimizer.state_dict()` 分别保存什么？
10. 为什么 Resume Training 最好恢复 Optimizer State？
11. `global_step` 为什么需要保存？
12. Train Loss 一直下降而 Validation Loss 上升说明什么？

---

## 六十一、作业参考答案

### 1. 为什么随机语言模型 Loss ≈ log(V)？

随机模型面对：

V 个 Token

如果近似均匀预测：

```text
p ≈ 1 / V
```

Cross Entropy：

```text
Loss = -log(p)
```

代入：

```text
Loss = -log(1 / V) = log(V)
```

例如：

```text
V = 100

Loss ≈ log(100)
≈ 4.605
```

如果：

```text
V = 1000
```

那么：

```text
Loss ≈ 6.91
```

所以这是一个非常好的：

**Sanity Check**

如果随机初始化模型一开始就在这个数量级附近，通常比较合理。

### 2. 为什么今天使用 AdamW？

因为我们的 MiniGPT 是 Transformer。

AdamW 提供：

```text
Adam
=
Momentum 类信息
+
Adaptive Update

再加上：

Decoupled Weight Decay
```

它是 Transformer 训练中非常常见的优化器选择。

但注意：

不是因为“GPT 必须用 AdamW”。

SGD、Adam 等也能训练模型，只是优化特性不同。

### 3. Warmup 解决什么？

模型刚初始化：

- Embedding 随机
- Attention 随机
- FFN 随机

训练早期梯度可能不稳定。

如果一开始直接：

`MAX_LR`

参数可能更新过猛。

所以：

```text
很小 LR
↓
逐渐增加
↓
Peak LR
```

让训练早期更平稳。

### 4. 为什么 Gradient Clipping？

如果某一步：

Gradient Norm

突然非常大：

```text
1
↓
300
```

参数可能发生剧烈更新。

所以：

```python
clip_grad_norm_(
    model.parameters(),
    max_norm=1.0
)
```

限制异常梯度的整体大小。

但它只是安全措施之一，不能代替对 LR、数据、模型和数值问题的诊断。

### 5. optimizer.step() 那一刻发生什么？

这一刻：

模型参数真正发生改变。

例如：

- Token Embedding
- Q / K / V Weight
- Attention Output Weight
- FFN Weight
- LayerNorm Parameter
- LM Head

都会根据：

- Gradient
- AdamW 内部状态
- Learning Rate
- Weight Decay

被更新。

所以：

```text
loss.backward()
=
计算怎么改

optimizer.step()
=
真的改
```

### 6. 为什么 Validation 不 Backward？

Validation 的目的：

测试模型对没有参与参数学习的数据表现如何。

如果：

```python
val_loss.backward()

optimizer.step()
```

Validation 数据就参与了参数更新。

那么它已经变成训练数据的一部分。

正确：

```python
model.eval()

with torch.no_grad():
    ...
```

### 7. 为什么保存 Best Model？

例如：

```text
Epoch 5
Val = 3.2

Epoch 10
Val = 2.5  ← Best

Epoch 15
Val = 2.9

Epoch 20
Val = 3.8
```

最后模型：

```text
Val = 3.8
```

已经过拟合。

真正应该保存：

Epoch 10

所以：

```python
if val_loss < best_val_loss:
    torch.save(...)
```

### 8. 为什么还要保存 Config 和 Tokenizer？

模型 Weight 本身不能告诉你：

- `embed_dim` 是多少
- `num_heads` 是多少
- `num_layers` 是多少
- `vocab_size` 是多少

所以需要 Config。

更重要的是 Tokenizer。

训练时：

```text
公 → 17
司 → 82
```

推理时必须还是：

```text
公 → 17
司 → 82
```

否则模型看到的是完全不同的 Token。

所以一个语言模型至少可以理解为：

```text
Architecture
+
Weights
+
Tokenizer
```

### 9. Model State 和 Optimizer State

`model.state_dict()` 保存：

- Embedding Weight
- Attention Weight
- FFN Weight
- LayerNorm 参数
- LM Head Weight
- ...

也就是：

模型学到的参数。

而：

`optimizer.state_dict()`

保存：

- Parameter Groups
- Learning Rate
- Adam First Moment
- Adam Second Moment
- Step 等

也就是：

优化器自己的训练状态。

### 10. 为什么 Resume 要恢复 Optimizer？

AdamW 有：

- m
- v
- step

等历史状态。

如果只恢复模型：

```text
Model
恢复到 Step 10000

Optimizer
却像 Step 0
```

训练状态并没有完整恢复。

所以真正 Resume 通常应该同时恢复：

- Model
- Optimizer
- Scheduler（如有状态）
- Global Step

### 11. 为什么保存 global_step？

因为我们今天：

```python
get_lr(
    global_step
)
```

根据 Global Step 计算：

- Warmup
- Cosine Decay

假设已经训练到：

Step 5000

Resume 后如果：

```python
global_step = 0
```

Learning Rate Schedule 就会重新从 Warmup 开始。

所以需要恢复真正训练进度。

### 12. Train Loss ↓，Val Loss ↑ 是什么？

Day14：

**Overfitting**

模型越来越适应：

Training Corpus

但泛化到：

Validation Corpus

越来越差。

应该考虑：

- Early Stopping
- 更多数据
- Dropout
- Weight Decay
- 减小模型
- 提高语料质量

而不是继续疯狂增加 Epoch。

---

## 六十二、Day18 今天真正要运行什么？

今天不是只“看懂代码”。

我建议你一定真正运行：

```bash
python train.py
```

然后至少观察：

1. Initial Validation Loss
2. Expected Random Loss
3. Training Loss
4. Validation Loss
5. Learning Rate
6. Gradient Norm
7. Best Model 什么时候保存
8. Early Stopping 有没有触发

这是这门课程到目前为止第一次真正的：

**模型训练实验。**

---

## 六十三、建议你记录第一次训练结果

比如自己记一个小表：

| 项目 | 你的结果 |
|------|----------|
| Corpus Characters | |
| Vocabulary Size | |
| Parameters | |
| Context Length | 64 |
| Batch Size | 16 |
| Initial Val Loss | |
| log(V) | |
| Best Val Loss | |
| Best Epoch | |
| Total Steps | |

这个记录非常有价值。

因为 Day19 我们会根据这些结果分析：

这个 MiniGPT 到底学到了什么？

---

## 六十四、Day18 完成后的工程

现在我们的项目已经从 Day16 的一个模型文件，发展成：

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
├── corpus.txt
│
├── train.py
│
└── checkpoints/
    │
    ├── best_model.pt
    ├── tokenizer.json
    └── training_history.pt
```

现在状态：

```text
Tokenizer        ✅

Dataset          ✅

DataLoader       ✅

MiniGPT          ✅

Forward          ✅

CrossEntropy     ✅

Backward         ✅

AdamW            ✅

Warmup           ✅

Cosine Decay     ✅

Gradient Clip    ✅

Validation       ✅

Early Stopping   ✅

Checkpoint       ✅

Generation       ❌
```

只差最后非常有意思的一块：

让它说话。

---

## 六十五、从 Day1 到 Day18，我们实际上已经走完了一次模型开发

最开始 Day1：

```text
AI
ML
DL
LLM

到底什么关系？
```

现在已经到了：

```text
自己定义 Transformer
↓
自己定义 Tokenizer
↓
自己制作 Dataset
↓
自己定义 Loss
↓
自己 Backward
↓
自己设计 Scheduler
↓
自己训练
↓
自己保存 Checkpoint
```

这已经不再只是：

“会调用一个大模型 API”。

而是真正进入：

**模型开发。**

当然我们的 MiniGPT 极小，训练数据也极少，但整个技术链是真实的。

---

## 六十六、今天最重要的一段代码

如果 Day18 只能记住一段：

```python
optimizer.zero_grad()

logits = model(x)

loss = F.cross_entropy(
    logits.reshape(-1, vocab_size),
    y.reshape(-1)
)

loss.backward()

torch.nn.utils.clip_grad_norm_(
    model.parameters(),
    1.0
)

optimizer.step()
```

这就是 MiniGPT 学习的核心。

周围那些：

- Dataset
- Warmup
- Validation
- Checkpoint
- Early Stopping

是在让这个训练过程：

- 可用
- 稳定
- 可监控
- 可恢复
- 可泛化

---

## Day 18 最重要的一句话

> 语言模型的训练，本质上就是不断让模型根据过去 Token 预测下一个 Token，用 Cross Entropy 衡量错误，再通过 Backward + Optimizer 修改 Transformer 的全部可训练参数。

压缩成一张图：

```text
              X
            [B, T]
              ↓
           MiniGPT
              ↓
        Logits [B, T, V]
              ↓
       Cross Entropy ← Y
              ↓
            Loss
              ↓
          Backward
              ↓
          Gradient
              ↓
           AdamW
              ↓
      更新 Transformer 参数
              │
              └─────────────┐
                            ↓
                       下一 Batch
```

Day18 到这里完整结束。

---

## 预告：Day 19

下一课：

**Day19：让自己的 MiniGPT 真正生成文字**

我们会加载今天的：

```text
best_model.pt
+
tokenizer.json
```

然后亲手实现：

```text
Prompt
↓
MiniGPT
↓
Last Token Logits
↓
Temperature
↓
Top-K
↓
Top-P
↓
Sampling
↓
Next Token
↓
Append
↓
继续生成
```

同时读取 `training_history.pt`，真正画出：

- Loss Curve
- Learning Rate Curve
- Gradient Norm Curve

然后比较：

- Greedy
- Temperature
- Top-K
- Top-P

生成出来的文本到底有什么不同。

到 Day19，你今天训练出来的这个 MiniGPT 才第一次真正从：

一个训练文件

变成：

一个可以输入 Prompt、继续生成文字的小语言模型。

