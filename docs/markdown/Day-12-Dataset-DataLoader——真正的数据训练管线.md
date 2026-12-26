# Day 12：Dataset / DataLoader——真正的数据训练管线

Day11 我们第一次完整训练了一个金融文本情感分类模型：

```text
金融文本
↓
encode()
↓
Tensor
↓
Embedding
↓
Pooling
↓
Classifier
↓
Loss
↓
Backward
↓
Optimizer
```

但是 Day11 有一个非常“不工程化”的地方：

```python
X = torch.tensor(...)
y = torch.tensor(...)

logits = model(X)
```

我们把全部数据一次性送进模型。

16 条数据当然没问题。

但以后可能是：

- 10 万条公告
- 100 万条新闻
- 几千万个训练样本

显然不能：

```python
model(100万条数据)
```

所以今天正式学习 PyTorch 数据训练体系：

**Dataset + DataLoader + Mini-Batch Training**

今天结束以后，你应该彻底理解这几个经常出现的词：

- Dataset
- Sample
- Batch
- Batch Size
- DataLoader
- Shuffle
- Step
- Epoch

而且我们会把 Day11 的金融情感分类模型改造成真正的：

**Mini-Batch Training Pipeline**

---

## 一、先理解为什么需要 Batch

假设我们有：

100000 条金融新闻

每条经过 Tokenizer 后：

```text
Sequence Length = 128
```

Embedding：

```text
Embedding Dim = 768
```

如果一次全部送进去：

```text
[100000, 128, 768]
```

单按 float32 的中间表示就已经非常大，更别说训练还需要保存：

- Activation
- Gradient
- Optimizer State
- Attention Matrix
- ...

所以实际训练一般：

```text
100000 条数据
      ↓
Batch Size = 64
      ↓
每次拿 64 条
      ↓
Forward
      ↓
Backward
      ↓
Update
      ↓
再拿 64 条
```

这就是：

**Mini-Batch Training**

---

## 二、Dataset 是什么？

PyTorch 中：

```python
torch.utils.data.Dataset
```

可以理解成：

> 告诉程序：我的训练数据有哪些，以及怎样取出第 i 条数据。

一个 Dataset 最核心需要实现：

```python
__len__()
```

和：

```python
__getitem__()
```

---

## 三、`__len__()` 是什么？

例如：

```python
len(dataset)
```

返回：

```text
100000
```

表示：

数据集有 100000 个 Sample。

---

## 四、`__getitem__()` 是什么？

例如：

```python
dataset[10]
```

应该返回：

第 10 条训练数据

例如：

```python
(
    token_ids,
    label
)
```

所以：

```text
Dataset
│
├── __len__()
│      ↓
│   数据有多少条
│
└── __getitem__(index)
       ↓
    第 index 条是什么
```

---

## 五、先写最简单的 Dataset

创建：

`day12_dataset_basic.py`

```python
import torch

from torch.utils.data import Dataset


class SimpleDataset(Dataset):

    def __init__(self):

        self.X = torch.tensor([
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
            [7.0, 8.0],
        ])

        self.y = torch.tensor([
            0,
            1,
            0,
            1
        ])


    def __len__(self):

        return len(
            self.X
        )


    def __getitem__(
        self,
        index
    ):

        return (
            self.X[index],
            self.y[index]
        )


dataset = SimpleDataset()


print(
    "Dataset Size:",
    len(dataset)
)


print(
    "\nSample 0:"
)

print(
    dataset[0]
)


print(
    "\nSample 2:"
)

print(
    dataset[2]
)
```

运行：

```bash
python day12_dataset_basic.py
```

你会发现：

```python
dataset[0]
```

返回：

```text
(
 tensor([1., 2.]),
 tensor(0)
)
```

这就是一个：

**Sample**

---

## 六、Dataset 本身并不负责 Batch

这里特别容易混。

Dataset 只负责：

```text
我有多少数据？

第 i 条数据是什么？
```

它不负责：

- 一次拿多少条
- 是否随机
- 怎么组成 Batch

这些主要交给：

**DataLoader**

---

## 七、DataLoader 是什么？

```python
from torch.utils.data import DataLoader
```

它负责：

```text
Dataset
↓
取 Sample
↓
组成 Batch
↓
Shuffle
↓
不断迭代
```

例如：

```python
loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True
)
```

意思：

```text
每次拿 2 条数据

并且每个 Epoch 打乱顺序
```

---

## 八、第一个 DataLoader

在刚才程序后增加：

```python
from torch.utils.data import DataLoader


loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=False
)


for batch_index, (
    batch_x,
    batch_y
) in enumerate(loader):

    print(
        "\nBatch:",
        batch_index
    )

    print(
        "X:"
    )

    print(
        batch_x
    )

    print(
        "y:"
    )

    print(
        batch_y
    )
```

我们的 Dataset：

```text
Sample 0
Sample 1
Sample 2
Sample 3
```

Batch Size：

```text
2
```

所以：

```text
Batch 0
=
Sample 0 + Sample 1

Batch 1
=
Sample 2 + Sample 3
```

---

## 九、Shape 会发生什么？

单个 Sample：

```text
X:
[2]

y:
[]
```

DataLoader 自动组成 Batch：

```text
batch_x:
[2, 2]

batch_y:
[2]
```

所以 DataLoader 非常重要的一项工作就是：

把多个 Sample 自动堆叠成 Batch Tensor。

---

## 十、Batch Size 到底是什么？

假设：

```text
Dataset Size = 1000

Batch Size = 100
```

那么：

```text
Batch 1 → 100 条
Batch 2 → 100 条
...
Batch 10 → 100 条
```

于是：

```text
1 Epoch
=
10 Batch
```

如果每个 Batch 更新一次参数：

```text
1 Epoch
=
10 Steps
```

---

## 十一、如果不能整除怎么办？

假设：

```text
Dataset = 1050
Batch Size = 100
```

那么：

```text
Batch 1～10
=
100

Batch 11
=
50
```

DataLoader 默认会保留最后：

50

条。

如果不想要最后这个小 Batch：

```python
DataLoader(
    dataset,
    batch_size=100,
    drop_last=True
)
```

那么最后 50 条本 Epoch 被丢弃。

所以：

```python
drop_last=False
```

默认：

保留最后不完整 Batch

而：

```python
drop_last=True
```

表示：

丢弃最后不完整 Batch

---

## 十二、什么是 Shuffle？

假设数据：

```text
1
2
3
4
5
6
```

如果：

```python
shuffle=False
```

每个 Epoch：

```text
1 2
3 4
5 6
```

永远这个顺序。

如果：

```python
shuffle=True
```

第一轮可能：

```text
3 1
6 2
4 5
```

下一轮：

```text
5 2
1 4
6 3
```

---

## 十三、训练数据为什么通常 Shuffle？

假设你的数据刚好：

前 500 条：

Positive

后 500 条：

Negative

如果不 Shuffle：

```text
Batch1
全部 Positive

Batch2
全部 Positive

...

后面
全部 Negative
```

模型更新过程会受到数据顺序影响。

Shuffle 后：

```text
Positive
Negative
Positive
Positive
Negative
...
```

Batch 更接近整体数据分布。

所以：

普通独立样本训练集通常会 Shuffle。

---

## 十四、但量化数据有一个非常重要的例外

这个地方对我们课程尤其重要。

未来我们第二阶段做：

股票时间序列

例如：

```text
2020
↓
2021
↓
2022
↓
2023
↓
2024
↓
2025
```

不能随便把：

2025 年的数据

泄漏到：

2021 年的训练决策

所以金融时间序列的：

Train / Validation / Test

切分必须严格考虑时间顺序。

例如：

```text
2020-2023
Training

2024
Validation

2025
Test
```

不能像普通图片分类那样：

```python
random_split()
```

随便打乱时间后切分。

不过注意两个层次：

“训练集如何按时间划分” 和 “已经确定的训练样本内部是否允许 Shuffle” 不是完全同一个问题。

具体要根据模型和样本定义决定。

第二阶段我们会专门研究：

**Time-Series Split / Look-Ahead Bias**

这在量化里比今天的普通 Shuffle 重要得多。

---

## 十五、现在把 Day11 的金融情感数据 Dataset 化

这才是今天真正的实践。

创建：

`day12_sentiment_dataloader.py`

先导入：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import (
    Dataset,
    DataLoader
)
```

---

## 十六、准备数据

```python
samples = [

    # Positive

    ("公司业绩大幅增长", 1),
    ("净利润同比增长", 1),
    ("公司获得重大订单", 1),
    ("营业收入创新高", 1),
    ("公司上调全年业绩预期", 1),
    ("主营业务持续增长", 1),
    ("公司盈利能力明显改善", 1),
    ("产品销售收入快速增长", 1),

    # Negative

    ("公司业绩大幅下降", 0),
    ("净利润同比下滑", 0),
    ("公司出现重大亏损", 0),
    ("营业收入明显下降", 0),
    ("公司下调全年业绩预期", 0),
    ("主营业务持续恶化", 0),
    ("公司盈利能力明显下降", 0),
    ("产品销售收入大幅下滑", 0),
]
```

---

## 十七、Vocabulary

```python
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


vocab = {

    PAD_TOKEN: 0,

    UNK_TOKEN: 1
}


for text, label in samples:

    for char in text:

        if char not in vocab:

            vocab[char] = len(vocab)


MAX_LEN = 16
```

---

## 十八、encode()

```python
def encode(text):

    ids = []


    for char in text:

        token_id = vocab.get(

            char,

            vocab[UNK_TOKEN]
        )

        ids.append(
            token_id
        )


    # Truncation

    ids = ids[:MAX_LEN]


    # Padding

    while len(ids) < MAX_LEN:

        ids.append(
            vocab[PAD_TOKEN]
        )


    return ids
```

这些和 Day11 一样。

真正变化从下面开始。

---

## 十九、自己实现 SentimentDataset

```python
class SentimentDataset(Dataset):

    def __init__(
        self,
        samples
    ):

        self.samples = samples


    def __len__(self):

        return len(
            self.samples
        )


    def __getitem__(
        self,
        index
    ):

        # -------------------------
        # 取第 index 条数据
        # -------------------------

        text, label = (
            self.samples[index]
        )


        # -------------------------
        # Text -> Token IDs
        # -------------------------

        token_ids = encode(
            text
        )


        # -------------------------
        # 转 Tensor
        # -------------------------

        token_ids = torch.tensor(

            token_ids,

            dtype=torch.long
        )


        label = torch.tensor(

            label,

            dtype=torch.long
        )


        return (
            token_ids,
            label
        )
```

---

## 二十、Dataset 到底做了什么？

例如：

```python
dataset = SentimentDataset(
    samples
)
```

然后：

```python
dataset[0]
```

内部自动：

```text
samples[0]

↓

("公司业绩大幅增长", 1)

↓

encode()

↓

Token IDs

↓

Tensor

↓

(
 token_tensor,
 label_tensor
)
```

所以：

> Dataset 把“原始业务数据”包装成“模型需要的训练样本”。

这是非常重要的工程思想。

---

## 二十一、创建 DataLoader

```python
dataset = SentimentDataset(
    samples
)


train_loader = DataLoader(

    dataset,

    batch_size=4,

    shuffle=True
)
```

现在：

```text
Dataset = 16

Batch Size = 4
```

所以：

```text
1 Epoch
=
4 Batch
```

如果每个 Batch：

```python
optimizer.step()
```

一次，那么：

```text
1 Epoch
=
4 Step
```

---

## 二十二、观察 DataLoader

正式训练前，先：

```python
for batch_index, (
    batch_x,
    batch_y
) in enumerate(train_loader):

    print(
        "Batch:",
        batch_index
    )

    print(
        "X Shape:",
        batch_x.shape
    )

    print(
        "y Shape:",
        batch_y.shape
    )
```

应该：

```text
Batch 0

X Shape:
[4, 16]

y Shape:
[4]
```

每个 Batch 都是：

4 句话 × 16 Token

---

## 二十三、模型继续复用 Day11

```python
class SentimentModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embed_dim=32
    ):

        super().__init__()


        self.embedding = nn.Embedding(

            vocab_size,

            embed_dim,

            padding_idx=0
        )


        self.classifier = nn.Linear(

            embed_dim,

            2
        )


    def forward(self, x):

        # -------------------------
        # Embedding
        # -------------------------

        embeddings = self.embedding(
            x
        )

        # [B, T, C]


        # -------------------------
        # PAD Mask
        # -------------------------

        mask = (
            x != 0
        ).unsqueeze(-1)


        # -------------------------
        # 清除 PAD
        # -------------------------

        embeddings = (
            embeddings
            *
            mask
        )


        # -------------------------
        # Sum
        # -------------------------

        summed = embeddings.sum(
            dim=1
        )


        # -------------------------
        # Length
        # -------------------------

        lengths = mask.sum(
            dim=1
        ).clamp(
            min=1
        )


        # -------------------------
        # Mean Pooling
        # -------------------------

        pooled = (
            summed
            /
            lengths
        )


        # -------------------------
        # Classification
        # -------------------------

        logits = self.classifier(
            pooled
        )


        return logits
```

注意：

模型几乎完全没变。

变化的是：

数据管线。

这是 Dataset / DataLoader 的价值。

---

## 二十四、真正的 Mini-Batch Training Loop

现在 Training Loop 和 Day11 不一样了。

Day11：

```python
logits = model(X)
```

全部数据一次进去。

Day12：

```python
for batch_x, batch_y in train_loader:
```

每次只训练一个 Batch。

完整核心：

```python
model = SentimentModel(
    vocab_size=len(vocab),
    embed_dim=32
)


criterion = nn.CrossEntropyLoss()


optimizer = torch.optim.Adam(

    model.parameters(),

    lr=0.01
)


EPOCHS = 100


for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0


    for batch_x, batch_y in train_loader:


        # ==========================
        # 1. Clear Gradient
        # ==========================

        optimizer.zero_grad()


        # ==========================
        # 2. Forward
        # ==========================

        logits = model(
            batch_x
        )


        # ==========================
        # 3. Loss
        # ==========================

        loss = criterion(
            logits,
            batch_y
        )


        # ==========================
        # 4. Backward
        # ==========================

        loss.backward()


        # ==========================
        # 5. Update
        # ==========================

        optimizer.step()


        total_loss += (
            loss.item()
        )


    # ==============================
    # Epoch Average Loss
    # ==============================

    average_loss = (

        total_loss
        /
        len(train_loader)
    )


    if epoch % 10 == 0:

        print(

            f"Epoch={epoch:3d} "

            f"Loss={average_loss:.6f}"
        )
```

---

## 二十五、现在 Training Loop 有两层循环

这是今天最重要的结构：

```python
for epoch in range(EPOCHS):

    for batch_x, batch_y in train_loader:

        ...
```

外层：

Epoch

内层：

Batch

假设：

```text
Dataset = 16
Batch = 4
Epoch = 100
```

那么：

```text
每个 Epoch：

4 Batch
=
4 Step
```

100 Epoch：

```text
100 × 4
=
400 Step
```

也就是说：

```python
optimizer.step()
```

执行：

400 次

---

## 二十六、为什么 Epoch Loss 要取平均？

在 Mini-Batch 训练中，一个 Epoch 有多个 Loss。

比如：

```text
Batch 1 Loss = 0.80
Batch 2 Loss = 0.65
Batch 3 Loss = 0.52
Batch 4 Loss = 0.43
```

我们希望得到：

这个 Epoch 整体训练得怎么样？

最简单就是平均：

```python
average_loss = (
    total_loss
    /
    len(train_loader)
)
```

得到：

```text
(0.80 + 0.65 + 0.52 + 0.43) / 4
=
0.60
```

于是可以观察：

```text
Epoch 0     Loss 0.72
Epoch 10    Loss 0.41
Epoch 20    Loss 0.19
Epoch 30    Loss 0.08
...
```

严格来说，如果最后一个 Batch 大小不同，按 batch loss 简单平均不一定等价于逐样本平均；正式工程中可以按样本数加权。今天先掌握基本思想。

## 二十七、完整 Day12 情感分类程序

前面代码是分段讲的。为了避免你又需要自己拼，这里直接给一个可以独立运行的完整版本。

文件：

`day12_sentiment_dataloader.py`

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader


# ============================================================
# 1. 固定随机种子
# ============================================================

torch.manual_seed(42)


# ============================================================
# 2. 原始训练数据
#
# label:
# 0 = 负面
# 1 = 正面
# ============================================================

samples = [

    # Positive
    ("公司业绩大幅增长", 1),
    ("净利润同比增长", 1),
    ("公司获得重大订单", 1),
    ("营业收入创新高", 1),
    ("公司上调全年业绩预期", 1),
    ("主营业务持续增长", 1),
    ("公司盈利能力明显改善", 1),
    ("产品销售收入快速增长", 1),

    # Negative
    ("公司业绩大幅下降", 0),
    ("净利润同比下滑", 0),
    ("公司出现重大亏损", 0),
    ("营业收入明显下降", 0),
    ("公司下调全年业绩预期", 0),
    ("主营业务持续恶化", 0),
    ("公司盈利能力明显下降", 0),
    ("产品销售收入大幅下滑", 0),
]


# ============================================================
# 3. Vocabulary
# ============================================================

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


vocab = {
    PAD_TOKEN: 0,
    UNK_TOKEN: 1
}


for text, label in samples:

    for char in text:

        if char not in vocab:

            vocab[char] = len(vocab)


print(
    "Vocabulary Size:",
    len(vocab)
)


# ============================================================
# 4. 文本最大长度
# ============================================================

MAX_LEN = 16


# ============================================================
# 5. Encoder
#
# 中文文本
# ↓
# 字符
# ↓
# Token ID
# ↓
# Padding / Truncation
# ============================================================

def encode(text):

    ids = []


    for char in text:

        token_id = vocab.get(
            char,
            vocab[UNK_TOKEN]
        )

        ids.append(
            token_id
        )


    # 截断

    ids = ids[:MAX_LEN]


    # Padding

    while len(ids) < MAX_LEN:

        ids.append(
            vocab[PAD_TOKEN]
        )


    return ids


# ============================================================
# 6. Dataset
# ============================================================

class SentimentDataset(Dataset):

    def __init__(
        self,
        samples
    ):

        self.samples = samples


    def __len__(self):

        return len(
            self.samples
        )


    def __getitem__(
        self,
        index
    ):

        # 获取原始 Sample

        text, label = (
            self.samples[index]
        )


        # Text -> Token IDs

        token_ids = encode(
            text
        )


        # 转 Tensor

        token_ids = torch.tensor(
            token_ids,
            dtype=torch.long
        )


        label = torch.tensor(
            label,
            dtype=torch.long
        )


        return (
            token_ids,
            label
        )


# ============================================================
# 7. 创建 Dataset
# ============================================================

dataset = SentimentDataset(
    samples
)


print(
    "Dataset Size:",
    len(dataset)
)


print(
    "First Sample:",
    dataset[0]
)


# ============================================================
# 8. DataLoader
# ============================================================

BATCH_SIZE = 4


train_loader = DataLoader(

    dataset,

    batch_size=BATCH_SIZE,

    shuffle=True
)


print(
    "Batch Count:",
    len(train_loader)
)


# ============================================================
# 9. 定义模型
# ============================================================

class SentimentModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embed_dim=32
    ):

        super().__init__()


        # Token ID
        # ↓
        # Embedding Vector

        self.embedding = nn.Embedding(

            vocab_size,

            embed_dim,

            padding_idx=0
        )


        # Sentence Vector
        # ↓
        # Positive / Negative

        self.classifier = nn.Linear(

            embed_dim,

            2
        )


    def forward(self, x):

        # x:
        # [B, T]


        # --------------------------------
        # Embedding
        # --------------------------------

        embeddings = self.embedding(
            x
        )

        # [B, T, C]


        # --------------------------------
        # PAD Mask
        # --------------------------------

        mask = (
            x != 0
        ).unsqueeze(-1)

        # [B, T, 1]


        # --------------------------------
        # 清除 PAD
        # --------------------------------

        embeddings = (
            embeddings
            *
            mask
        )


        # --------------------------------
        # Token Vector 求和
        # --------------------------------

        summed = embeddings.sum(
            dim=1
        )

        # [B, C]


        # --------------------------------
        # 有效 Token 数量
        # --------------------------------

        lengths = mask.sum(
            dim=1
        ).clamp(
            min=1
        )

        # [B, 1]


        # --------------------------------
        # Masked Mean Pooling
        # --------------------------------

        pooled = (
            summed
            /
            lengths
        )

        # [B, C]


        # --------------------------------
        # Classification
        # --------------------------------

        logits = self.classifier(
            pooled
        )

        # [B, 2]

        return logits


# ============================================================
# 10. 创建模型
# ============================================================

model = SentimentModel(

    vocab_size=len(vocab),

    embed_dim=32
)


# ============================================================
# 11. Loss
# ============================================================

criterion = nn.CrossEntropyLoss()


# ============================================================
# 12. Optimizer
# ============================================================

optimizer = torch.optim.Adam(

    model.parameters(),

    lr=0.01
)


# ============================================================
# 13. Training
# ============================================================

EPOCHS = 100


print(
    "\n开始训练...\n"
)


for epoch in range(EPOCHS):


    # 训练模式

    model.train()


    total_loss = 0.0

    total_correct = 0

    total_samples = 0


    # ========================================================
    # 一个 Epoch 中遍历所有 Batch
    # ========================================================

    for batch_x, batch_y in train_loader:


        # ----------------------------------------------------
        # 1. 清空梯度
        # ----------------------------------------------------

        optimizer.zero_grad()


        # ----------------------------------------------------
        # 2. Forward
        # ----------------------------------------------------

        logits = model(
            batch_x
        )


        # ----------------------------------------------------
        # 3. Loss
        # ----------------------------------------------------

        loss = criterion(
            logits,
            batch_y
        )


        # ----------------------------------------------------
        # 4. Backward
        # ----------------------------------------------------

        loss.backward()


        # ----------------------------------------------------
        # 5. 更新参数
        # ----------------------------------------------------

        optimizer.step()


        # ----------------------------------------------------
        # 6. 统计 Loss
        #
        # loss.item() 是当前 Batch 的平均 Loss。
        #
        # 乘 batch_size 后累加，
        # 最后除以样本总数，
        # 得到更严格的逐样本平均 Loss。
        # ----------------------------------------------------

        current_batch_size = (
            batch_x.size(0)
        )


        total_loss += (
            loss.item()
            *
            current_batch_size
        )


        # ----------------------------------------------------
        # 7. 统计 Accuracy
        # ----------------------------------------------------

        predictions = torch.argmax(
            logits,
            dim=1
        )


        total_correct += (
            predictions
            ==
            batch_y
        ).sum().item()


        total_samples += (
            current_batch_size
        )


    # ========================================================
    # 一个 Epoch 结束
    # ========================================================

    average_loss = (
        total_loss
        /
        total_samples
    )


    accuracy = (
        total_correct
        /
        total_samples
    )


    if epoch % 10 == 0:

        print(

            f"Epoch={epoch:3d} "

            f"Loss={average_loss:.6f} "

            f"Accuracy={accuracy:.2%}"
        )


# ============================================================
# 14. Prediction Function
# ============================================================

def predict(text):


    # 推理模式

    model.eval()


    # Text -> Token IDs

    token_ids = encode(
        text
    )


    # 增加 Batch 维度：
    #
    # [T]
    #
    # ->
    #
    # [1, T]

    input_tensor = torch.tensor(

        [token_ids],

        dtype=torch.long
    )


    # 推理不计算 Gradient

    with torch.no_grad():


        # Forward

        logits = model(
            input_tensor
        )


        # Logits -> Probability

        probabilities = F.softmax(

            logits,

            dim=-1
        )


        # 找最大概率类别

        prediction = torch.argmax(

            probabilities,

            dim=-1

        ).item()


    label = (

        "正面"

        if prediction == 1

        else "负面"
    )


    negative_probability = (
        probabilities[0][0].item()
    )


    positive_probability = (
        probabilities[0][1].item()
    )


    return (
        label,
        negative_probability,
        positive_probability
    )


# ============================================================
# 15. Test
# ============================================================

print(
    "\n训练结束，开始预测：\n"
)


test_texts = [

    "公司净利润大幅增长",

    "公司出现严重亏损",

    "营业收入持续增长",

    "公司盈利能力下降",

    "公司获得新的订单",

    "主营业务明显恶化"
]


for text in test_texts:


    (
        label,
        negative_prob,
        positive_prob

    ) = predict(text)


    print(
        f"文本：{text}"
    )


    print(
        f"预测：{label}"
    )


    print(
        f"负面概率：{negative_prob:.2%}"
    )


    print(
        f"正面概率：{positive_prob:.2%}"
    )


    print(
        "-" * 40
    )
```

这就是今天的核心完整项目。

## 二十八、Day11 和 Day12 到底改变了什么？

这个区别必须搞清楚。

### Day11

我们提前：

```python
X = torch.tensor(...)
y = torch.tensor(...)
```

然后：

```python
for epoch in range(EPOCHS):

    logits = model(X)

    loss = criterion(
        logits,
        y
    )

    ...
```

相当于：

```text
整个 Dataset
=
一个巨大 Batch
```

### Day12

变成：

```text
原始 Samples
↓
Dataset
↓
DataLoader
↓
Batch 1
↓
Training Step
↓
Batch 2
↓
Training Step
↓
...
```

代码：

```python
for epoch in range(EPOCHS):

    for batch_x, batch_y in train_loader:

        optimizer.zero_grad()

        logits = model(
            batch_x
        )

        loss = criterion(
            logits,
            batch_y
        )

        loss.backward()

        optimizer.step()
```

这就是实际深度学习训练最经典的结构之一。

---

## 二十九、Dataset 和 DataLoader 的职责一定不要混

可以这样记：

**Dataset = 仓库**

它负责：

```text
仓库里有多少货？

第 100 件货是什么？
```

也就是：

```python
len(dataset)

dataset[100]
```

**DataLoader = 运输系统**

它负责：

```text
每车装多少货？
是否打乱取货顺序？
每次把哪批货送给模型？
```

也就是：

- Batch
- Shuffle
- Iteration

所以：

```text
Dataset
↓
Sample

DataLoader
↓
Batch
```

---

## 三十、为什么不直接自己切 Batch？

当然可以写：

```python
for i in range(
    0,
    len(X),
    batch_size
):

    batch_x = X[
        i:i+batch_size
    ]
```

但实际训练还会涉及：

- Shuffle
- 多进程加载
- 自定义 Collate
- Padding
- Pinned Memory
- Distributed Training
- 数据预取

DataLoader 已经帮我们建立了统一的数据管线。

所以以后看到：

```python
DataLoader(...)
```

不要把它理解成：

“一个简单的 for 循环工具。”

它实际上是 PyTorch 训练系统非常重要的基础设施。

---

## 三十一、DataLoader 常见参数

以后会经常看到：

```python
DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    num_workers=4,
    drop_last=False
)
```

目前掌握：

| 参数 | 作用 |
|------|------|
| `dataset` | 数据来源 |
| `batch_size` | 每 Batch 样本数量 |
| `shuffle` | 是否打乱 |
| `drop_last` | 是否丢弃最后不完整 Batch |
| `num_workers` | 并行加载数据的 worker 数 |

今天 Mac 学习环境可以先：

```python
num_workers=0
```

最简单，也方便 Debug。

以后数据加载成为瓶颈再调整。

---

## 三十二、Batch Size 越大越好吗？

不是。

例如：

```text
Batch Size = 1
```

优点：

- 显存小
- 更新频繁

缺点：

- 梯度噪声大
- 计算利用率可能低

Batch 很大：

```text
Batch Size = 1024
```

优点：

- 梯度通常更稳定
- 硬件并行效率可能更高

缺点：

- 显存需求大
- 每 Epoch 更新次数减少
- 有时泛化特性不同

所以：

**Batch Size**

也是一个：

**Hyperparameter**

以后训练模型需要实验选择。

---

## 三十三、Batch Size 和 Learning Rate 也有关系

这是先建立意识，Day13 / Day15 会深入。

如果：

Batch Size

发生巨大变化，合适的：

Learning Rate

往往也可能需要重新调整。

所以训练模型不是：

```text
Batch 随便设
LR 随便设
```

而是多个超参数共同作用。

---

## 三十四、量化里 Dataset 会长什么样？

这部分对后面的第二阶段很重要。

例如以后预测：

未来 20 日收益率

一个 Sample 可能是：

某只股票、某一天

Feature：

- PE
- PB
- ROE
- Momentum
- Volatility
- Turnover
- MarketCap

Target：

未来 20 日收益率

那么：

```python
dataset[i]
```

未来可能返回：

```python
(
    feature_tensor,
    future_return
)
```

例如：

```text
X:

[
 PE,
 PB,
 ROE,
 Momentum,
 Volatility
]

y:

0.083
```

也就是未来 20 日：

+8.3%

然后 DataLoader：

```text
股票样本
↓
Batch
↓
模型
↓
Future Return
```

所以今天 Dataset / DataLoader 的知识后面会直接复用。

---

## 三十五、量化里最危险的问题之一：Data Leakage

假设我们要预测：

```text
2026-01-01
↓
未来 20 日收益率
```

模型在 2026-01-01 能使用的 Feature 必须是：

2026-01-01 当时已经能够获得的信息。

不能偷偷使用：

- 2026-01-10 公布的财报
- 2026-01-15 发布的公告
- 未来价格
- 未来成交量
- 未来修正后的数据

否则：

```text
未来信息
↓
进入 Feature
↓
模型训练
↓
回测非常漂亮
↓
实盘完全无法复现
```

这就是：

**Look-Ahead Bias / Data Leakage**

这会是我们第二阶段量化模型开发里的重点。

---

## 三十六、举一个非常典型的错误

假设 DataFrame：

```text
date        close    future_return

01-01       10.0       8%
01-02       10.2       5%
...
```

`future_return` 是：

未来 20 日收益

它只能作为：

Label

绝对不能又出现在：

Feature

里面。

错误：

```python
X = df[
    [
        "pe",
        "pb",
        "roe",
        "future_return"
    ]
]
```

这相当于：

拿答案预测答案。

正确：

```python
X = df[
    [
        "pe",
        "pb",
        "roe",
        "momentum"
    ]
]

y = df[
    "future_return"
]
```

所以未来我们设计量化 Dataset 时必须严格区分：

```text
Feature
=
预测时已经知道的信息

Label
=
预测以后才知道的结果
```

---

## 三十七、金融数据为什么不能简单 Random Split？

普通图片：

猫 / 狗 / 汽车 / 飞机

可以：

```text
80% Train
10% Validation
10% Test
```

随机抽。

但股票数据：

```text
2020
2021
2022
2023
2024
2025
```

具有：

时间顺序

如果随机：

```text
Train：
2020
2022
2025

Test：
2021
2024
```

你实际上用：

2025

的信息训练模型，然后测试：

2021

这不符合真实交易过程。

所以量化通常更合理的是：

```text
Training
2020 ───────── 2023

Validation
2024

Test
2025
```

也就是：

用过去训练，用未来验证。

这也是为什么我们原定第二阶段专门安排：

```text
训练集与测试集
↓
时间序列切分
```

---

## 三十八、那量化训练集内部到底能不能 Shuffle？

这是一个很容易混淆的问题。

答案不是简单：

量化数据绝对不能 shuffle

要分情况。

**第一层：Train / Validation / Test 切分**

这里必须尊重时间：

```text
过去 → Train
后来 → Validation
更后来 → Test
```

不能乱。

**第二层：已经确定的 Train Dataset 内部**

如果每个 Sample 已经严格构造好：

```text
X_t
=
t 时刻可获得的 Feature

y_t
=
t+20 的收益
```

而模型又是普通：

- MLP
- LightGBM
- CatBoost

这种独立样本学习，那么训练集内部是否 Shuffle 是另一个问题，很多情况下可以 Shuffle。

但是如果训练的是：

- LSTM
- Transformer Time Series
- 连续窗口
- Stateful Model

就需要根据样本构造方式更加谨慎。

所以不要形成：

“时间序列 = DataLoader 永远 `shuffle=False`”

这样的机械规则。

真正核心是：

> 任何时候都不能让未来信息泄漏到过去。

---

## 三十九、今天还有一个概念：Dataset ≠ DataFrame

以后量化你会大量使用：

```python
pandas.DataFrame
```

比如：

```text
date | stock | PE | PB | ROE | Momentum | future_return
```

DataFrame 是：

数据存储和处理结构。

而 PyTorch：

Dataset

是：

模型训练的数据访问接口。

所以可能：

```text
CSV / SQL / TuShare
        ↓
     pandas
        ↓
 DataFrame 清洗
        ↓
  特征工程
        ↓
   Dataset
        ↓
  DataLoader
        ↓
     Model
```

这条链以后非常常见。

---

## 四十、Day12 整体训练架构

现在我们已经从 Day11：

```text
全部数据
↓
model(X)
```

升级成：

```text
                 原始数据
                    ↓
                  Dataset
                    ↓
                 DataLoader
                    ↓
          ┌─────────┴─────────┐
          ↓                   ↓
       Batch 1             Batch 2
          ↓                   ↓
       Forward             Forward
          ↓                   ↓
        Loss                Loss
          ↓                   ↓
       Backward            Backward
          ↓                   ↓
        Step                 Step
          └─────────┬─────────┘
                    ↓
               一个 Epoch
                    ↓
                再 Shuffle
                    ↓
               下一个 Epoch
```

这已经非常接近真实深度学习项目的训练结构了。

---

## 四十一、今日作业

### 理论题 1

Dataset 和 DataLoader 分别负责什么？

### 理论题 2

`__len__()` 和 `__getitem__()` 分别有什么作用？

### 理论题 3

什么是 Sample、Batch、Batch Size？

### 理论题 4

什么是 Epoch 和 Step？

假设：

```text
Dataset = 10000
Batch Size = 100
Epoch = 20
```

一共有多少个 Step？

### 理论题 5

`shuffle=True` 有什么作用？

### 理论题 6

`drop_last=True` 是什么意思？

### 理论题 7

为什么实际训练通常使用 Mini-Batch？

### 理论题 8

为什么量化数据不能简单随机切 Train / Test？

### 理论题 9

什么叫 Look-Ahead Bias？

### 理论题 10

量化训练数据是不是永远都必须 `shuffle=False`？

---

## 四十二、作业参考答案

### 1. Dataset 和 DataLoader

Dataset：

定义数据集，以及如何取得单个 Sample。

核心：

```python
len(dataset)

dataset[index]
```

DataLoader：

从 Dataset 中获取 Sample，并组织成 Batch 供训练循环使用。

还可以负责：

- Batch
- Shuffle
- drop_last
- 并行加载

可以记：

```text
Dataset
=
数据是什么

DataLoader
=
数据怎么一批一批送给模型
```

### 2. `__len__` 和 `__getitem__`

`__len__()`

返回：

数据集有多少 Sample

例如：

```python
len(dataset)
```

返回：

```text
10000
```

而：

```python
__getitem__(100)
```

负责返回：

第 100 个 Sample

例如：

```python
(
    token_ids,
    label
)
```

### 3. Sample / Batch / Batch Size

Sample：

单个训练样本。

例如：

```text
("公司利润增长", 1)
```

Batch：

一次送进模型的一组 Sample。

Batch Size：

一个 Batch 包含多少 Sample。

例如：

```text
Batch Size = 32
```

意味着：

每次训练 32 条数据

### 4. Epoch / Step

假设：

```text
Dataset = 10000

Batch Size = 100
```

每个 Epoch：

```text
10000 / 100
=
100 Step
```

训练：

20 Epoch

所以：

```text
100 × 20
=
2000 Step
```

即：

```python
optimizer.step()
```

大约执行：

2000 次。

这里假设数据能整除 Batch Size，而且每个 Batch 更新一次参数。

### 5. `shuffle=True`

表示：

每个 Epoch 重新打乱 Sample 的取样顺序。

普通独立样本训练中，这通常可以减少固定数据顺序对优化过程的影响。

### 6. `drop_last=True`

假设：

```text
Dataset = 105

Batch = 20
```

那么：

```text
20
20
20
20
20
5
```

最后一个 Batch 只有 5 条。

如果：

```python
drop_last=True
```

最后这：

5 条

不会参与这一轮训练。

### 7. 为什么使用 Mini-Batch？

主要因为：

1. 全量数据可能无法放进内存 / GPU
2. 可以利用矩阵 / GPU 并行
3. 比单样本训练计算效率高
4. 梯度又不像全量 Batch 那样每 Epoch 只更新很少次数
5. 是现代深度学习训练的标准方式之一

### 8. 为什么量化不能简单随机切？

因为金融数据具有时间关系。

真实交易只能：

```text
过去
↓
预测未来
```

如果随机切分：

```text
未来数据进入训练集
↓
过去数据进入测试集
```

评估过程可能失去真实交易意义，并造成各种信息泄漏风险。

所以通常采用：

```text
过去 → Train
↓
后来 → Validation
↓
未来 → Test
```

### 9. Look-Ahead Bias

中文通常叫：

前视偏差 / 未来函数问题。

本质：

在预测某个历史时点时，使用了当时实际上还不知道的未来信息。

例如：

用未来 20 日收益率作为今天的 Feature

就是极端的数据泄漏。

回测可能非常漂亮，但实盘无法实现。

### 10. 量化是不是永远 `shuffle=False`？

不是。

必须首先保证：

Train / Validation / Test

按时间正确切分，并确保每个 Sample 的 Feature 不包含未来信息。

之后训练集内部是否 Shuffle，要根据：

- 模型类型
- 样本构造方式
- 是否需要保持序列状态

决定。

普通独立截面样本的 MLP 等模型，训练集内部可以存在合理的 Shuffle。

---

## 四十三、今日编程作业

今天建议做三个小实验。

### 实验 1：修改 Batch Size

分别改：

```python
BATCH_SIZE = 1
BATCH_SIZE = 4
BATCH_SIZE = 8
BATCH_SIZE = 16
```

观察：

```python
len(train_loader)
```

以及：

- 每个 Epoch 有多少 Step
- Loss 下降速度

注意这里先观察，不急着得出“哪个最好”的结论。

### 实验 2：关闭 Shuffle

改：

```python
shuffle=False
```

运行几次。

然后：

```python
shuffle=True
```

再次运行。

由于我们的 Dataset 很小，而且：

```text
前 8 条全是 Positive
后 8 条全是 Negative
```

这个实验特别适合观察 Shuffle 对 Batch 构成的影响。

你甚至可以打印：

```python
print(batch_y)
```

看看。

`shuffle=False` 时很可能出现：

```text
Batch 0:
[1, 1, 1, 1]

Batch 1:
[1, 1, 1, 1]

Batch 2:
[0, 0, 0, 0]

Batch 3:
[0, 0, 0, 0]
```

而 Shuffle 后：

```text
[1, 0, 1, 0]
[0, 1, 1, 0]
...
```

更混合。

### 实验 3：自己写一个量化 Dataset 雏形

先不用真实 TuShare 数据。

创建：

```python
class QuantDataset(Dataset):

    def __init__(
        self,
        X,
        y
    ):

        self.X = torch.tensor(
            X,
            dtype=torch.float32
        )

        self.y = torch.tensor(
            y,
            dtype=torch.float32
        )


    def __len__(self):

        return len(
            self.X
        )


    def __getitem__(
        self,
        index
    ):

        return (
            self.X[index],
            self.y[index]
        )
```

模拟：

```python
X = [

    # PE, PB, ROE, Momentum

    [10, 1.2, 0.18, 0.12],
    [20, 3.0, 0.08, -0.05],
    [15, 2.1, 0.15, 0.08],
    [30, 5.0, 0.05, -0.10],
]


y = [

    # Future 20-Day Return

    0.10,
    -0.04,
    0.07,
    -0.08
]
```

然后：

```python
dataset = QuantDataset(
    X,
    y
)


loader = DataLoader(

    dataset,

    batch_size=2,

    shuffle=True
)


for batch_x, batch_y in loader:

    print(
        "Features:"
    )

    print(
        batch_x
    )

    print(
        "Future Return:"
    )

    print(
        batch_y
    )
```

现在先不要训练。

只是观察：

```text
PE / PB / ROE / Momentum
        ↓
Dataset
        ↓
DataLoader
        ↓
Batch
        ↓
Future Return Label
```

这其实已经提前搭出了我们第二阶段：

机器学习量化选股模型

的数据入口。

---

## 四十四、Day11 与 Day12 的核心区别

这是今天最后必须吃透的。

### Day11

学习：

模型到底怎么训练？

```text
Forward
↓
Loss
↓
Backward
↓
Update
```

### Day12

学习：

大量训练数据怎么有组织地送给模型？

```text
Raw Data
↓
Dataset
↓
DataLoader
↓
Batch
↓
Training Loop
```

合起来：

```text
                     Dataset
                        ↓
                    DataLoader
                        ↓
                      Batch
                        ↓
                      Model
                        ↓
                     Logits
                        ↓
                      Loss
                        ↓
                    Backward
                        ↓
                     Update
                        ↓
                  Next Batch
                        ↓
                       ...
                        ↓
                    One Epoch
```

这就是一个真正的 PyTorch 训练管线雏形。

---

## Day 12 最重要的一句话

> Dataset 定义“一个样本是什么”，DataLoader 定义“怎样把样本一批一批送进训练循环”。

从 Day10～Day12，我们已经连续补齐：

**Day10**

模型怎么知道自己错了？

→ Loss

**Day11**

模型怎么根据错误修改自己？

→ Backward + Optimizer

**Day12**

大量数据怎么送进模型？

→ Dataset + DataLoader

Day12 到这里完整结束。

---

## 预告：Day 13

下一课按照正式课程进入：

**Day 13：SGD、Momentum、Adam、AdamW——Optimizer 到底是怎么根据 Gradient 修改模型参数的。**

到时候我们不只是讲公式，而会让同一个金融情感分类模型分别使用 SGD、Momentum、Adam、AdamW 训练，把 4 条 Loss Curve 放在一起比较。这样你会真正理解为什么前面一直使用 Adam，以及以后训练 MiniGPT 为什么更常看到 AdamW。

