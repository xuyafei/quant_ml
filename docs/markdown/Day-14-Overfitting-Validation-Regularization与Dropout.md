# Day 14：Overfitting、Validation、Regularization 与 Dropout

Day10～13，我们一直在努力做一件事：

让 Training Loss 不断下降

于是很容易产生一个直觉：

> Training Loss 越低，模型就越好。

这是错的。

今天是机器学习中非常重要的一课：

> 模型的真正目标不是把训练数据背下来，而是对没有见过的数据仍然有效。

今天我们要系统学习：

- Underfitting
- Overfitting
- Generalization
- Train / Validation / Test
- Dropout
- Weight Decay
- Early Stopping

而且我们会故意把 Day11 的金融情感模型训练到过拟合，再尝试解决它。

---

## 一、先看一个极端例子

假设我们只有 10 条金融新闻：

```text
公司净利润增长       → 正面
公司获得重大订单     → 正面
营业收入创新高       → 正面

公司出现巨额亏损     → 负面
净利润大幅下降       → 负面
……
```

训练 10000 Epoch。

最后：

```text
Training Accuracy = 100%
Training Loss = 0.000001
```

是不是很强？

不一定。

给它一句没见过的：

```text
受市场需求疲软影响，公司盈利能力承压
```

它可能完全判断错。

为什么？

因为它可能只是：

把 10 条训练数据背下来了

而没有学到真正能够泛化的：

```text
增长 / 改善 / 盈利
↓
正面倾向

亏损 / 下滑 / 恶化
↓
负面倾向
```

---

## 二、什么是 Overfitting？

Overfitting：

过拟合

指：

模型非常适应训练数据，但对新数据表现不好。

典型：

```text
Training

Loss ↓↓↓↓↓
Accuracy ↑↑↑↑↑


Validation

Loss 先下降
然后上升

Accuracy 不再提高
甚至下降
```

---

## 三、什么是 Underfitting？

反过来：

Underfitting

欠拟合。

例如模型太简单：

```text
Training Accuracy = 55%
Validation Accuracy = 53%
```

说明：

连训练数据中的规律都没有学好。

所以：

```text
Underfitting
=
没学会


Good Fit
=
学到了可泛化规律


Overfitting
=
背题
```

---

## 四、用学生考试理解最直观

假设训练集就是：

练习题

测试集：

真正考试

学生 A：

```text
把练习题答案全部背下来

练习题：
100分

换一道题：
40分
```

这就是：

Overfitting

学生 B：

```text
理解了知识点

练习题：
90分

新题：
88分
```

这才是：

Generalization

---

## 五、什么是 Generalization？

Generalization：

泛化能力

指：

模型面对训练阶段没有见过的新数据，仍然能够表现良好。

所以机器学习真正追求：

```text
不是：

Train Performance 最大


而是：

Unseen Data Performance 好
```

这也是为什么必须划分数据集。

---

## 六、Train / Validation / Test

一个完整机器学习项目通常：

```text
Dataset
│
├── Training Set
│
├── Validation Set
│
└── Test Set
```

三个集合职责不同。

### Training Set

用于：

```text
Forward
↓
Loss
↓
Backward
↓
Optimizer
```

也就是说：

真正修改模型参数。

### Validation Set

用于：

训练过程中检查模型表现

但：

不能 backward

不能 optimizer.step

例如：

```python
model.eval()

with torch.no_grad():
    validation_logits = model(validation_x)
```

Validation 用来决定：

- 模型有没有过拟合？
- 训练多少 Epoch？
- 哪个 Learning Rate 更好？
- Dropout 设多少？
- 选哪个模型 Checkpoint？

### Test Set

Test 更严格：

最后才使用。

它用于：

最终评估模型泛化能力

原则上不应该：

```text
看 Test 结果
↓
调整模型
↓
再看 Test
↓
再调整
```

否则 Test 也被你间接“训练”了。

---

## 七、为什么需要 Validation？

假设：

```text
Epoch 1

Train Loss = 0.8
Val Loss   = 0.9
```

继续：

```text
Epoch 20

Train Loss = 0.3
Val Loss   = 0.4
```

很好。

继续：

```text
Epoch 50

Train Loss = 0.1
Val Loss   = 0.25
```

还不错。

继续：

```text
Epoch 100

Train Loss = 0.01
Val Loss   = 0.60
```

发生了什么？

模型：

```text
训练集
越来越好

验证集
越来越差
```

这就是非常典型的：

Overfitting

---

## 八、经典过拟合曲线

你以后训练模型看到这种图，就应该马上警觉：

```text
Loss
│
│\
│ \       Validation
│  \     /￣￣￣￣￣￣
│   \___/
│
│    \
│     \
│      \____________ Training
│
└──────────────────── Epoch
         ↑
      最佳位置
```

Validation Loss：

```text
先下降
↓
达到最低点
↓
开始上升
```

最低点附近往往是比较合适的模型状态。

---

## 九、今天第一个重要实践：划分训练集和验证集

我们的数据仍然很小，所以这里只用于教学。

```python
train_samples = [

    ("公司业绩大幅增长", 1),
    ("净利润同比增长", 1),
    ("公司获得重大订单", 1),
    ("营业收入创新高", 1),
    ("主营业务持续增长", 1),
    ("公司盈利能力明显改善", 1),

    ("公司业绩大幅下降", 0),
    ("净利润同比下滑", 0),
    ("公司出现重大亏损", 0),
    ("营业收入明显下降", 0),
    ("主营业务持续恶化", 0),
    ("公司盈利能力明显下降", 0),
]
```

Validation：

```python
val_samples = [

    ("公司利润快速提升", 1),
    ("公司经营情况明显改善", 1),

    ("公司利润严重下滑", 0),
    ("公司经营情况持续恶化", 0),
]
```

注意：

Validation 文本：

没有直接出现在 Training Set

这样才能观察：

模型能不能处理新文本？

---

## 十、但是这里有个 Tokenizer 问题

Vocabulary 应该用什么数据建立？

正确思路：

只能用 Training Data 建立词表。

不能：

```text
Train
+
Validation
+
Test

一起建立 Vocabulary
```

否则严格意义上：

Validation / Test 信息

已经进入训练流程。

虽然今天只是字符 Vocabulary，影响很小，但我们从现在开始养成正确习惯。

---

## 十一、为什么这也算 Data Leakage？

假设 Test Set 出现一个特殊词：

暴雷

如果你提前用：

Train + Test

建立 Vocabulary，那么模型至少提前知道：

“暴”

“雷”

存在。

在更复杂的：

- 标准化
- 特征选择
- PCA
- 统计量

里，泄漏会更严重。

所以原则：

```text
所有需要“从数据中学习”的预处理
↓
只在 Training Set Fit
然后：
Validation / Test
↓
只 Transform
```

这个原则以后做量化特别重要。

---

## 十二、如何评估 Validation Loss？

训练：

```python
model.train()
```

Validation：

```python
model.eval()

with torch.no_grad():

    val_logits = model(
        val_x
    )

    val_loss = criterion(
        val_logits,
        val_y
    )
```

注意 Validation：

```text
没有：

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

因为：

> Validation 只能“考试”，不能“学习答案”。

---

## 十三、解决 Overfitting 的方法

过拟合不是只有一种解决办法。

常见：

- 更多训练数据
- Data Augmentation
- 降低模型复杂度
- Dropout
- Weight Decay
- Early Stopping
- 减少训练 Epoch
- 更合理的特征
- 更合理的模型

今天重点讲三个：

- Dropout
- Weight Decay
- Early Stopping

---

## 十四、Dropout 是什么？

假设隐藏层：

```text
● ● ● ● ● ● ● ●
```

训练时随机关闭一部分：

```text
● × ● ● × ● × ●
```

下一次：

```text
× ● ● × ● ● ● ×
```

这就是：

Dropout

---

## 十五、为什么随机关神经元反而可能更好？

如果没有 Dropout：

```text
Neuron A
高度依赖
Neuron B
```

模型可能形成：

非常脆弱的固定组合

Dropout 不断随机关闭部分神经元，迫使网络：

不能过度依赖某几个特征或神经元。

于是模型需要学习：

更分散

更稳健

的表示。

这有助于改善泛化。

---

## 十六、PyTorch Dropout

非常简单：

```python
self.dropout = nn.Dropout(
    p=0.5
)
```

Forward：

```python
x = self.dropout(
    x
)
```

这里：

```python
p = 0.5
```

表示训练时：

每个元素有 50% 概率被置零。

实际 Transformer 常见的 dropout 数值往往没有这么大，比如：

```text
0.1
```

具体取决于模型和训练设置。

---

## 十七、Dropout 为什么需要 train() / eval()？

Day11 我特意埋了这个伏笔。

训练：

```python
model.train()
```

Dropout：

开启

每次随机丢弃。

推理：

```python
model.eval()
```

Dropout：

关闭

使用完整网络。

所以：

```python
model.eval()
```

绝对不是一句“形式代码”。

它会真正改变模型行为。

---

## 十八、做一个 Dropout 实验

创建：

`day14_dropout_basic.py`

```python
import torch
import torch.nn as nn


torch.manual_seed(42)


dropout = nn.Dropout(
    p=0.5
)


x = torch.ones(
    10
)


# ==========================
# Training
# ==========================

dropout.train()


print(
    "Training:"
)


for _ in range(3):

    print(
        dropout(x)
    )


# ==========================
# Evaluation
# ==========================

dropout.eval()


print(
    "\nEvaluation:"
)


for _ in range(3):

    print(
        dropout(x)
    )
```

你会发现训练阶段每次结果可能不同。

而 Evaluation：

全部保留

---

## 十九、为什么训练时剩下的值可能变成 2？

如果：

```python
p = 0.5
```

一半元素被丢掉。

为了保持期望值大致不变，PyTorch 训练时会对保留下来的值进行缩放。

所以：

```text
1
```

可能变成：

```text
2
```

这是：

**Inverted Dropout**

因此不要看到：

```text
tensor([0., 2., 0., 2. ...])
```

就以为代码错了。

---

## 二十、Weight Decay 再深入一点

Day13 AdamW 已经讲过：

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0.01
)
```

今天从正则化角度再理解。

我们希望：

模型不要为了拟合训练集

把参数推得过于极端

Weight Decay 会倾向于：

把参数往较小值拉

可以理解为：

给模型复杂度增加一定成本。

于是模型不那么容易为了记住几个训练样本而产生极端权重。

---

## 二十一、Early Stopping

这个思想非常直观。

假设：

```text
Epoch 20
Val Loss = 0.42

Epoch 30
Val Loss = 0.31

Epoch 40
Val Loss = 0.25  ← 最好

Epoch 50
Val Loss = 0.29

Epoch 60
Val Loss = 0.37

Epoch 70
Val Loss = 0.46
```

为什么还训练到 100？

应该：

```text
Validation 不再改善
↓
停止训练
```

这就是：

**Early Stopping**

---

## 二十二、什么是 Patience？

Validation 不可能每轮都严格下降。

可能：

```text
0.30
0.29
0.31
0.28
0.30
0.27
```

所以不能：

```text
一轮没下降
→
立刻停止
```

可以设置：

```python
patience = 10
```

意思：

连续 10 个 Epoch 没有出现更好的 Validation Loss，再停止。

---

## 二十三、Early Stopping 基本代码

```python
best_val_loss = float(
    "inf"
)

patience = 10

bad_epochs = 0


for epoch in range(
    EPOCHS
):

    # ==========================
    # Training
    # ==========================

    model.train()

    ...


    # ==========================
    # Validation
    # ==========================

    model.eval()

    with torch.no_grad():

        val_loss = ...


    # ==========================
    # Early Stopping
    # ==========================

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        bad_epochs = 0

    else:

        bad_epochs += 1


    if bad_epochs >= patience:

        print(
            "Early stopping"
        )

        break
```

但真正工程上还应该：

保存最佳模型

而不是只停止。

---

## 二十四、保存最佳模型

例如：

```python
if val_loss < best_val_loss:

    best_val_loss = val_loss

    torch.save(
        model.state_dict(),
        "best_model.pt"
    )
```

训练结束：

```python
model.load_state_dict(
    torch.load(
        "best_model.pt",
        weights_only=True
    )
)
```

这样最后使用的是：

Validation 表现最好

的模型，而不是：

最后一个 Epoch

的模型。

这就是：

**Model Checkpoint**

以后 MiniGPT 训练也会使用。

---

## 二十五、今天核心实践：故意制造 Overfitting

这次我们把模型稍微加大：

```text
Embedding
↓
Linear
↓
ReLU
↓
Dropout
↓
Linear
```

模型：

```python
class SentimentModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embed_dim=64,
        hidden_dim=128,
        dropout=0.0
    ):

        super().__init__()


        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=0
        )


        self.fc1 = nn.Linear(
            embed_dim,
            hidden_dim
        )


        self.dropout = nn.Dropout(
            dropout
        )


        self.fc2 = nn.Linear(
            hidden_dim,
            2
        )


    def forward(self, x):

        embeddings = self.embedding(
            x
        )


        mask = (
            x != 0
        ).unsqueeze(-1)


        embeddings = (
            embeddings
            *
            mask
        )


        summed = embeddings.sum(
            dim=1
        )


        lengths = mask.sum(
            dim=1
        ).clamp(
            min=1
        )


        pooled = (
            summed
            /
            lengths
        )


        x = self.fc1(
            pooled
        )


        x = F.relu(
            x
        )


        x = self.dropout(
            x
        )


        logits = self.fc2(
            x
        )


        return logits
```

现在我们可以：

```python
dropout = 0.0
```

和：

```python
dropout = 0.5
```

分别训练。

比较：

```text
Train Loss
Validation Loss
```

---

## 二十六、完整 Overfitting 实验的核心训练逻辑

今天完整代码比较长，所以先把最关键训练结构讲透：

```python
train_loss_history = []

val_loss_history = []


for epoch in range(EPOCHS):


    # ========================================================
    # TRAIN
    # ========================================================

    model.train()


    train_loss = 0.0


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


        train_loss += (
            loss.item()
            *
            batch_x.size(0)
        )


    train_loss /= len(
        train_dataset
    )


    # ========================================================
    # VALIDATION
    # ========================================================

    model.eval()


    val_loss = 0.0


    with torch.no_grad():


        for batch_x, batch_y in val_loader:


            logits = model(
                batch_x
            )


            loss = criterion(
                logits,
                batch_y
            )


            val_loss += (
                loss.item()
                *
                batch_x.size(0)
            )


    val_loss /= len(
        val_dataset
    )


    # ========================================================
    # 保存曲线
    # ========================================================

    train_loss_history.append(
        train_loss
    )

    val_loss_history.append(
        val_loss
    )


    # ========================================================
    # 输出状态
    # ========================================================

    if epoch % 10 == 0:

        print(
            f"Epoch={epoch:3d} "
            f"Train Loss={train_loss:.6f} "
            f"Val Loss={val_loss:.6f}"
        )
```

训练结束后：

```python
plt.plot(
    train_loss_history,
    label="Train Loss"
)

plt.plot(
    val_loss_history,
    label="Validation Loss"
)

plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Loss"
)

plt.legend()

plt.show()
```

真正要观察：

```text
Train Loss
持续下降

Validation Loss
先下降
↓
达到最低点
↓
可能重新上升
```

这就是过拟合最经典的信号之一。

## 二十七、今天完整核心程序

为了避免你自己拼代码，这次直接给你一个完整可独立运行版本。

文件：

`day14_overfitting.py`

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt

import copy


# ============================================================
# 1. 固定随机种子
# ============================================================

torch.manual_seed(42)


# ============================================================
# 2. Training Data
# ============================================================
#
# 0 = Negative
# 1 = Positive
#
# 注意：
#
# 今天故意使用很小的数据集，
# 方便观察 Overfitting。
# ============================================================

train_samples = [

    # Positive

    ("公司业绩大幅增长", 1),
    ("净利润同比增长", 1),
    ("公司获得重大订单", 1),
    ("营业收入创新高", 1),
    ("主营业务持续增长", 1),
    ("公司盈利能力明显改善", 1),

    # Negative

    ("公司业绩大幅下降", 0),
    ("净利润同比下滑", 0),
    ("公司出现重大亏损", 0),
    ("营业收入明显下降", 0),
    ("主营业务持续恶化", 0),
    ("公司盈利能力明显下降", 0),
]


# ============================================================
# 3. Validation Data
# ============================================================
#
# 这些句子不参与训练。
#
# 它们只用于观察模型对新数据的表现。
# ============================================================

val_samples = [

    ("公司利润快速提升", 1),

    ("公司经营情况明显改善", 1),

    ("公司利润严重下滑", 0),

    ("公司经营情况持续恶化", 0),
]


# ============================================================
# 4. Vocabulary
#
# 非常重要：
#
# Vocabulary 只根据 Training Set 建立。
#
# 不使用 Validation Data。
# ============================================================

PAD_TOKEN = "<PAD>"

UNK_TOKEN = "<UNK>"


vocab = {

    PAD_TOKEN: 0,

    UNK_TOKEN: 1
}


for text, label in train_samples:

    for char in text:

        if char not in vocab:

            vocab[char] = len(vocab)


print(
    "Vocabulary Size:",
    len(vocab)
)


# ============================================================
# 5. Maximum Sequence Length
# ============================================================

MAX_LEN = 16


# ============================================================
# 6. Encode
# ============================================================

def encode(text):

    ids = []


    # --------------------------------------------------------
    # Character -> Token ID
    # --------------------------------------------------------

    for char in text:

        token_id = vocab.get(

            char,

            vocab[UNK_TOKEN]
        )

        ids.append(
            token_id
        )


    # --------------------------------------------------------
    # Truncation
    # --------------------------------------------------------

    ids = ids[:MAX_LEN]


    # --------------------------------------------------------
    # Padding
    # --------------------------------------------------------

    while len(ids) < MAX_LEN:

        ids.append(
            vocab[PAD_TOKEN]
        )


    return ids


# ============================================================
# 7. Dataset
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

        text, label = (
            self.samples[index]
        )


        token_ids = torch.tensor(

            encode(text),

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
# 8. Dataset
# ============================================================

train_dataset = SentimentDataset(
    train_samples
)


val_dataset = SentimentDataset(
    val_samples
)


# ============================================================
# 9. DataLoader
# ============================================================

train_loader = DataLoader(

    train_dataset,

    batch_size=4,

    shuffle=True
)


val_loader = DataLoader(

    val_dataset,

    batch_size=4,

    shuffle=False
)


# ============================================================
# 10. Model
# ============================================================

class SentimentModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embed_dim=64,
        hidden_dim=128,
        dropout=0.0
    ):

        super().__init__()


        # ----------------------------------------------------
        # Embedding
        # ----------------------------------------------------

        self.embedding = nn.Embedding(

            vocab_size,

            embed_dim,

            padding_idx=0
        )


        # ----------------------------------------------------
        # Hidden Layer
        # ----------------------------------------------------

        self.fc1 = nn.Linear(

            embed_dim,

            hidden_dim
        )


        # ----------------------------------------------------
        # Dropout
        # ----------------------------------------------------

        self.dropout = nn.Dropout(
            dropout
        )


        # ----------------------------------------------------
        # Classifier
        # ----------------------------------------------------

        self.fc2 = nn.Linear(

            hidden_dim,

            2
        )


    def forward(self, x):


        # ====================================================
        # Embedding
        # ====================================================

        embeddings = self.embedding(
            x
        )

        # [B, T, C]


        # ====================================================
        # PAD Mask
        # ====================================================

        mask = (
            x != 0
        ).unsqueeze(-1)


        # ====================================================
        # Remove PAD
        # ====================================================

        embeddings = (
            embeddings
            *
            mask
        )


        # ====================================================
        # Mean Pooling
        # ====================================================

        summed = embeddings.sum(
            dim=1
        )


        lengths = mask.sum(
            dim=1
        ).clamp(
            min=1
        )


        pooled = (
            summed
            /
            lengths
        )


        # ====================================================
        # Hidden Layer
        # ====================================================

        x = self.fc1(
            pooled
        )


        x = F.relu(
            x
        )


        # ====================================================
        # Dropout
        # ====================================================

        x = self.dropout(
            x
        )


        # ====================================================
        # Classification
        # ====================================================

        logits = self.fc2(
            x
        )


        return logits


# ============================================================
# 11. Training Function
# ============================================================

def train_model(
    dropout=0.0,
    weight_decay=0.0,
    epochs=200,
    patience=20
):


    # --------------------------------------------------------
    # 保证不同实验尽量使用相同初始化
    # --------------------------------------------------------

    torch.manual_seed(42)


    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = SentimentModel(

        vocab_size=len(vocab),

        embed_dim=64,

        hidden_dim=128,

        dropout=dropout
    )


    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    criterion = (
        nn.CrossEntropyLoss()
    )


    # --------------------------------------------------------
    # AdamW
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=0.01,

        weight_decay=weight_decay
    )


    # --------------------------------------------------------
    # History
    # --------------------------------------------------------

    train_loss_history = []

    val_loss_history = []


    # --------------------------------------------------------
    # Early Stopping
    # --------------------------------------------------------

    best_val_loss = float(
        "inf"
    )


    best_model_state = None


    bad_epochs = 0


    # ========================================================
    # Training
    # ========================================================

    for epoch in range(
        epochs
    ):


        # ====================================================
        # TRAIN
        # ====================================================

        model.train()


        train_loss_sum = 0.0

        train_sample_count = 0


        for batch_x, batch_y in train_loader:


            # -----------------------------------------------
            # Clear Gradient
            # -----------------------------------------------

            optimizer.zero_grad()


            # -----------------------------------------------
            # Forward
            # -----------------------------------------------

            logits = model(
                batch_x
            )


            # -----------------------------------------------
            # Loss
            # -----------------------------------------------

            loss = criterion(
                logits,
                batch_y
            )


            # -----------------------------------------------
            # Backward
            # -----------------------------------------------

            loss.backward()


            # -----------------------------------------------
            # Update
            # -----------------------------------------------

            optimizer.step()


            # -----------------------------------------------
            # Statistics
            # -----------------------------------------------

            batch_size = (
                batch_x.size(0)
            )


            train_loss_sum += (
                loss.item()
                *
                batch_size
            )


            train_sample_count += (
                batch_size
            )


        train_loss = (

            train_loss_sum
            /
            train_sample_count
        )


        # ====================================================
        # VALIDATION
        # ====================================================

        model.eval()


        val_loss_sum = 0.0

        val_sample_count = 0


        with torch.no_grad():


            for batch_x, batch_y in val_loader:


                logits = model(
                    batch_x
                )


                loss = criterion(
                    logits,
                    batch_y
                )


                batch_size = (
                    batch_x.size(0)
                )


                val_loss_sum += (
                    loss.item()
                    *
                    batch_size
                )


                val_sample_count += (
                    batch_size
                )


        val_loss = (

            val_loss_sum
            /
            val_sample_count
        )


        # ====================================================
        # History
        # ====================================================

        train_loss_history.append(
            train_loss
        )


        val_loss_history.append(
            val_loss
        )


        # ====================================================
        # Early Stopping + 保存最佳模型
        # ====================================================

        if val_loss < best_val_loss:


            best_val_loss = val_loss


            # 深拷贝当前最优参数
            best_model_state = copy.deepcopy(
                model.state_dict()
            )


            bad_epochs = 0


        else:

            bad_epochs += 1


        # ====================================================
        # Print
        # ====================================================

        if epoch % 10 == 0:

            print(

                f"Epoch={epoch:3d} "

                f"Train={train_loss:.6f} "

                f"Val={val_loss:.6f}"
            )


        # ====================================================
        # Early Stop
        # ====================================================

        if bad_epochs >= patience:

            print(
                f"Early stopping at "
                f"epoch {epoch}"
            )

            break


    # ========================================================
    # 恢复 Validation 最好的模型
    # ========================================================

    if best_model_state is not None:

        model.load_state_dict(
            best_model_state
        )


    return (

        model,

        train_loss_history,

        val_loss_history,

        best_val_loss
    )


# ============================================================
# 12. 实验 A：
#
# 不使用 Dropout
# 不使用 Weight Decay
# ============================================================

print(
    "\n=============================="
)

print(
    "Experiment A: No Regularization"
)

print(
    "==============================\n"
)


model_a, train_a, val_a, best_a = train_model(

    dropout=0.0,

    weight_decay=0.0
)


# ============================================================
# 13. 实验 B：
#
# Dropout + Weight Decay
# ============================================================

print(
    "\n=============================="
)

print(
    "Experiment B: Regularization"
)

print(
    "==============================\n"
)


model_b, train_b, val_b, best_b = train_model(

    dropout=0.5,

    weight_decay=0.01
)


# ============================================================
# 14. 输出最佳 Validation Loss
# ============================================================

print(
    "\nBest Validation Loss:"
)


print(
    f"No Regularization: "
    f"{best_a:.6f}"
)


print(
    f"Regularization   : "
    f"{best_b:.6f}"
)


# ============================================================
# 15. Plot Experiment A
# ============================================================

plt.figure(
    figsize=(9, 5)
)


plt.plot(
    train_a,
    label="Train Loss"
)


plt.plot(
    val_a,
    label="Validation Loss"
)


plt.xlabel(
    "Epoch"
)


plt.ylabel(
    "Loss"
)


plt.title(
    "Without Regularization"
)


plt.legend()


plt.grid(
    True,
    alpha=0.3
)


plt.tight_layout()


plt.show()


# ============================================================
# 16. Plot Experiment B
# ============================================================

plt.figure(
    figsize=(9, 5)
)


plt.plot(
    train_b,
    label="Train Loss"
)


plt.plot(
    val_b,
    label="Validation Loss"
)


plt.xlabel(
    "Epoch"
)


plt.ylabel(
    "Loss"
)


plt.title(
    "Dropout + Weight Decay"
)


plt.legend()


plt.grid(
    True,
    alpha=0.3
)


plt.tight_layout()


plt.show()


# ============================================================
# 17. Prediction
# ============================================================

def predict(
    model,
    text
):


    model.eval()


    input_tensor = torch.tensor(

        [
            encode(text)
        ],

        dtype=torch.long
    )


    with torch.no_grad():


        logits = model(
            input_tensor
        )


        probabilities = F.softmax(

            logits,

            dim=-1
        )


        prediction = torch.argmax(

            probabilities,

            dim=-1

        ).item()


    label = (

        "正面"

        if prediction == 1

        else "负面"
    )


    return (

        label,

        probabilities[0][0].item(),

        probabilities[0][1].item()
    )


# ============================================================
# 18. Test
# ============================================================

test_texts = [

    "公司利润明显增长",

    "公司盈利水平改善",

    "公司出现严重亏损",

    "公司经营情况恶化"
]


print(
    "\nRegularized Model Test:\n"
)


for text in test_texts:


    (
        label,
        negative_prob,
        positive_prob

    ) = predict(
        model_b,
        text
    )


    print(
        f"文本：{text}"
    )


    print(
        f"预测：{label}"
    )


    print(
        f"负面：{negative_prob:.2%}"
    )


    print(
        f"正面：{positive_prob:.2%}"
    )


    print(
        "-" * 40
    )
```

### 运行这个实验应该看什么？

运行：

```bash
python day14_overfitting.py
```

不要只看：

最终预测对不对

今天最重要的是看：

两条 Loss Curve

第一组：

```text
No Regularization
```

第二组：

```text
Dropout + Weight Decay
```

理想情况下，你希望观察到一些泛化差异。

但这里必须说明：

数据只有 16 条左右，所以曲线可能非常不稳定，不保证每次都出现教科书式的完美过拟合曲线。

这是正常的。

我们的目的不是伪造一张漂亮曲线，而是学会：

- 怎么检测 Overfitting
- 怎么做 Validation
- 怎么加 Regularization
- 怎么保存最佳模型
- 怎么 Early Stop

## 二十八、为什么加 Dropout 后 Training Loss 反而可能更高？

这是非常重要的问题。

例如：

```text
不加 Dropout
Train Loss = 0.001

加 Dropout
Train Loss = 0.08
```

是不是 Dropout 让模型变差了？

不一定。

Dropout 本来就在：

故意增加训练难度。

因为每次 Forward：

一部分神经元随机关闭

所以 Training Loss 可能更高。

但我们真正关心：

```text
Validation Loss
Test Performance
```

如果：

```text
Train Loss ↑

但

Validation Loss ↓
```

反而可能说明泛化改善了。

所以：

> 不要把 Training Loss 当成最终目标。

---

## 二十九、一个极其重要的模型开发思维

以后看到：

```text
Model A

Train Accuracy = 100%
Validation Accuracy = 75%
```

和：

```text
Model B

Train Accuracy = 93%
Validation Accuracy = 88%
```

不能说：

```text
A 训练准确率 100%
所以 A 更好
```

如果目标是处理新数据，B 很可能更值得选择。

因为：

训练集

只是学习材料。

真正关心的是：

Unseen Data

---

## 三十、Bias–Variance 的初步认识

今天顺便建立一个重要概念。

Underfitting

通常：

**High Bias**

模型过于简单：

```text
Train 差
Validation 也差
```

Overfitting

通常表现为：

**High Variance**

模型对训练数据变化非常敏感：

```text
Train 非常好
Validation 明显差
```

理想状态：

```text
Bias 不要太高
Variance 也不要太高
```

这叫：

**Bias–Variance Tradeoff**

今天先建立概念，以后机器学习阶段还会再次遇到。

---

## 三十一、为什么量化里的 Overfitting 更危险？

量化研究特别容易过拟合。

假设你测试了：

- PE
- PB
- ROE
- Momentum
- RSI
- MACD
- 换手率
- 波动率
- 成交量
- ...

然后不断修改：

- 因子
- 参数
- 股票池
- 调仓周期
- 止损
- Top-K
- 交易费用

直到历史回测：

```text
年化收益 50%
Sharpe 3.0
最大回撤 8%
```

看起来非常漂亮。

但问题是：

你可能不是发现了市场规律，而是在不断“做题”，最后把历史数据拟合出来了。

这本质上和：

```text
训练集 Accuracy = 100%
```

完全一样。

---

## 三十二、量化里的 Train / Validation / Test

以后我们不会：

```text
2018～2025
全部拿来开发策略
```

然后还用同一段数据证明策略有效。

更合理的是：

```text
2018 ───────── 2022
       Train

2023 ──────── 2024
     Validation

2025
 Test / Out-of-Sample
```

例如：

**Train**

用来：

- 训练模型
- 选择初始因子
- 学习参数

**Validation**

用来：

- 调超参数
- 选择模型
- 决定 Top-K
- 选择正则化

**Test / Out-of-Sample**

最后才看：

- IC
- RankIC
- Sharpe
- Max Drawdown
- Turnover
- Return

这就是量化里的：

**Out-of-Sample Test**

---

## 三十三、为什么量化特别容易“把 Test Set 也训练了”？

假设你第一次测试：

```text
2025年收益：5%
```

你觉得不好。

于是：

```text
修改 Momentum 窗口
↓
再测试 2025
```

得到：

```text
12%
```

继续：

```text
修改 Top-K
↓
再测试 2025
```

得到：

```text
18%
```

继续修改直到：

```text
2025收益：35%
```

表面上 2025 是 Test Set。

实际上呢？

你已经根据 Test Set 的结果反复修改模型。

所以 2025 已经变成了：

Validation Set

它不再是严格意义上的 Test Set。

这个问题在量化研究中非常常见。

---

## 三十四、这和 AI 模型完全是同一个逻辑

现在你应该能看到这门课程为什么先学模型，再学量化模型。

神经网络：

```text
Training Data
↓
不断优化参数
↓
Train 表现越来越好

但是：

Validation / Test？
```

量化策略：

```text
历史行情
↓
不断修改因子和参数
↓
Backtest 越来越漂亮

但是：

Out-of-Sample？
```

本质完全一样：

> 不能用“已经看过的数据表现很好”证明模型具有未来泛化能力。

---

## 三十五、量化里怎么减少 Overfitting？

以后第二阶段会系统实践，现在先建立框架：

1. 时间序列 Train / Validation / Test
2. Rolling / Walk-Forward
3. Out-of-Sample Backtest
4. 控制模型复杂度
5. 控制因子数量
6. 正则化
7. 避免反复根据测试集调参
8. 交易成本
9. 换手率
10. 不同市场阶段稳定性
11. IC / RankIC 稳定性
12. 参数敏感性分析

比如一个策略：

```text
Momentum Window = 19
```

表现特别好。

但是：

```text
18 → 很差
19 → 巨好
20 → 很差
```

就应该警觉。

真正稳定的规律通常更希望看到：

```text
15  好
16  好
17  好
18  好
19  好
20  好
21  好
```

而不是只有一个神奇参数点。

---

## 三十六、Early Stopping 和量化其实也有相似思想

神经网络：

```text
Train Loss 继续下降
但
Validation Loss 开始上升

↓
停止
```

量化研究也应该有类似纪律：

```text
研究假设
↓
Train 开发
↓
Validation 确认
↓
策略已经合理
↓
冻结设计
↓
Out-of-Sample 验证
```

而不是：

```text
Out-of-Sample 不好
↓
继续调
↓
再测
↓
再调
```

否则永远可以把历史数据“调漂亮”。

---

## 三十七、Day14 今日作业

1. 什么是 Underfitting？
2. 什么是 Overfitting？
3. 什么是 Generalization？
4. Training Set、Validation Set、Test Set 分别负责什么？
5. 为什么 Validation 阶段不能执行 `backward()` 和 `optimizer.step()`？
6. Dropout 为什么可能改善泛化能力？
7. 为什么使用 Dropout 后 Training Loss 可能反而变高？
8. `model.train()` 与 `model.eval()` 对 Dropout 有什么影响？
9. Weight Decay 的核心思想是什么？
10. Early Stopping 为什么应该根据 Validation Loss，而不是 Training Loss？
11. 为什么 Test Set 不能反复用来调模型？
12. 为什么量化回测特别容易 Overfitting？

---

## 三十八、作业参考答案

### 1. Underfitting

欠拟合：

模型连训练数据中的主要规律都没有学好。

典型：

```text
Train 差
Validation 也差
```

可能原因：

- 模型太简单
- 训练不足
- 特征不足
- Learning Rate 不合理

### 2. Overfitting

过拟合：

模型过度适应训练数据，但面对没见过的数据表现下降。

典型：

```text
Train Loss ↓↓↓

Validation Loss
先下降
后上升
```

或者：

```text
Train Accuracy = 100%

Validation Accuracy = 70%
```

### 3. Generalization

泛化：

模型在训练过程中没有见过的新数据上，仍然能够保持良好表现的能力。

机器学习真正追求的是：

Generalization

而不是：

Memorization

### 4. Train / Validation / Test

**Training：**

- 学习模型参数
- Backward
- Optimizer

**Validation：**

- 选择模型
- 调超参数
- 观察 Overfitting
- Early Stopping

**Test：**

- 模型开发完成后
- 进行最终泛化评估

### 5. 为什么 Validation 不更新参数？

因为 Validation 的作用就是：

模拟模型面对“没有用于学习的数据”。

如果：

```python
val_loss.backward()
optimizer.step()
```

Validation 数据也参与了参数训练。

那么它就不再是真正的 Validation。

### 6. Dropout 为什么可能改善泛化？

训练时随机关闭部分神经元：

```text
● ● ● ● ●
↓
● × ● × ●
```

迫使网络不要过度依赖某几个固定神经元或特征组合。

从而可能学习更稳健、分散的表示。

### 7. 为什么 Training Loss 可能变高？

因为 Dropout 在训练阶段故意：

随机删除部分信息

模型训练任务变难。

所以：

Training Loss 高一点

并不一定意味着模型更差。

最终更应该关注：

Validation / Test

### 8. train() 和 eval()

```python
model.train()
```

Dropout：

开启随机丢弃

而：

```python
model.eval()
```

Dropout：

关闭

因此 Validation 和推理一定要正确切换模式。

### 9. Weight Decay

核心思想：

抑制参数无约束地变得过大，从而对模型复杂度施加一定约束。

例如 AdamW：

```python
torch.optim.AdamW(
    model.parameters(),
    weight_decay=0.01
)
```

Day13 已经知道 AdamW 使用解耦的 Weight Decay。

### 10. 为什么 Early Stopping 看 Validation？

因为：

Training Loss

通常可能一直下降。

即使模型已经开始过拟合。

真正的警告往往来自：

Validation Loss

例如：

```text
Train ↓↓↓↓↓

Val ↓↓↓
    ↑↑↑
```

所以 Early Stopping 应关注 Validation。

### 11. 为什么 Test 不能反复调模型？

因为一旦：

```text
看 Test 结果
↓
修改模型
```

Test 信息就参与了开发决策。

反复以后：

Test

实际上已经变成：

Validation

最终评估会过于乐观。

### 12. 为什么量化特别容易过拟合？

因为量化研究可以反复尝试大量：

- 因子
- 参数
- 窗口
- 股票池
- Top-K
- 调仓频率
- 止损
- 模型

如果一直根据同一历史区间的回测结果修改策略，就很容易：

把历史噪声误认为稳定规律。

所以量化尤其需要：

- Out-of-Sample
- Walk-Forward
- 参数稳定性
- 交易成本
- 不同市场阶段验证

---

## 三十九、今日实践建议

今天建议至少完成两个程序：

```text
day14/
├── day14_dropout_basic.py
└── day14_overfitting.py
```

其中最重要的是：

`day14_overfitting.py`

运行后不要只看最后预测。

重点看两组：

```text
Experiment A
No Regularization

Experiment B
Dropout + Weight Decay
```

以及两条曲线：

```text
Train Loss
Validation Loss
```

---

## 四十、建议你自己再做一个实验

把：

```python
dropout=0.5
```

依次改成：

```text
0.0
0.1
0.3
0.5
0.8
```

你可能会发现：

```text
Dropout 太小
→ 正则化作用弱

Dropout 适中
→ 可能改善泛化

Dropout 太大
→ 模型连训练都困难
```

所以：

Regularization 也不是越强越好。

它本身也是一个需要验证的超参数。

---

## 四十一、把 Day10～Day14 串起来

现在我们的训练知识已经非常完整：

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
                     Loss              Day10
                       ↓
                  Backward             Day11
                       ↓
                   Gradient
                       ↓
                   Optimizer           Day13
                       ↓
               Parameter Update
                       ↓
                 Next Batch            Day12
                       ↓
                 Train Loss
                       │
                       │
              ┌────────┴────────┐
              ↓                 ↓
          Training          Validation
              │                 │
              ↓                 ↓
        学习模型参数       检查泛化能力
                                │
                   ┌────────────┼────────────┐
                   ↓            ↓            ↓
                Dropout    Weight Decay   Early Stop
                                │
                                ↓
                         防止 Overfitting       Day14
```

你现在已经不只是会写：

```python
loss.backward()
optimizer.step()
```

而开始知道：

> 一个模型“训练得很好”和“模型真的很好”，完全是两回事。

---

## Day 14 最重要的一句话

> 机器学习的目标不是把训练集做到最好，而是学习能够推广到未知数据的规律。

如果放到我们未来的量化里，这句话可以直接改成：

> 量化策略的目标不是把历史回测做到最好，而是寻找在未来未见数据上仍然稳定的规律。

这两句话本质完全相同。

Day14 到这里完整结束。

---

## 预告：Day 15

下一课进入第一阶段训练基础的最后一块：

**Day15：Learning Rate Scheduler + Gradient Clipping + 训练稳定性**

我们会解决几个非常实际的问题：

- 为什么训练开始时 Learning Rate 可以大一点，后期应该逐渐降低？
- 什么是 Warmup？
- 为什么 Transformer 会 Gradient Explosion？
- Gradient Clipping 到底怎么做？
- 如何判断一次训练是不是“健康”的？

然后 Day16 就正式进入第一阶段的高潮：

把 Day3～Day15 所有零件组装起来，从零写我们自己的 MiniGPT。

