# Day1：AI开发工程师训练营

## 第一章：AI到底是什么？

今天的目标不是写复杂代码，而是建立整个 AI 领域的地图。

学完今天，你应该知道：

```
AI
├── 机器学习
│    ├── 回归
│    ├── 分类
│    └── 聚类
│
├── 深度学习
│    ├── CNN
│    ├── RNN
│    ├── Transformer
│    └── LLM
│
├── Agent
│    ├── Tool
│    ├── Memory
│    ├── Planning
│    └── Workflow
│
└── AI应用
     ├── ChatGPT
     ├── Claude
     ├── Cursor
     ├── Copilot
     └── Quant Agent
```

你未来要走的路就是：

```
机器学习
↓
深度学习
↓
Transformer
↓
LLM
↓
RAG
↓
Agent
↓
Quant Agent
```

---

## 第一部分：什么是AI

很多人以为：

```
AI = ChatGPT
```

其实错了。

AI 范围非常大。

例如：

### 人脸识别

输入：

照片

输出：

张三

属于 AI。

---

### 自动驾驶

```
摄像头
↓
识别道路
↓
控制方向盘
```

属于 AI。

---

### 股票预测

```
PE
PB
ROE
Momentum

↓
未来收益率
```

属于 AI。

### ChatGPT

```
文字
↓
文字
```

也是 AI。

---

所以：

> AI = 让机器拥有某种智能

---

## 第二部分：机器学习

这是 AI 最重要的基础。

例如：

你想预测房价。

数据：

| 面积 | 房价 |
|------|------|
| 80 | 200万 |
| 100 | 250万 |
| 120 | 300万 |

机器学习会自动找到：

```
房价 ≈ 面积 × 2.5
```

这就是学习。

---

再比如：

股票。

输入：

- PE
- PB
- ROE
- Momentum

输出：

未来20天收益率

机器自己寻找规律。

---

所以机器学习本质：

```
数据
↓
寻找规律
↓
预测未来
```

---

## 第三部分：深度学习

机器学习有很多模型。

例如：

- 线性回归
- 逻辑回归
- 随机森林
- XGBoost

后来发现：

神经网络更强。

于是：

```
机器学习
↓
神经网络
↓
深度学习
```

诞生了。

---

### 神经网络长什么样

例如：

预测股票。

输入：

- PE
- PB
- ROE
- Momentum

进入：

隐藏层

输出：

未来收益率

结构：

```
PE
PB
ROE
Momentum

  ↓

[128]

  ↓

[64]

  ↓

收益率预测
```

这就是最简单的神经网络（MLP）。

---

## 第四部分：Transformer

2017年。

Google 发表：

> Attention Is All You Need

Transformer 诞生。

改变世界。

---

以前：

- RNN
- LSTM

处理文字。

速度慢。

---

Transformer：

```
我
爱
学
习
AI
```

所有词同时计算。

速度极快。

---

因此：

- BERT
- GPT
- ChatGPT
- Claude
- DeepSeek

全部基于 Transformer。

---

## 第五部分：大模型（LLM）

LLM：

**Large Language Model**

大型语言模型。

---

本质：

**预测下一个词。**

例如：

> 春眠不觉晓  
> 处处闻啼？

模型预测：

鸟

---

再比如：

> 中国首都是？

预测：

北京

---

ChatGPT 本质：

> 超级大的下一个 Token 预测器

---

## 第六部分：Agent

这是你未来重点。

很多人以为：

```
ChatGPT = Agent
```

其实不是。

---

ChatGPT：

```
问
↓
答
```

结束。

---

Agent：

```
问
↓
思考
↓
调用工具
↓
获取数据
↓
继续思考
↓
输出结果
```

---

例如：

你问：

> 分析茅台股份的股票

Agent：

```
获取股票代码
↓
调用TuShare
↓
获取行情
↓
计算因子
↓
调用模型
↓
生成报告
```

---

这就是 Agent。

---

## 第七部分：我们最终要做什么

最终做一个：

**Quant Agent**

例如：

输入：

> 分析茅台股份

Agent 自动：

```
获取数据
↓
计算PE
↓
计算ROE
↓
计算Momentum
↓
模型预测
↓
回测
↓
投资报告
```

---

## 今日实践：在 Mac 上搭好 AI 开发环境

今天先不训练模型。

先把开发环境搭稳。

后面 80 天的所有实验，基本都建立在今天这套环境上。

> **说明：** 本文以 **macOS** 为准。  
> 我自己的开发环境是 Mac。  
> 如果你用 Windows，不要硬套下面的命令；把本文发给 AI，让它按 Windows 帮你改一版即可。

---

### 1. 推荐使用 VS Code 开发

本课程统一推荐：

**Visual Studio Code（VS Code）**

原因很简单：

- 写 Python 很方便
- 终端就在编辑器里
- 能直接选虚拟环境解释器
- Debug、扩展、Git 都够用
- 后面写 PyTorch、Agent、FastAPI 都很顺手

下载地址：

[https://code.visualstudio.com/](https://code.visualstudio.com/)

装完后，建议至少安装这两个扩展：

1. **Python**（Microsoft）
2. **Jupyter**（Microsoft）

打开方式：

```bash
# 在项目目录里打开 VS Code
cd ~/Documents/学习/AI-Course
code .
```

如果 `code` 命令不可用：

1. 打开 VS Code
2. 按 `Cmd + Shift + P`
3. 搜索：`Shell Command: Install 'code' command in PATH`
4. 回车安装

---

### 2. 先确认你有 Python

在终端输入：

```bash
python3 --version
```

你应该看到类似：

```
Python 3.11.x
```

或：

```
Python 3.12.x
```

#### 为什么推荐 Python 3.11 / 3.12？

本课程推荐：

**Python 3.11 或 3.12**

原因：

1. **生态兼容最好**  
   PyTorch、pandas、scikit-learn、transformers 等主流库，对 3.11/3.12 支持最稳。

2. **够新，但不冒险**  
   太旧（比如 3.8）很多新库已经不支持。  
   太新（比如刚发布不久的 3.13/3.14）有时会遇到 wheel 还没跟上、安装失败。

3. **性能够用**  
   3.11 起 Python 本身速度有明显提升，日常训练小模型足够。

> 如果你现在是 3.11 或 3.12，可以直接往下。  
> 如果是系统自带很老的 Python，或者版本太新导致包装不上，建议用 Homebrew 装一份稳定版本。

Homebrew 安装 Python 3.12 示例：

```bash
# 先安装 Homebrew（如果还没有）
# 官网：https://brew.sh

brew install python@3.12

# 确认版本
python3.12 --version
```

---

### 3. 为什么一定要建虚拟环境？

这是今天最重要的工程习惯之一。

**不要把所有包都装进系统 Python。**

因为：

1. **项目会互相污染**  
   课程 A 需要 `torch==2.2`  
   课程 B 需要 `torch==2.4`  
   都装到系统里，迟早冲突。

2. **方便复现**  
   虚拟环境 + `requirements.txt`，换电脑也能快速重建同一套依赖。

3. **方便清理**  
   环境坏了，删掉文件夹重建即可，不用重装系统 Python。

4. **符合真实工程习惯**  
   以后做 Quant Agent、RAG、FastAPI，基本都会一个项目一个环境。

可以把它理解成：

> 虚拟环境 = 给当前项目单独租的一间实验室  
> 系统 Python = 整栋楼的公共大厅

我们只在实验室里做实验。

---

### 4. 创建课程虚拟环境

建议先建一个专门目录：

```bash
mkdir -p ~/AIQuantCourse
cd ~/AIQuantCourse
```

用 Python 3.12（或 3.11）创建虚拟环境：

```bash
# 推荐：明确指定版本
python3.12 -m venv .venv

# 如果你本机默认 python3 已经是 3.11/3.12，也可以：
# python3 -m venv .venv
```

说明：

- `.venv` 是虚拟环境目录名（常见写法）
- `-m venv` 表示调用 Python 自带的虚拟环境模块

创建成功后，目录里会出现：

```
.venv/
├── bin/
├── include/
├── lib/
└── pyvenv.cfg
```

---

### 5. 激活虚拟环境（Mac）

```bash
source .venv/bin/activate
```

激活成功后，终端前面通常会出现：

```
(.venv) yourname@MacBook AIQuantCourse %
```

这时再检查：

```bash
which python
python --version
which pip
```

你应该看到路径类似：

```
/Users/你的用户名/AIQuantCourse/.venv/bin/python
```

这说明：

**现在用的已经是虚拟环境里的 Python，不是系统全局 Python。**

退出虚拟环境（今天先不用退出）：

```bash
deactivate
```

---

### 6. 升级 pip，并安装依赖

先确保已激活虚拟环境：

```bash
source .venv/bin/activate
```

升级 pip：

```bash
python -m pip install --upgrade pip
```

然后安装本课程第一阶段常用依赖：

```bash
pip install numpy pandas matplotlib scikit-learn jupyter ipykernel torch transformers sentencepiece
```

这些库分别干什么：

| 库 | 用途 |
|----|------|
| `numpy` | 数值计算基础 |
| `pandas` | 表格数据处理（量化必用） |
| `matplotlib` | 画图、看训练曲线 |
| `scikit-learn` | 传统机器学习工具 |
| `jupyter` / `ipykernel` | Notebook 实验 |
| `torch` | PyTorch，深度学习核心 |
| `transformers` | Hugging Face，Tokenizer / 开源模型 |
| `sentencepiece` | 很多 Tokenizer 依赖它 |

为了以后方便复现，建议立刻冻结依赖：

```bash
pip freeze > requirements.txt
```

以后换电脑重建环境：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

### 7. 让 VS Code 使用这个虚拟环境

这一步很关键，否则你以为在虚拟环境里跑，实际可能还在用系统 Python。

1. 用 VS Code 打开项目目录：

```bash
cd ~/AIQuantCourse
code .
```

2. 按 `Cmd + Shift + P`
3. 输入：`Python: Select Interpreter`
4. 选择类似：

```
./.venv/bin/python
```

或：

```
Python 3.12.x ('.venv': venv)
```

选好后，VS Code 右下角一般会显示当前解释器版本。

再打开终端（`` Ctrl + ` `` 或菜单 Terminal → New Terminal），确认前面有 `(.venv)`。

---

### 8. 验证环境是否真正可用

在项目里创建文件：`day1_test.py`

```python
import sys
import torch
import numpy as np
import pandas as pd

print("Python:", sys.version)
print("Python path:", sys.executable)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Torch:", torch.__version__)
print("MPS available:", torch.backends.mps.is_available())
```

在已激活虚拟环境的终端运行：

```bash
python day1_test.py
```

你应该至少看到：

- Python 版本是 3.11 或 3.12
- `Python path` 指向 `.venv/bin/python`
- `torch` 能正常打印版本

关于最后一行：

- Mac（Apple Silicon）上，PyTorch 常用 **MPS** 加速，不是 CUDA
- 所以这里查的是 `torch.backends.mps.is_available()`
- 即使返回 `False`，也不影响今天环境搭建；后面 CPU 也能跑小模型

---

### 9. 今日环境检查清单

完成下面这些，今天实践就算过关：

- [ ] 已安装 VS Code
- [ ] 已安装 Python 扩展
- [ ] Python 版本为 3.11 或 3.12
- [ ] 已创建 `.venv` 虚拟环境
- [ ] 已激活虚拟环境（终端前有 `(.venv)`）
- [ ] 已安装 numpy / pandas / torch 等依赖
- [ ] VS Code 已选中 `.venv` 解释器
- [ ] `python day1_test.py` 运行成功

---

### 10. 常见问题（Mac）

**Q1：提示 `python: command not found`**

Mac 上通常用：

```bash
python3 --version
```

创建虚拟环境时也优先写：

```bash
python3.12 -m venv .venv
```

**Q2：激活后还是系统 Python？**

重新执行：

```bash
source .venv/bin/activate
which python
```

确认路径里有 `.venv`。

**Q3：`pip install torch` 很慢或失败？**

先确认虚拟环境已激活，再试：

```bash
python -m pip install --upgrade pip
pip install torch
```

仍失败时，把完整报错发给 AI，让它按你的 macOS /芯片（Intel 或 Apple Silicon）排查。

**Q4：我是 Windows，怎么办？**

本文命令以 Mac 为准。  
把这一节连同你的系统信息发给 AI，让它给你生成 Windows 版步骤即可。
---

## 今日作业

### 理论题

**1**

机器学习和深度学习是什么关系？

---

**2**

为什么 Transformer 取代了 LSTM？

---

**3**

LLM 本质在预测什么？

---

**4**

Agent 和普通大模型最大的区别是什么？

---

### 编程题

按「今日实践」完成环境搭建，并运行：

`day1_test.py`

确认输出中：

1. Python 版本是 3.11 或 3.12
2. `Python path` 指向 `.venv`
3. `torch` 能正常导入

全部通过，即算完成。

---

## 今日作业参考答案

### 理论题

#### 1. 机器学习和深度学习是什么关系？

深度学习是机器学习的一个子集。

关系可以记成：

```
AI
↓
机器学习
↓
深度学习（神经网络）
```

机器学习包含很多方法，比如线性回归、随机森林、XGBoost。

当模型主要使用多层神经网络时，就叫深度学习。

所以：

- 所有深度学习都是机器学习
- 但不是所有机器学习都是深度学习

#### 2. 为什么 Transformer 取代了 LSTM？

核心原因是：

**Transformer 更容易并行计算。**

LSTM / RNN：

```
词1 → 词2 → 词3 → 词4
```

必须一步一步算，前面算完后面才能算。

Transformer：

```
词1 词2 词3 词4
↓
同时计算 Attention
```

整句话可以一起算，训练更快，也更容易吃大规模数据。

再加上 Attention 能更好地捕捉长距离依赖，所以 BERT、GPT、ChatGPT、DeepSeek 都基于 Transformer。

#### 3. LLM 本质在预测什么？

LLM 本质在预测：

**下一个 Token。**

例如：

> 中国首都是

模型预测：

> 北京

ChatGPT 看起来像在“思考回答”，底层仍然是：

```
已有文本
↓
预测下一个 Token
↓
再拼回去
↓
继续预测
```

#### 4. Agent 和普通大模型最大的区别是什么？

普通大模型：

```
问 → 答
```

主要是生成文字。

Agent：

```
问
↓
思考
↓
调用工具
↓
拿结果
↓
继续思考
↓
最终输出
```

最大区别是：

**Agent 会行动，不只是说话。**

例如分析茅台时，它可能调用 TuShare 拉行情、计算因子、跑模型、再生成报告。

### 编程题参考答案

完成环境后，`day1_test.py` 大致如下：

```python
import sys
import torch
import numpy as np
import pandas as pd

print("Python:", sys.version)
print("Python path:", sys.executable)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Torch:", torch.__version__)
print("MPS available:", torch.backends.mps.is_available())
```

通过标准：

1. Python 显示 3.11 或 3.12
2. `Python path` 含有 `.venv`
3. `torch` 正常打印版本

---

## Day1 总结


今天你需要记住一句话：

```
数据
↓
模型
↓
预测
↓
Agent
```

量化里的因子模型是这样：

```
PE、ROE、Momentum
↓
模型
↓
收益预测
```

ChatGPT 也是这样：

```
文本
↓
Transformer
↓
下一个Token预测
```

本质上，它们都是在做“预测”。

---

## 预告：Day2

明天 Day2，我们正式开始：

**神经网络（MLP）+ 用 PyTorch 训练第一个模型（房价预测）。**

从明天开始，每天都会有真正的代码训练。
