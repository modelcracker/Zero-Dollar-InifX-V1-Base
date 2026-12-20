<p align="center"><img src="https://raw.githubusercontent.com/modelcracker/Zero-Dollar-InifX-V1-Base/main/ModelCracker-avatar.png" width="84" height="84" alt="Model Cracker"></p>

<h1 align="center">Zero-Dollar-InifX-V1-Base</h1>

**智谱 GLM-4.5-Air-Base 扩容实验**　 / 　211.08B 参数　 / 　46 层　 / 　零追加训练

**[研究报告 · PDF · 10 页](https://github.com/modelcracker/Zero-Dollar-InifX-V1-Base/blob/main/InfiX-V1-Base%E6%A0%B9%E6%9C%AC%E4%B8%8D%E6%98%AF%E9%A2%84%E8%AE%AD%E7%BB%83%E6%A8%A1%E5%9E%8B.pdf)**　 · 　[Hugging Face 权重](https://huggingface.co/modelcracker/Zero-Dollar-InifX-V1-Base)　 · 　[推理指南](#推理指南)　 · 　[引用](#引用本报告)　 · 　[英文版](https://github.com/modelcracker/Zero-Dollar-InifX-V1-Base)

---

## 一行从没用过的代码，怎么也跟着搬过来了？

[InfiX 的论文](https://arxiv.org/abs/2611.41324)给出两个醒目的数字。模型有 **2,096 亿**个参数，训练算力花了约 **100 万美元**。我们想知道，这笔钱究竟买来了多少新能力？

从参数表里看不出答案。我们先把一句话送进模型，沿着它经过的程序一路往里查。最有意思的线索，出现在一行删掉也不影响结果的代码里。

### 01　先看一句话经过了谁的代码

| 处理环节 | 公开参照 | 两边究竟哪里相同 |
| :--- | :--- | :--- |
| 把文字切成词元 | DeepSeek-V4 | 两份分词文件逐字节相同。127,741 条合并规则连顺序都相同，最后一条都是把“屋”和“檐”拼成“屋檐”。 |
| 识别对话、工具和推理片段 | DeepSeek-V4 | 官方容器把 `infix_v1` 接入 V4 对话编码器。工具调用和推理解析都直接注册到 `DeepSeekV4Detector`。 |
| 安排网络层 | 阶跃星辰 Step-3.5-Flash | 第 0 至 40 层，哪层只看附近、哪层看全文，逐层对得上。712 个张量名称里有 654 个相同，包括 `share_expert`。 |
| 在局部窗口读取信息 | 小米 MiMo-V2.5 | 每个头的查询和键用 192 维，值只用 128 维。这个差别后来在装配时出了问题。 |
| 让专家处理词元 | 智谱 GLM-4.5-Air | 每名路由专家都由三张矩阵组成，每张的两个维度是 4,096 和 1,408，合计 17,301,504 个参数。 |

最后两行能说明尺寸吻合。前两行则可以打开文件验算、顺着代码找到调用位置。**要判断一段程序是不是直接沿用了现成实现，最值得查的是那些本可以不一样的地方。**

### 02　再把所有人都会写的部分扣掉

InfiX 和阶跃都用 SGLang。我们把同一版框架里的 **345 份模型实现**放在一起，每次比连续 8 行。InfiX 与 Step-3.5 对上的 383 行中，有 172 行也能在其他文件找到。去掉这些，还剩 **211 行只与 Step-3.5 匹配**。排第二的 MiMo-V2 只有 12 行。

翻到报告图 2，最直观的一段就在那里。

| 权重加载时做的事 | Step-3.5 | InfiX |
| :--- | :--- | :--- |
| 给权重另起名字 `fake_weight_name` | 第 916 行 | 第 1162 行 |
| 真正取权重时用哪个名字 | 旧名字 `name` | 旧名字 `name` |
| 新名字在整份文件里又被读过几次 | **0 次** | **0 次** |

两边像是给同一个抽屉贴了新标签，找东西时却都照着旧标签走。把前后文一起展开，**连续 18 行，注释、缩进、换行逐字节相同**。这就是报告判断这段加载代码沿用了阶跃实现的关键。连多余的一步都照搬了。

接着发生的是真正的尺寸错误。首版参考代码把 128 维的值当成 192 维。拿 8 个头拼起来，值投影权重只有 **1,024 行**，程序却建了 **1,536 行**。30 个滑窗层各有两处尺寸冲突，共 **60 处**。从快照 `54f4a8d` 到 `56ab5be`，InfiX 修正了这处适配错误。

### 03　程序能追到出处，训练经历怎么查？

[InfiX 的模型说明](https://huggingface.co/InfiX-ai/InfiX-V1-base)称基座未经指令微调。同一套词表可以预留一批特殊符号，供模型日后区分工具调用、推理和回答。**词表里留一个位置很容易。这个位置在模型内部是什么状态？**

报告表 3 对照了同一个工具分隔符 `DSML`。它在 DeepSeek 的两款 V4 基座里都接近各自的低值基线。在 InfiX 的输入端，它的向量长度却达到自身低值基线的 **2,009 倍**。换到负责输出的一端，只有预留位置中位数的 **0.925 倍**。两个数的分母不同，前者也不代表出现过 2,009 次。

这留下了一个具体问题。训练中，哪些带有工具格式的文本，在什么阶段进入了模型？**公开代码足以确认复用。要认定初始权重的来源或指令微调的经历，还需要训练记录。**

### 04　我们把参数翻了一倍，为什么能省下全部追加训练？

因为智谱已经把基座训练好了。我们保留 [GLM-4.5-Air-Base](https://huggingface.co/zai-org/GLM-4.5-Air-Base) 的全部 46 层，向 45 个专家层写入 **6,020 份专家副本**，并扩展首层的部分通道。参数量从 **106.85B** 变成 **211.08B**，新增梯度更新 **0 次**。原基座的预训练、工程、存储和推理都有成本。

假设一名专家原来占 10% 的发言权。复制一份，各给 5%，两份提出相同意见，加起来还是原来的 10%。参数表多了一份，知识并没有随之翻倍。

真正能改变答案的是分权。每个词元保留原来的前八组。第八名稳稳领先时，副本分担原有份额。第八、第九名接近时，第八名最多拿出**自己份额的四分之一**，交给后面三到四组。每个专家层实际调用 11 或 12 个路由槽位，另有一名共享专家。[查看分权代码](https://github.com/modelcracker/Zero-Dollar-InifX-V1-Base/blob/main/runtime/expansion.py) · [逐层配置](https://github.com/modelcracker/Zero-Dollar-InifX-V1-Base/blob/main/accord.json)

| 评测范围 | InfiX 论文 | InfiX 本地 | 零美元版逐项最高 |
| :--- | ---: | ---: | ---: |
| HumanEval+ · 164 题 | 84.76 | 67.07 | **75.61** |
| MBPP+ · 378 题 | 77.78 | 61.90 | **69.31** |
| 事后选出的 12 项 · 67,426 条 | 85.70 | 81.92 | **80.85** |
| 全部 23 项 · 141,109 条 | 80.59 | 79.31 | **74.18** |

两个不同的路由版本，分别比本地 InfiX 多通过 **14 道**和 **28 道**代码题。把这两项和差距最小的十项挑出来，等权平均只差 **1.07 分**。把所有项目放回来，差距是 **5.13 分**。逐项最高分来自多次实验，固定路由的加载时扩容版均分为 **73.5196**。

> **一百万美元买来了什么？** 在这套完整测试里，InfiX 确实领先。可要把这份领先归功于某项原创技术，就得把那项技术拿掉，在同样的数据和算力下再比一次。我们能把参数翻倍而不再训练，恰好说明了为什么不能拿最终的参数量给新增能力标价。

**评测说明**　报告按作者原件提供。逐题日志记录本地 InfiX 首轮均分 76.45，修正判分并为 3,609 条空输出在提示末尾补换行后为 79.31。这里按日志说明表 4 的重试操作。固定版每题提交一个答案，题集参与过开发。HellaSwag 比较候选续文的似然，三项选择题评测会在第 992 个词元检查是否需要提示收尾。下方服务不含这项评测规则。已核对落盘权重的层形状、分片重载和路由映射，未对落盘版另跑完整评测。

---

## 推理指南

本模型接收一段文字，续写后面的内容。请直接传入文本。**两条路径任选其一**。给应用提供接口用 SGLang，在程序里直接取词元用 Transformers。

### 硬件与必装软件

| 用途 | 准备工作 |
| :--- | :--- |
| 下载与校验 | Python 3、`hf` 命令行工具。124 个 BF16 权重分片共 422.16 GB。磁盘需留出超过 422.19 GB 的可用空间，镜像和缓存另计。 |
| 路径一 · SGLang | Linux 单机，参考配置为 8 张 H800。安装 NVIDIA 驱动、Docker、NVIDIA Container Toolkit、Bash 和 curl。启动脚本使用指定镜像，主机无需另装 SGLang。 |
| 路径二 · Transformers | 支持 BF16 的 PyTorch 环境、`transformers==4.57.6`、Accelerate 和 Safetensors。除权重外，显存和内存还要容纳激活及上下文缓存。 |

### 下载并校验

在源码仓库根目录执行。下面的命令把固定版本的完整模型下载到**独立目录**。请保留下载包中的说明文件和校验清单，后面的命令都在这个模型目录执行。

```bash
python3 -m pip install -U huggingface_hub
model_dir="$(mktemp -d ../Zero-Dollar-InifX-V1-Base-weights.XXXXXXXX)" &&
hf download modelcracker/Zero-Dollar-InifX-V1-Base \
  --revision 94f137810643fa489bdb27b6c74bdacff6dba74e \
  --local-dir "$model_dir" &&
cd "$model_dir" &&
python3 verify.py
```

看到 `Zero-Dollar-InifX-V1-Base release OK` 表示索引、124 个分片的大小和清单中的小文件校验通过。要逐字节校验全部权重，执行 `python3 verify.py --sha256`，会读取约 422 GB。

### 路径一　启动 SGLang 服务

先审阅[启动脚本](https://github.com/modelcracker/Zero-Dollar-InifX-V1-Base/blob/main/serve.sh)和[定制路由](https://github.com/modelcracker/Zero-Dollar-InifX-V1-Base/blob/main/runtime/expansion.py)。脚本会重新校验文件，并在首次启动时拉取固定版本的容器镜像。

```bash
bash serve.sh
```

保持第一个终端运行。另开终端，先检查服务。出现 `200` 后再发送下面的续写请求。

```bash
curl -sS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:30000/health
```

```bash
curl -sS http://127.0.0.1:30000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Zero-Dollar-InifX-V1-Base","prompt":"法国的首都是","max_tokens":12,"temperature":0}'
```

返回结果中 `choices[0].text` 是新增文字。服务只映射到本机端口 30000。脚本采用 BF16、张量并行 8、专家并行 4，上下文上限为 8,192 个词元，同时运行的请求上限为 64。

### 路径二　在 Python 中直接续写

在与显卡驱动匹配的 PyTorch 环境中安装依赖。请先阅读[模型实现](https://github.com/modelcracker/Zero-Dollar-InifX-V1-Base/blob/main/modeling_accord.py)。`trust_remote_code=True` 会执行模型包内的定制代码，用来还原各层不同的专家数量和调用规则。

```bash
python3 -m pip install 'transformers==4.57.6' accelerate safetensors
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(".")
model = AutoModelForCausalLM.from_pretrained(
    ".", dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
)
inputs = tokenizer("法国的首都是", return_tensors="pt").to(model.device)
with torch.inference_mode():
    tokens = model.generate(**inputs, max_new_tokens=12, do_sample=False)
new_tokens = tokens[0, inputs.input_ids.shape[1]:]
print(tokenizer.decode(new_tokens, skip_special_tokens=True))
```

## 模型来源与许可

| 部分 | 适用许可 | 来源 |
| :--- | :--- | :--- |
| 基座权重、扩容权重与原创扩容代码 | [MIT](https://github.com/modelcracker/Zero-Dollar-InifX-V1-Base/blob/main/LICENSE) | [智谱 GLM-4.5-Air-Base 固定版本](https://huggingface.co/zai-org/GLM-4.5-Air-Base/tree/888c873d4eca81f28d0ef420aa2d96457c28b959)，由 Model Cracker 团队扩容 |
| [推理适配文件](https://github.com/modelcracker/Zero-Dollar-InifX-V1-Base/blob/main/runtime/glm4_moe.py) | [Apache-2.0](https://github.com/modelcracker/Zero-Dollar-InifX-V1-Base/blob/main/LICENSE-SGLang) | [SGLang 团队的上游实现](https://github.com/sgl-project/sglang/blob/e96e96757018ce842d570781ec8312f8c470493b/python/sglang/srt/models/glm4_moe.py) |

参数量包含嵌入、输出头和路由偏置，不含辅助多词元预测模块。本项目由 Model Cracker 团队独立发布，与智谱及 InfiX 团队无隶属关系。

**联系团队**　[modelcracker2000@gmail.com](mailto:modelcracker2000@gmail.com)

---

## 引用本报告

> Model Cracker Team. 《InfiX-V1-Base 根本不是预训练模型：花 100 万美元照抄四家开源代码，不如看看 0 美元的 Zero-Dollar-InifX-V1-Base》[R/OL]. 2026 年 12 月 20 日，10 页。

正文中可写作 **（Model Cracker Team，2026）**。引用具体数据时，请在括号内注明表号或页码。

### BibTeX

```bibtex
@techreport{ModelCracker2026InfiXZH,
  author      = {{Model Cracker Team}},
  title       = {{InfiX-V1-Base 根本不是预训练模型：花 100 万美元照抄四家开源代码，不如看看 0 美元的 Zero-Dollar-InifX-V1-Base}},
  institution = {Model Cracker Team},
  type        = {技术报告},
  year        = {2026},
  month       = dec,
  date        = {2026-12-20},
  langid      = {chinese},
  url         = {https://github.com/modelcracker/Zero-Dollar-InifX-V1-Base/blob/7ada899d8875599be407f5b974518c67c515a47b/InfiX-V1-Base%E6%A0%B9%E6%9C%AC%E4%B8%8D%E6%98%AF%E9%A2%84%E8%AE%AD%E7%BB%83%E6%A8%A1%E5%9E%8B.pdf}
}
```
