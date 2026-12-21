<img src="https://raw.githubusercontent.com/modelcracker/Zero-Dollar-V1-Base/main/ModelCracker-avatar.png" width="34" height="34" alt="Model Cracker" align="left">

[en](https://github.com/modelcracker/Zero-Dollar-V1-Base) · [研究网站](https://modelcracker.github.io/Zero-Dollar-V1-Base/zh.html) · [中文论文](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/InfiX-V1-Base-%E6%8A%84%E6%9D%A5%E7%9A%84%E9%9B%B6%E4%BB%B6%EF%BC%8C%E6%8B%BC%E6%88%90%E7%9A%84%E5%9B%9B%E4%B8%8D%E5%83%8F%EF%BC%8C%E5%86%92%E5%85%85%E7%9A%84%E5%9F%BA%E5%BA%A7.pdf) · [模型权重](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base) · [推理](#推理指南) · [引用](#引用本报告)

# InfiX-V1-Base 和阶跃，连没用的那行代码都一样

拆开一个 209B 的大模型，最先让我们停下来的，是一行对运行结果毫无贡献的代码。

它出现在两个地方。一次在阶跃 Step-3.5 的第 916 行，一次在 InfiX 的第 1162 行。往上数四行，再往下数十三行，**18 行代码，逐字节相同。**

顺着这条线索，我们找到了 DeepSeek 的分词文件、阶跃的推理代码，以及和小米、智谱对得上的设计规格。最后，我们把智谱的现成基座扩到 211B，做了一次对照实验。

> [InfiX 团队](https://infix.io/news/infix-v1-launch)公布的训练算力成本约 **100 万美元**。我们的 Zero-Dollar-V1-Base 追加训练 **0 美元**，在本地两套代码题里多通过 **37 道**。算上全部 23 项，InfiX 平均领先 **5.79 分**。

**Model Cracker Team** · [《InfiX-V1-Base：抄来的零件，拼成的四不像，冒充的基座》](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/InfiX-V1-Base-%E6%8A%84%E6%9D%A5%E7%9A%84%E9%9B%B6%E4%BB%B6%EF%BC%8C%E6%8B%BC%E6%88%90%E7%9A%84%E5%9B%9B%E4%B8%8D%E5%83%8F%EF%BC%8C%E5%86%92%E5%85%85%E7%9A%84%E5%9F%BA%E5%BA%A7.pdf) · 2026 年 12 月 20 日

## 1. 把 SGLang 的通用代码扣掉，还剩多少？

加载模型时，程序要先找到每一块权重。阶跃的程序给其中一块起了个新名字，叫 `fake_weight_name`。结果，查表用的是另一个名字，刚起的这个名字再也没用过。

翻到 InfiX 官方推理程序第 1162 行，**同一个名字，同一次多余的操作。**

两家都用 SGLang，共用框架，代码当然会像。于是我们做了个减法。

拿 InfiX 的推理代码，按连续 8 行一组，和同版本 SGLang 里的 **345 个实现文件**逐一比较。与阶跃 Step-3.5 重合的 383 行，减去其他实现也有的 172 行，还剩 **211 行只与阶跃重合**。按同一标准，排第二的 MiMo-V2 只有 12 行。

把阶跃第 912 行和 InfiX 第 1158 行对齐，再往下读。**整整 18 行，连空格和换行都一样。** 那个用不上的变量，正好在第五行。

[阶跃原代码第 912–929 行](https://github.com/sgl-project/sglang/blob/e96e96757018ce842d570781ec8312f8c470493b/python/sglang/srt/models/step3p5.py#L912-L929) · [报告图 2，第 6 页](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/InfiX-V1-Base-%E6%8A%84%E6%9D%A5%E7%9A%84%E9%9B%B6%E4%BB%B6%EF%BC%8C%E6%8B%BC%E6%88%90%E7%9A%84%E5%9B%9B%E4%B8%8D%E5%83%8F%EF%BC%8C%E5%86%92%E5%85%85%E7%9A%84%E5%9F%BA%E5%BA%A7.pdf) · [345 个文件的逐行比对数据](https://modelcracker.github.io/Zero-Dollar-V1-Base/zh.html#data)

## 2. 拆开 InfiX 的 209B，四家模型各能对上什么？

再看一个中文词，**屋檐**。

模型读到“屋檐”时，可以一次读完，也可以拆成两个字。InfiX 和 DeepSeek-V4 连决定这件事的最后一条规则都一样。翻到第 127,741 条，两边都把“屋”和“檐”合并，给出同一个编号 127999。

比这更有说服力的是，把两个模型的整本词典拿来逐字节比较，**6,367,146 个字节，一个都没变。** 旁边那份 801 字节的配置文件也完全相同。DeepSeek-V4 的 Flash 和 Pro 两款基座都能对上。

| 对照模型 | 在 InfiX-V1-Base 里看到了什么 |
| :--- | :--- |
| **DeepSeek-V4** | 两份分词文件完全相同。启用对话适配时，官方推理镜像还调用了 V4 的对话编码器、工具调用和推理标记解析器。 |
| **阶跃 Step-3.5-Flash** | 除了推理代码，前 41 层读全文还是读局部的次序也完全一样。712 个权重名称对上了 654 个，包括少了一个 `d` 的 `share_expert`。 |
| **小米 MiMo-V2.5-Base** | 局部注意力里，查询和键每头 192 维，值每头 128 维。局部层用 8 个键值头，全局层用 4 个。 |
| **智谱 GLM-4.5-Air-Base** | 单个专家都由三张矩阵组成，两个维度同为 4,096 和 1,408，每个专家都有 17,301,504 个参数。 |

**前两家可以追到文件和代码，后两家可以对上设计尺寸。** 两张矩阵尺寸相同，里面填的数可以完全不同。

[分词文件逐项对照](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/917940d8526c4cfc1c4715294d250491a4d81284/assets/zh/fig01_tokenizer_matrix.png) · [InfiX 配置](https://huggingface.co/InfiX-ai/InfiX-V1-base/blob/56ab5beef8262ce33f74102531ecabdea1ae3fb2/tokenizer_config.json) · [DeepSeek-V4 Flash 对照文件](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base/blob/8855555deef230a27a21a8d6f294b7b7497759b6/tokenizer_config.json)

### 首发版为什么读不进自己的权重？

看表里小米那一行。192 和 128 这两个数。如果程序只认其中一个，会怎样？

在 InfiX 的一个局部注意力层里，8 个头各存 128 行数据，文件里一共 **1,024 行**。首发的 Transformers 程序却按每头 192 行去读，要找 **1,536 行**。

同样的错误还波及输出投影。30 层，每层两处，合计 **60 处尺寸不匹配**。问题出在首发版 `54f4a8d` 的加载代码。后续版本[把两种宽度分开处理](https://huggingface.co/InfiX-ai/InfiX-V1-base/blob/56ab5beef8262ce33f74102531ecabdea1ae3fb2/modeling_infix_v1.py#L222)，修正了这个问题。

![InfiX-V1-Base 与阶跃、小米、智谱的结构对照，包括前 41 层的注意力次序和首发加载错误](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/db0cc98d13e8ef5f24aae81ddb46edb1872474f8/assets/zh/fig03_structure.png)

## 3. 同一本词典，为什么有些词的权重差这么多？

[InfiX 的模型卡](https://huggingface.co/InfiX-ai/InfiX-V1-base)写明，Base 版没有做过指令微调，也没有聊天模板。我们的报告对它的训练经历提出了质疑。

词典里有工具调用标记 `|DSML|`，这很容易解释。复制分词文件，标记就跟着过来了。**但复制一本词典，带不走模型读到这个词时使用的那一行权重。**

我们量了这行权重向量的长度，再和 InfiX 自己 1,280 个保留位置的中位数比较。结果约为 **2,009 倍**。在两款 DeepSeek-V4 基座里，同一标记都接近各自的参考值。InfiX 的参考值很小，这个倍数不能换算成见过多少次工具调用。

再把方向倒过来，看模型写出哪些词。在 InfiX 的 1,280 个保留位置中，输出向量最长的两个词是 `<think>` 和 `</think>`。但两款 DeepSeek 基座的起始标签也很突出。把这当成指令微调的判据，连对照组都会中招。

**值得追问的是，哪些训练文本让工具标记留下了这样的痕迹？** 公开的参数能把问题缩小到具体的词。要确定数据来源、训练阶段，或是否曾删除模板，还需要相应的数据和版本记录。

[输入端与输出端的权重对照，见报告表 3 及图 4、图 5](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/InfiX-V1-Base-%E6%8A%84%E6%9D%A5%E7%9A%84%E9%9B%B6%E4%BB%B6%EF%BC%8C%E6%8B%BC%E6%88%90%E7%9A%84%E5%9B%9B%E4%B8%8D%E5%83%8F%EF%BC%8C%E5%86%92%E5%85%85%E7%9A%84%E5%9F%BA%E5%BA%A7.pdf)

## 4. 100 万美元的 InfiX，遇上 0 美元追加训练的智谱基座

[InfiX 团队](https://infix.io/news/infix-v1-launch)公布的训练算力成本约为 **100 万美元**。我们换了个问法。如果手头已经有一个训练好的模型，把它扩到跟 InfiX 差不多大，一步也不再训练，它能答对多少题？

我们选了[智谱 GLM-4.5-Air-Base](https://huggingface.co/zai-org/GLM-4.5-Air-Base)，保留全部 46 层，把 106.85B 扩到 211.08B，得到 **Zero-Dollar-V1-Base**。

把一个占 10% 的专家一分为二，改成各占 5%，答案不会变。我们改的是最后一个名额的分法。第八名明显领先，照常选。第九名紧追不舍，就从第八名自己的份额里最多拿出四分之一，分给后面三到四位候选。每读一个词元，重新决定一次。

扩容后，45 个稀疏层多了 6,020 个专家副本。每层每次调用 11 或 12 个路由槽位，另有一个共享专家。

**新增梯度更新 0 步。** 智谱已经完成了基座预训练，扩容工程、存储和推理照常花钱。

[查看专家如何分权](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/runtime/expansion.py) · [查看各层配置](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/accord.json)

### 两套代码题，多过 37 道。放回 23 项，谁领先？

HumanEval+ 共 164 题，Zero-Dollar 通过 123 题，InfiX 通过 110 题。MBPP+ 共 378 题，双方分别通过 258 题和 234 题。**两次领先，合起来净多 37 道。**

| 评测 | InfiX 论文 | InfiX 实测 | Zero-Dollar 实测 | 实测分差 |
| :--- | ---: | ---: | ---: | ---: |
| HumanEval+ | 84.76 | 67.07 | **75.00** | **+7.93** |
| MBPP+ | 77.78 | 61.90 | **68.25** | **+6.35** |
| 事后选取的 12 项 | 85.70 | 81.92 | 80.18 | −1.74 |
| 全部 23 项 | 80.59 | **79.31** | 73.52 | **−5.79** |

分差按本地同题的 Zero-Dollar 减 InfiX 计算。两项代码成绩都低于 [InfiX 原论文](https://arxiv.org/abs/2611.41324)公布的分数。全套 141,109 条按 23 项等权平均，**InfiX 领先 5.79 分**。

[查看逐项成绩与区间图](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/917940d8526c4cfc1c4715294d250491a4d81284/assets/zh/fig06_zero_dollar_vs_infix.png) · [查看报告表 4，第 10 页](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/InfiX-V1-Base-%E6%8A%84%E6%9D%A5%E7%9A%84%E9%9B%B6%E4%BB%B6%EF%BC%8C%E6%8B%BC%E6%88%90%E7%9A%84%E5%9B%9B%E4%B8%8D%E5%83%8F%EF%BC%8C%E5%86%92%E5%85%85%E7%9A%84%E5%9F%BA%E5%BA%A7.pdf) · [InfiX 原论文表 4](https://arxiv.org/pdf/2611.41324v3#page=25)

> **我们能追到哪一步？** 阶跃的第 916 行，到了 InfiX 的第 1162 行。两份文件里，这个变量一次都没派上用场。推理代码的复用，证据精确到一行。至于一百万美元让模型多学会了什么，得拿训练前后的模型做同题对照。

**评测口径**  
12 项共 67,426 条，是在看过结果后选出的子集。表中各项沿用同一次 46 层全量复测，按基准等权平均。复测在加载时展开专家，公开的 422 GB 实体权重尚未另跑全套。InfiX 本地成绩已包含判分修正和首答空白修复。两项代码测试的生成上限均为 512 个词元，InfiX 有 60 道触及上限。论文列取自原作者，复测条件与原论文可能不同。

<details>
<summary>报告复核说明 · 代码与数字</summary>

图 2b 展示了未使用变量的逻辑。以[源码](https://github.com/sgl-project/sglang/blob/e96e96757018ce842d570781ec8312f8c470493b/python/sglang/srt/models/step3p5.py#L912-L929)为准，实际查表用的是 `actual_param_name`，传给加载器的参数还包括 `name`。两处都没有读取 `fake_weight_name`。

分词器的新增词元列表有 1,283 条，其中 3 条沿用已有编号，实际新增 1,280 个位置。按 InfiX 的 1,280 行输入向量长度中位数复算，表 3 和图 4 中的 User、EOT 约为 3,137 倍和 2,740 倍，原稿写作 3,075 倍和 2,750 倍。图 4b 三款 DeepSeek 的参照值实际取第 5 百分位，与方法部分写的中位数不同。以上不影响评测分数。

</details>

---

## 推理指南

本模型接收一段文字，续写后面的内容。请直接传入文本。**两条路径任选其一**。给应用提供接口用 SGLang，在程序里直接取词元用 Transformers。

### 硬件与必装软件

| 用途 | 准备工作 |
| :--- | :--- |
| 下载与校验 | Python 3、`hf` 命令行工具。124 个 BF16 权重分片共 422.16 GB。磁盘需留出超过 423 GB 的可用空间，镜像和缓存另计。 |
| 路径一 · SGLang | Linux 单机，参考配置为 8 张 H800。安装 NVIDIA 驱动、Docker、NVIDIA Container Toolkit、Bash 和 curl。启动脚本使用指定镜像，主机无需另装 SGLang。 |
| 路径二 · Transformers | 支持 BF16 的 PyTorch 环境、`transformers==4.57.6`、Accelerate 和 Safetensors。除权重外，显存和内存还要容纳激活及上下文缓存。 |

### 下载并校验

在源码仓库根目录执行。下面的命令把固定版本的完整模型下载到**独立目录**。请保留下载包中的说明文件和校验清单，后面的命令都在这个模型目录执行。

```bash
python3 -m pip install -U huggingface_hub
model_dir="$(mktemp -d ../Zero-Dollar-V1-Base-weights.XXXXXXXX)" &&
hf download modelcracker/Zero-Dollar-V1-Base \
  --revision c7a48d78432bdf156cbdbafcd34f10be959f6772 \
  --local-dir "$model_dir" &&
cd "$model_dir" &&
python3 verify.py
```

看到 `Zero-Dollar-V1-Base release OK` 表示索引、124 个分片的大小和清单中的小文件校验通过。要逐字节校验全部权重，执行 `python3 verify.py --sha256`，会读取约 422 GB。

### 路径一　启动 SGLang 服务

先审阅[启动脚本](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/serve.sh)和[定制路由](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/runtime/expansion.py)。脚本会重新校验文件，并在首次启动时拉取固定版本的容器镜像。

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
  -d '{"model":"Zero-Dollar-V1-Base","prompt":"法国的首都是","max_tokens":12,"temperature":0}'
```

返回结果中 `choices[0].text` 是新增文字。服务只映射到本机端口 30000。脚本采用 BF16、张量并行 8、专家并行 4，上下文上限为 8,192 个词元，同时运行的请求上限为 64。

### 路径二　在 Python 中直接续写

在与显卡驱动匹配的 PyTorch 环境中安装依赖。请先阅读[模型实现](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/modeling_accord.py)。`trust_remote_code=True` 会执行模型包内的定制代码，用来还原各层不同的专家数量和调用规则。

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
| 基座权重、扩容权重与原创扩容代码 | [MIT](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/LICENSE) | [智谱 GLM-4.5-Air-Base 固定版本](https://huggingface.co/zai-org/GLM-4.5-Air-Base/tree/888c873d4eca81f28d0ef420aa2d96457c28b959)，由 Model Cracker 团队扩容 |
| [推理适配文件](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/runtime/glm4_moe.py) | [Apache-2.0](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/LICENSE-SGLang) | [SGLang 团队的上游实现](https://github.com/sgl-project/sglang/blob/e96e96757018ce842d570781ec8312f8c470493b/python/sglang/srt/models/glm4_moe.py) |

参数量包含嵌入、输出头和路由偏置，不含辅助多词元预测模块。本项目由 Model Cracker 团队独立发布，与智谱及 InfiX 团队无隶属关系。

**联系团队**　[modelcracker2000@gmail.com](mailto:modelcracker2000@gmail.com)

---

## 引用本报告

**模型名称**　如果你搜的是“InfiniX V1 209B”，这份报告研究的模型在官方仓库写作 [InfiX-ai/InfiX-V1-base](https://huggingface.co/InfiX-ai/InfiX-V1-base)。Zero-Dollar-V1-Base 是我们用智谱基座做的独立对照。

> Model Cracker Team. 《InfiX-V1-Base：抄来的零件，拼成的四不像，冒充的基座》[R/OL]. 2026 年 12 月 20 日，16 页。

正文中可写作 **（Model Cracker Team，2026）**。引用具体数据时，请在括号内注明表号或页码。

### BibTeX

```bibtex
@techreport{ModelCracker2026InfiXZH,
  author      = {{Model Cracker Team}},
  title       = {{InfiX-V1-Base：抄来的零件，拼成的四不像，冒充的基座}},
  institution = {Model Cracker Team},
  type        = {技术报告},
  year        = {2026},
  month       = dec,
  date        = {2026-12-20},
  langid      = {chinese},
  url         = {https://modelcracker.github.io/Zero-Dollar-V1-Base/InfiX-V1-Base-%E6%8A%84%E6%9D%A5%E7%9A%84%E9%9B%B6%E4%BB%B6%EF%BC%8C%E6%8B%BC%E6%88%90%E7%9A%84%E5%9B%9B%E4%B8%8D%E5%83%8F%EF%BC%8C%E5%86%92%E5%85%85%E7%9A%84%E5%9F%BA%E5%BA%A7.pdf}
}
```
