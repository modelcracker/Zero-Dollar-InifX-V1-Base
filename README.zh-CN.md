# [![InfiX-V1-Base：抄来的零件，拼成的四不像，冒充的基座](https://modelcracker.github.io/Zero-Dollar-V1-Base/report-cover-zh.png)](https://modelcracker.github.io/Zero-Dollar-V1-Base/zh.html)

<p align="center"><a href="https://github.com/modelcracker/Zero-Dollar-V1-Base">en</a>　<a href="https://modelcracker.github.io/Zero-Dollar-V1-Base/zh.html">研究网站</a>　<a href="https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/InfiX-V1-Base-%E6%8A%84%E6%9D%A5%E7%9A%84%E9%9B%B6%E4%BB%B6%EF%BC%8C%E6%8B%BC%E6%88%90%E7%9A%84%E5%9B%9B%E4%B8%8D%E5%83%8F%EF%BC%8C%E5%86%92%E5%85%85%E7%9A%84%E5%9F%BA%E5%BA%A7.pdf">论文 PDF</a>　<a href="https://huggingface.co/modelcracker/Zero-Dollar-V1-Base">模型权重</a>　<a href="#推理指南">推理</a>　<a href="#引用本报告">引用</a></p>

**100 万美元，从零训出一个 209B 的一线基座。** [InfiX 团队](https://infix.io/news/infix-v1-launch)说，凭这笔训练算力预算，InfiX-V1-Base 的平均分超过了 DeepSeek-V4-Flash-Base 和小米 MiMo-V2.5-Base。

拆开公开文件，我们认出了四家。DeepSeek 的分词词典，一个字节没变。阶跃星辰的加载代码，连没用的那一行也留着。注意力的尺寸对上了小米，专家的尺寸对上了智谱。可这些零件拼到一起，**首发的 Transformers 程序连自己的权重都读不进来。**

更值得追问的是“基座”这两个字。同样 128 道题，换个问法和判分方式，InfiX 从落后 11 道变成领先 29 道。一个模型有多会答题，和它有多熟悉考法，榜单分得开吗？

我们最后做了一件最直接的事。拿智谱已经训好的基座，重组专家，**追加训练 0 美元**。得到的 **Zero-Dollar-V1-Base** 在两套代码题上比 InfiX 净多通过 37 道。事后选出的 12 项平均只差 1.74 分，全部 23 项则由 InfiX 领先 5.79 分。

**本仓库**　[逐层配置](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/accord.json) · [路由实现](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/runtime/expansion.py) · [完整权重，422.16 GB](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/tree/main)

## 一　抄来的零件 · 四家开源，拼成一个

“屋檐”两个字，能看出多少东西？

翻到 InfiX 和 DeepSeek 分词表的最后一条合并规则，两边都把“屋”和“檐”拼成“屋檐”，编号 127999。阶跃的最后一个词也是“屋檐”。单看这两个字，谁也认不出来。

再把整本词典摊开。**127,741 条合并规则，条条同序。** 6,367,146 字节的分词文件，连同旁边 801 字节的配置文件，逐字节比对，和 DeepSeek-V4 两款基座完全一致。

从词典再往前走一步。把用户和模型的几轮对话编排好，送进模型，InfiX 用的是谁的程序？看官方推理镜像里的这一行改动。

```diff
- if spec == "dsv4":
+ if spec in ("dsv4", "infix_v1"):
```

把 `infix_v1` 加进条件，启用对话适配时就能直接调用 DeepSeek-V4 的编码器。镜像里还有两处注册，分别把工具调用和推理标记交给 V4 的解析器。

| 公开模型 | 在 InfiX 中找到了什么 |
| :--- | :--- |
| **DeepSeek-V4 Flash 和 Pro** | 分词文件逐字节相同，对话服务直接调用 V4 的代码。 |
| **阶跃 Step-3.5-Flash** | 前 41 层在哪些位置读全文、哪些位置只看附近 512 个词元，顺序完全一致。每个稀疏层都有 288 个路由专家和 1 个共享专家。 |
| **小米 MiMo-V2.5-Base** | 局部注意力里，查询和键每头 192 维，值每头 128 维。局部层用 8 个键值头，全局层用 4 个。 |
| **智谱 GLM-4.5-Air-Base** | 在 7 个家族的 35 个模型中，只有它对上了单个专家三张矩阵的尺寸。两个维度为 4,096 和 1,408，每个专家 17,301,504 个参数。 |

[分词文件对照图](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/0e8ef896a9f5c3cddf2111db99a5f6cd1a65f2c4/assets/zh/fig01_tokenizer_matrix.png) · [报告表 1](https://modelcracker.github.io/Zero-Dollar-V1-Base/InfiX-V1-Base-%E6%8A%84%E6%9D%A5%E7%9A%84%E9%9B%B6%E4%BB%B6%EF%BC%8C%E6%8B%BC%E6%88%90%E7%9A%84%E5%9B%9B%E4%B8%8D%E5%83%8F%EF%BC%8C%E5%86%92%E5%85%85%E7%9A%84%E5%9F%BA%E5%BA%A7.pdf#page=3) · [InfiX 分词文件](https://huggingface.co/InfiX-ai/InfiX-V1-base/blob/56ab5beef8262ce33f74102531ecabdea1ae3fb2/tokenizer.json) · [DeepSeek 对照文件](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base/blob/8855555deef230a27a21a8d6f294b7b7497759b6/tokenizer.json)

同一套程序可以拿来训练全新的权重，同样大的矩阵也可以填入完全不同的数字。要看代码究竟沿用了多少，先看最没理由雷同的地方。

## 二　拼成的四不像 · 死变量、错别字、60 处报错

阶跃的加载程序给一块权重起了个新名字 `fake_weight_name`，查找权重却用另一个名字 `actual_param_name`。刚起的名字就这么废了。**到了 InfiX，连这一步都原样保留。**

![两段权重加载代码逐行对照，第五行都给一个从未读取的变量赋值](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/main/loader-comparison.png)

阶跃第 912–929 行，正好对应 InfiX 第 1158–1175 行。**连续 18 行，连空格和换行都一样。** 看图中第五行，两边给同一个没用过的变量起了同一个名字。

两家都用 SGLang，会不会只是框架自带？我们拿同一版本的 345 个实现文件逐一比对，只统计连续至少 8 行的重合。InfiX 有 383 行和阶跃相同，扣掉其他实现也有的 172 行，**还剩 211 行只和阶跃相同**。排第二的小米 MiMo-V2 只有 12 行。

[阶跃原代码](https://github.com/sgl-project/sglang/blob/e96e96757018ce842d570781ec8312f8c470493b/python/sglang/srt/models/step3p5.py#L912-L929) · [逐文件比对数据](https://modelcracker.github.io/Zero-Dollar-V1-Base/zh.html#data)

程序之外，权重文件也留下了线索。InfiX 的 712 个权重名称里，654 个能和阶跃逐字对上。比如“共享专家”，常见写法是 `shared_expert`，两家偏偏都少了个 `d`，写成 `share_expert`。

**真正让首发版加载失败的，是另一处细节。** 回看小米那一行，192 和 128 各有各的用处。首发版 Transformers 程序（`54f4a8d`）混用了这两个数。文件里有 8 × 128 = 1,024 行，它却要读 8 × 192 = 1,536 行。输出投影也受影响。30 层，每层两处，合计 **60 处尺寸不匹配**。[后续版本已经修正](https://huggingface.co/InfiX-ai/InfiX-V1-base/blob/56ab5beef8262ce33f74102531ecabdea1ae3fb2/modeling_infix_v1.py#L222)。

![四个模型的层序、注意力宽度、专家尺寸与首发加载错误](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/0e8ef896a9f5c3cddf2111db99a5f6cd1a65f2c4/assets/zh/fig03_structure.png)

## 三　“冒充的基座”？同样 128 道题，换种考法谁领先？

到这里，我们知道了谁的程序在读权重。要问模型自己读过什么，还得回到第一节那本词典。

词典里有工具调用标记 `｜DSML｜`，复制文件就能得到。**可模型读到这个标记时用的那一行数字，存放在权重里。**

**读入。** 在 DeepSeek-V4 的两款基座里，这个标记的向量长度落在保留词中很低的位置，到了 DeepSeek-V4.1-Flash，明显升高。InfiX 里同一行长约 0.873，而它自己 1,280 个保留位置的中位数只有 0.000434。相差约 **2,009 倍**。这个倍数反映它在模型内部有多突出，不能换算成训练中出现的次数。

**写出。** 再看模型预测下一个词时用的权重。1,280 个保留位置里，向量长度高出中位数 30% 以上的恰好两个，`<think>` 和 `</think>`。DeepSeek 的基座里，起始标记也很突出。光凭一个标记给模型定性，很容易误判。

**把题交给模型。** 我们用同一批 WinoGrande 新题和同样三道例题，考了两次。一次把例题写成完整句子，正式题分别填入两个候选词，看哪种填法让后半句更自然（按后续词元的平均对数概率打分）。另一次把例题和考题都写成选择题，让模型直接写 A 或 B。

| 同一批 128 题 | InfiX 答对 | 早期 42 层智谱对照答对 | InfiX 净胜 |
| :--- | ---: | ---: | ---: |
| 比较填词后的句子 | 97 | 108 | −11 道 |
| 要求直接写 A 或 B | 114 | 85 | +29 道 |

**从落后 11 道到领先 29 道，胜负翻了过来。** 题目和权重都没变。换了示例格式和判分方式，InfiX 多答对 17 道，对照少答对 23 道。这组实验用的是早期 42 层版。

**那张空白的聊天模板呢？** [InfiX 模型卡](https://huggingface.co/InfiX-ai/InfiX-V1-base)写着未经指令微调，发布时也没附聊天模板。翻到[原论文第 5.1.2 节](https://arxiv.org/pdf/2611.41324v3#page=18)，作者明确写到，中期训练数据包含一连串工具调用及其返回结果。一个基座完全可以没有聊天模板，却早已见过工具怎样被调用。仅凭公开文件，无法确定它曾删过模板或做过指令微调。

为什么这件事关系到那 100 万美元？[原论文表 4](https://arxiv.org/pdf/2611.41324v3#page=25)的 23 项里，有 10 项先示范怎样一步步推理，再让模型作答。作者把基准均分和训练算力代入公式，拟合出[约为第二名 8 倍的单位算力智能](https://arxiv.org/pdf/2611.41324v3#page=26)。

**如果换一种考法就能换一个赢家，这个“8 倍”对考法有多敏感？** 128 道题揭示了这个问题。要量出它对全榜的影响，还得在那 10 项上分别做对照。

[输入权重对照](https://modelcracker.github.io/Zero-Dollar-V1-Base/InfiX-V1-Base-%E6%8A%84%E6%9D%A5%E7%9A%84%E9%9B%B6%E4%BB%B6%EF%BC%8C%E6%8B%BC%E6%88%90%E7%9A%84%E5%9B%9B%E4%B8%8D%E5%83%8F%EF%BC%8C%E5%86%92%E5%85%85%E7%9A%84%E5%9F%BA%E5%BA%A7.pdf#page=7) · [输出权重分布](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/0e8ef896a9f5c3cddf2111db99a5f6cd1a65f2c4/assets/zh/fig05_lmhead_distribution.png) · [同题实验](https://modelcracker.github.io/Zero-Dollar-V1-Base/InfiX-V1-Base-%E6%8A%84%E6%9D%A5%E7%9A%84%E9%9B%B6%E4%BB%B6%EF%BC%8C%E6%8B%BC%E6%88%90%E7%9A%84%E5%9B%9B%E4%B8%8D%E5%83%8F%EF%BC%8C%E5%86%92%E5%85%85%E7%9A%84%E5%9F%BA%E5%BA%A7.pdf#page=9)

## 四　0 美元的模型 · 代码反超，核心基准紧咬

回到四家模型里的最后一家。智谱的专家和 InfiX 的专家一样大。那就直接拿[智谱已经训好的 GLM-4.5-Air-Base](https://huggingface.co/zai-org/GLM-4.5-Air-Base)，把它扩到 211B，在第一次梯度更新前停下。

复制一个专家，把原本 10% 的发言权拆成两份 5%，算出来的结果不会变。**真正能改变答案的，是让原本排在门外的专家也有机会发言。**

我们保留全部 46 层，给 45 个稀疏层增加 6,020 份专家副本。每读一个词元，路由器重新排一次名。第八名稳稳领先，原来的分配照旧。第九名紧追，第八名就从自己的份额里最多让出四分之一，分给紧随其后的三到四位候选。

**这就是 Zero-Dollar-V1-Base，106.85B 扩到 211.08B，追加训练 0 步。** 智谱已完成原始预训练，工程、存储和推理照常花钱。[路由实现](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/runtime/expansion.py) · [逐层配置](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/accord.json)

### 把论文分数和同题实测分开看

第一列分数来自 InfiX 论文。最后一列只算本地同题的分差，正数代表 Zero-Dollar 领先。

| 评测 | InfiX 论文 | InfiX 本地 | Zero-Dollar 本地 | 本地分差 |
| :--- | ---: | ---: | ---: | ---: |
| HumanEval+ | 84.76 | 67.07 | **75.00** | **+7.93** |
| MBPP+ | 77.78 | 61.90 | **68.25** | **+6.35** |
| TriviaQA | 84.48 | 85.69 | 84.99 | −0.70 |
| GPQA-Diamond | 60.61 | 48.48 | 39.90 | −8.59 |
| 事后选出的 12 项 | 85.70 | 81.92 | 80.18 | −1.74 |
| 全部 23 项 | 80.59 | **79.31** | 73.52 | **−5.79** |

**先看两套代码题。** HumanEval+ 共 164 道，Zero-Dollar 通过 123 道，InfiX 通过 110 道。MBPP+ 共 378 道，分别通过 258 道和 234 道。多过 13 道，再多过 24 道，合计 **37 道**。两项都超过了我们实测的 InfiX，均低于它的论文分数。

**再把范围放大。** 事后选出的 12 项覆盖 67,426 条，双方只差 1.74 分。把中文考试、高难度推理和数学等项目也算进来，完整 23 项共 141,109 条，差距拉到 5.79 分。

![论文图 6，12 项中 InfiX 公布成绩、双方本地实测及其分差](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/0e8ef896a9f5c3cddf2111db99a5f6cd1a65f2c4/assets/zh/fig06_zero_dollar_vs_infix.png)

> **100 万美元到底买到了什么？** InfiX 在整套评测上有实实在在的优势，尤其是中文考试和高难度推理。可如果任务是写出能通过测试的短函数，我们会先拿现成的智谱基座重组专家。两套完整代码题，追加训练一分钱没花，已经多过了 37 道。

**评测口径**  
每项基准权重相同。Zero-Dollar 各项都取自同一次 46 层全量复测，加载时展开专家。公开的 422 GB 实体权重尚未另跑全套。InfiX 本地分数包含判分和首答空白修复。两项代码测试生成上限同为 512 个词元，InfiX 有 60 道触及上限。论文列取自[作者表 4](https://arxiv.org/pdf/2611.41324v3#page=25)，12 项均分由我们重算。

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
  --revision a406747d80808164fddb8e115caf205702efb323 \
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
