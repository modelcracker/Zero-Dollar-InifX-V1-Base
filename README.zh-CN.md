<p align="center"><img src="https://raw.githubusercontent.com/modelcracker/Zero-Dollar-V1-Base/main/ModelCracker-avatar.png" width="84" height="84" alt="Model Cracker"></p>

<h1 align="center">Zero-Dollar-V1-Base</h1>

## InfiX-V1-Base：抄来的零件，拼成的四不像，冒充的基座

**[研究报告 · PDF · 16 页](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/InfiX-V1-Base-%E6%8A%84%E6%9D%A5%E7%9A%84%E9%9B%B6%E4%BB%B6%EF%BC%8C%E6%8B%BC%E6%88%90%E7%9A%84%E5%9B%9B%E4%B8%8D%E5%83%8F%EF%BC%8C%E5%86%92%E5%85%85%E7%9A%84%E5%9F%BA%E5%BA%A7.pdf)**　 · 　[Hugging Face 权重](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base)　 · 　[推理指南](#推理指南)　 · 　[引用](#引用本报告)　 · 　[en](https://github.com/modelcracker/Zero-Dollar-V1-Base)

> **“它不是从零预训练的，而是抄出来的。”**  
> —— Model Cracker Team，报告摘要

**四家模型的零件，怎么拼成了一个 209B 基座？** InfiX 沿用了 **DeepSeek-V4** 的分词文件和对话协议。权重加载程序里，连续 18 行与 **阶跃 Step-3.5** 逐字节相同，连一个从没用过的变量也在。滑窗注意力的头维对上了 **小米 MiMo-V2.5**，单个专家的矩阵尺寸则与 **智谱 GLM-4.5-Air** 一致。

**首发代码为什么读不了自己的权重？** 滑窗层的每个头存了 128 个数，首发的 Transformers 代码却要读 192 个。30 个滑窗层，**60 处尺寸冲突**。后续版本修正了这个错误。

**“冒充的基座”指什么？** 报告作者指控，InfiX 把后训练数据混进预训练来抬高榜单成绩，发布前又删掉了聊天模板。检验这个指控，先看一份只有 **801 字节**的配置文件，再看模型怎样读写工具调用和推理标签。

**100 万美元的模型，代码打不过 0 美元的？** [InfiX 论文](https://arxiv.org/abs/2611.41324)给出的训练算力成本约为 **100 万美元**。我们把智谱已经预训练好的基座扩到 211B，**追加训练花费 0 美元**。本地同题实测，Zero-Dollar-V1-Base 在 HumanEval+ 上多通过 13 道，在 MBPP+ 上多通过 24 道，分别领先 **7.93 分**和 **6.35 分**。

---

### 01　抄来的零件在哪里？四家模型逐项对照

| 一句话经过的环节 | 公开参照 | 对照结果 |
| :--- | :--- | :--- |
| 把文字切成词元 | DeepSeek-V4 | 两份分词文件逐字节相同。127,741 条合并规则顺序一致，最后一步都把“屋”和“檐”合成“屋檐”。 |
| 识别对话和工具调用 | DeepSeek-V4 | 官方推理容器调用 V4 对话编码器，并把工具调用和推理解析接到 `DeepSeekV4Detector`。 |
| 决定每层读附近还是读全文 | 阶跃 Step-3.5-Flash | 第 0 至 40 层逐层吻合。712 个权重名称中，654 个相同，连少了一个字母的 `share_expert` 也一致。 |
| 读取局部窗口 | 小米 MiMo-V2.5-Base | 查询和键每头 192 维，值每头 128 维。滑窗层用 8 个键值头，全局层用 4 个。 |
| 让专家加工每个词元 | 智谱 GLM-4.5-Air-Base | 单个专家由三张矩阵组成，两个维度为 4,096 和 1,408，共 17,301,504 个参数。 |

分词文件可以逐字节验，程序调用可以追到行号。最后两项对上的是规格。把这几类证据分开，就能看出哪一处可以直接说“沿用了现成代码”。

[查看各模型的分词文件比对图](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/917940d8526c4cfc1c4715294d250491a4d81284/assets/zh/fig01_tokenizer_matrix.png)

### 02　哪里拼错了？一个没用的变量，60 处尺寸错误

两家都用 SGLang，相同的框架自然会带来相同的代码。我们拿同一版本的 **345 个模型实现**作对照，每次比连续 8 行。InfiX 与阶跃重合的 383 行中，172 行在其他实现里也能找到。去掉这些，**还有 211 行只与阶跃相同**。排第二的 MiMo-V2 只有 12 行。

![同一版本中 345 个模型实现的重合行数，以及两份加载代码中未被读取的变量](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/917940d8526c4cfc1c4715294d250491a4d81284/assets/zh/fig02_code_scan.png)

在那段完全相同的 18 行代码中，阶跃第 916 行、InfiX 第 1162 行都创建了 `fake_weight_name`。**两边都给要加载的权重起了个新名字，下一行又都拿旧名字 `name` 去找。这个新名字在两份文件里一次也没被读过。**

装配时还留下了一组可以直接验算的错误。8 个头，每头存 128 个数，文件里就有 **1,024** 行。InfiX 首发的 Transformers 程序按每头 192 个数预留了 **1,536** 行。连同输出投影，每个滑窗层错两处，30 层共 **60 处**。这个问题见于首发快照 `54f4a8d`，后续快照 `56ab5be` 已修正。

![注意力层序、权重命名、首发程序的投影尺寸与专家规格逐项对照](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/917940d8526c4cfc1c4715294d250491a4d81284/assets/zh/fig03_structure.png)

### 03　“冒充的基座”之争，先看这 801 字节

[InfiX 模型卡](https://huggingface.co/InfiX-ai/InfiX-V1-base)称模型未经指令微调。报告第 4 节对此提出异议。

**空模板从哪里来？** 聊天模板告诉程序，用户说完一句话，接下来该怎样标出助手的回答。InfiX 发布时没有提供可用的聊天模板。报告还发现，存放这项设置的 `tokenizer_config.json` 只有 **801 字节**，与 DeepSeek-V4 Flash 和 Pro 两款基座的对应文件逐字节相同。

这份文件能证明发布时的状态。要证明发布前特意删过模板，得找到一份曾经带有模板的早期版本或相应的修改记录。

**词典里有一个工具标记，模型就用它训练过吗？** 复制词典就能带走 `|DSML|` 这个标记。因此，报告又查了模型读入它时使用的那一行参数。表 3 中，这行向量的长度约为 InfiX 自身保留行中位数的 **2,009 倍**。同一个标记在两款 DeepSeek-V4 基座上都靠近各自的参考值。各模型的参考值不同，这个倍数不能用来比较训练次数。

**再看模型写出的词。** InfiX 输出层的 1,280 个保留位置中，两个最突出的词恰好是推理的起止标签 `<think>` 和 `</think>`。

<p align="center"><img src="https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/917940d8526c4cfc1c4715294d250491a4d81284/assets/zh/fig05_lmhead_distribution.png" width="590" alt="输出层中推理起止标签与其余保留位置的对照"></p>

这里有个可以检验解释的对照。把起始标签的向量长度除以各自保留行的中位数，InfiX 是 **1.353 倍**，DeepSeek-V4 Flash 和 Pro 两款基座分别是 **1.595 倍**和 **1.470 倍**。两款基座同样出现这个现象。要区分普通预训练、蒸馏和指令微调，仍需追到具体的训练数据与阶段记录。

**代码复用可以定位到第几行。训练起点、删改动作和动机，需要另外的证据。**

### 04　不追加训练，把智谱的 106.85B 扩到 211.08B

如果把一个占 10% 权重的专家复制一份，让两份各占 5%，参数变多了，它们合起来给出的答案却没变。**真正能改变答案的，是谁有机会参与计算。**

我们以已经预训练的[智谱 GLM-4.5-Air-Base](https://huggingface.co/zai-org/GLM-4.5-Air-Base)为起点，保留全部 46 层。在 45 个稀疏层里增加 6,020 个专家副本，得到 11,780 个路由专家槽位，并扩展了首个稠密层的部分通道。

每个词元先选出前八名。第八名稳稳领先，就让副本平分已有份额。第八、第九名接近时，后面三到四位候选可以分到**第八名自身份额的最多四分之一**。每个稀疏层调用 11 或 12 个路由槽位，另有一个共享专家。[查看路由实现](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/runtime/expansion.py) · [查看逐层配置](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/accord.json)

**零美元指这次扩容没有追加训练，梯度更新为零。** 智谱已经完成了基座预训练。工程、存储和推理仍有成本。

### 同一版模型，哪几项赢了，整体差多远？

| 评测 | InfiX 论文 | InfiX 本地复测 | Zero-Dollar-V1-Base | 相对本地 InfiX |
| :--- | ---: | ---: | ---: | ---: |
| HumanEval+ · 164 题 | 84.76 | 67.07 | **75.00** | **+7.93** |
| MBPP+ · 378 题 | 77.78 | 61.90 | **68.25** | **+6.35** |
| 选取的 12 项 · 67,426 条 | 85.70 | 81.92 | 80.18 | −1.74 |
| 全部 23 项 · 141,109 条 | 80.59 | 79.31 | 73.52 | −5.79 |

![两项代码测试、选取的十二项与全套二十三项成绩对比](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/917940d8526c4cfc1c4715294d250491a4d81284/assets/zh/fig06_zero_dollar_vs_infix.png)

**代码题上，模型多通过了 37 道。** HumanEval+ 是 123 对 110，MBPP+ 是 258 对 234。放回 23 项，InfiX 领先 5.79 分。这 37 道题回答了一个具体问题。把一个现成基座扩到同等规模，在这两套代码题上，零追加训练也能领先。要判断 InfiX 的整体优势来自哪次训练或哪项设计，还要做逐项对照。

**读表说明**  
12 项是在看过结果后选出的子集。表中各项沿用同一次 46 层全量复测，按基准等权平均。复测在加载时展开专家，公开的 422 GB 实体权重尚未另跑全套。InfiX 本地成绩已包含判分修正和首答空白修复。两项代码测试的生成上限均为 512 个词元，InfiX 有 60 道触及上限。论文列取自原作者，复测条件与原论文可能不同。

<details>
<summary>原版报告的数字复核说明</summary>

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
  --revision 432c19fbe64b30dfbbd27af6b2b95db71d7f4e55 \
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
  url         = {https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/blob/b62d9fc20d7d55757ee4219810f7f18f9a4ce528/InfiX-V1-Base-%E6%8A%84%E6%9D%A5%E7%9A%84%E9%9B%B6%E4%BB%B6%EF%BC%8C%E6%8B%BC%E6%88%90%E7%9A%84%E5%9B%9B%E4%B8%8D%E5%83%8F%EF%BC%8C%E5%86%92%E5%85%85%E7%9A%84%E5%9F%BA%E5%BA%A7.pdf}
}
```
