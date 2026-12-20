<p align="center"><img src="https://raw.githubusercontent.com/modelcracker/Zero-Dollar-V1-Base/main/ModelCracker-avatar.png" width="84" height="84" alt="Model Cracker"></p>

<h1 align="center">Zero-Dollar-V1-Base</h1>

## InfiX-V1-Base: Copied, Botched, Disguised

**[Research report · 18-page PDF](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/InfiX-V1-Base-Copied-Botched-Disguised.pdf)**　 · 　[Hugging Face weights](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base)　 · 　[Run the model](#inference-guide)　 · 　[Cite](#citation)　 · 　[中文](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/README.zh-CN.md)

> **“It was not pretrained from scratch. It was copied.”**  
> — Model Cracker Team, executive summary

**How did parts from four models end up in one 209B base?** InfiX uses the tokenizer files and chat protocol from **DeepSeek-V4**. Its weight loader shares 18 consecutive lines with **StepFun’s Step-3.5**, byte for byte, including a variable neither program ever reads. The sliding-window attention dimensions match **Xiaomi MiMo-V2.5**. The expert matrices match **Zhipu GLM-4.5-Air** in size.

**The first release stumbled over its own weights.** In the sliding-window layers, the checkpoint stored 128 values per head. The Transformers code expected 192. Across 30 local layers, that left **60 shape mismatches**. A later release fixed them.

**What does “Disguised” mean?** The report alleges that InfiX mixed post-training data into pretraining to raise benchmark scores, then removed the chat template before release. We examine that claim through an **801-byte** configuration file and the weights used to read and write tool calls and reasoning tags.

**A million-dollar model beaten on code by a zero-dollar one?** [InfiX reports](https://arxiv.org/abs/2611.41324) about **&#36;1 million** in training compute. We expanded Zhipu’s pretrained GLM base to 211B with **&#36;0 in additional training**. In local tests, Zero-Dollar-V1-Base passed 13 more tasks on HumanEval+ (**+7.93 points**) and 24 more on MBPP+ (**+6.35 points**).

---

### 01　Copied? Four component comparisons

| What the model does | Public reference | What matches |
| :--- | :--- | :--- |
| Split a sentence into tokens | DeepSeek-V4 | Two files match byte for byte. All 127,741 merge rules are in the same order, ending with the same Chinese word for eaves. |
| Parse messages and tool calls | DeepSeek-V4 | The official container calls the V4 chat encoder and registers both tool and reasoning parsers with `DeepSeekV4Detector`. |
| Choose between local and global attention | Step-3.5-Flash | Every choice matches across layers 0–40. Of 712 tensor names, 654 match, including the unusual spelling `share_expert`. |
| Read a local window | Xiaomi MiMo-V2.5-Base | Queries and keys have 192 dimensions per head, values 128. Local layers have eight key/value heads and global layers four. |
| Process a token with experts | Z.ai GLM-4.5-Air-Base | Each expert contains three matrices with dimensions 4,096 and 1,408, for exactly 17,301,504 parameters. |

You can compare the files byte for byte and trace each call to a line of code. The last two rows tell us which parts have the same dimensions. That distinction matters when tracing what was reused.

[Compare tokenizer files across model releases](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/917940d8526c4cfc1c4715294d250491a4d81284/assets/en/fig01_tokenizer_matrix.png)

### 02　Botched assembly. One unused variable and 60 mismatches

Both projects use SGLang. To account for code shared across the framework, we compared windows of eight consecutive lines across **345 model implementations** from one revision. InfiX shared 383 lines with Step. Other implementations also contained 172 of those lines. **That left 211 lines matching Step alone.** The runner-up, MiMo-V2, had 12.

![Line matches across 345 implementations and the unused variable in both loaders](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/917940d8526c4cfc1c4715294d250491a4d81284/assets/en/fig02_code_scan.png)

In the 18-line match, Step creates `fake_weight_name` on line 916 and InfiX on line 1162. Both loaders then use the old `name`. A shared task explains why two programs might take similar steps. **An identical step that serves no purpose makes the case for code reuse much stronger.**

The initial InfiX release also had a separate integration error in its Transformers code. Eight heads storing 128 values each require **1,024** rows. The loader expected 192 values per head, or **1,536** rows. Counting the output projection, two shapes disagreed in each of 30 local layers. That makes **60 mismatches** in the initial snapshot `54f4a8d`. The later snapshot `56ab5be` corrected them.

![Layer order, weight names, the original shape mismatches and expert dimensions](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/917940d8526c4cfc1c4715294d250491a4d81284/assets/en/fig03_structure.png)

### 03　Disguised as a base model? Start with 801 bytes.

[The InfiX model card](https://huggingface.co/InfiX-ai/InfiX-V1-base) says the model received no instruction tuning. Section 4 of the report disputes that account.

**Where did the empty template come from?** A chat template tells software how to mark the end of a user’s message and the start of an assistant’s reply. InfiX shipped without a usable chat template. The report also records an important detail about the file that carries this setting. All **801 bytes** of `tokenizer_config.json` match the corresponding files in the DeepSeek-V4 Flash and Pro base releases.

That comparison establishes what shipped. To establish that someone deliberately removed a template, we would need an earlier version that contained one or a record of the change.

**Does a tool marker in the vocabulary tell us how the model was trained?** Copying a tokenizer brings along markers such as `|DSML|`. The report goes one step further and examines the weights used to read that marker. In Table 3, its input vector measures about **2,009 times** the median length of InfiX’s own reserved rows. In both DeepSeek-V4 base checkpoints it sits near each model’s reference level. The denominators differ. These ratios cannot tell us how often each model saw a token.

**What about the tokens the model writes?** Across 1,280 reserved output rows in InfiX, the two most prominent tokens mark the start and end of a reasoning trace, `<think>` and `</think>`.

<p align="center"><img src="https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/917940d8526c4cfc1c4715294d250491a4d81284/assets/en/fig05_lmhead_distribution.png" width="590" alt="Output row lengths for reasoning markers and other reserved tokens"></p>

A useful control is to divide the opening tag’s row length by each model’s own median for reserved rows. The result is **1.353** for InfiX, **1.595** for DeepSeek-V4 Flash Base and **1.470** for Pro Base. Both base models show the same pattern. Identifying the training stage responsible would require data and records from pretraining, distillation or instruction tuning.

**Code reuse can be traced to a line number. The starting checkpoint, a deliberate deletion and the motive behind it each require separate evidence.**

### 04　From 106.85B to 211.08B with zero additional training

Take an expert with 10% of the vote. Copy it and give each copy 5%. The parameter count rises, yet the two copies still cast the same vote. **What can change an answer is which other experts get a say.**

We started with the pretrained [GLM-4.5-Air-Base](https://huggingface.co/zai-org/GLM-4.5-Air-Base) from Z.ai and kept all 46 layers. We added 6,020 expert copies across 45 sparse layers, bringing the total to 11,780 routed slots, and expanded part of the first dense layer.

Each token starts with eight leading experts. When eighth place has a clear lead, copies split existing contributions. When eighth and ninth are close, the next three or four candidates can receive **up to one quarter of the eighth expert’s own share**. Each sparse layer calls 11 or 12 routed slots plus a shared expert. [Routing implementation](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/runtime/expansion.py) · [Layer schedule](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/accord.json)

**Zero dollars refers to additional training for this expansion.** We took zero gradient steps. Z.ai had already pretrained the base model. Engineering, storage and inference still incur costs.

### One fixed model. Where did it win, and by how much?

| Benchmark | InfiX paper | InfiX local | Zero-Dollar-V1-Base | Gap vs local InfiX |
| :--- | ---: | ---: | ---: | ---: |
| HumanEval+ · 164 tasks | 84.76 | 67.07 | **75.00** | **+7.93** |
| MBPP+ · 378 tasks | 77.78 | 61.90 | **68.25** | **+6.35** |
| Selected 12 · 67,426 records | 85.70 | 81.92 | 80.18 | −1.74 |
| All 23 · 141,109 records | 80.59 | 79.31 | 73.52 | −5.79 |

![Scores on the selected twelve benchmarks and the full suite of twenty-three](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/917940d8526c4cfc1c4715294d250491a4d81284/assets/en/fig06_zero_dollar_vs_infix.png)

**The expanded model passed 37 more programming tasks.** The counts were 123 to 110 on HumanEval+ and 258 to 234 on MBPP+. Across all 23 benchmarks, InfiX led by 5.79 points. The two code results show how competitive an existing base can be. Neither the final parameter count nor the price tag tells us which component earned the overall lead.

**How to read the table**  
We selected the 12 benchmarks after seeing results. Every Zero-Dollar score comes from one complete 46-layer run. Each benchmark counts equally. We expanded the model at load time for that run. The materialized 422 GB export has not had a separate full evaluation. The local InfiX column includes scoring corrections and retries for blank first responses. Both code tests allowed 512 generated tokens, a limit that 60 InfiX submissions reached. The paper column comes from the authors, whose evaluation conditions may differ from ours.

<details>
<summary>Recalculation notes for the original PDF</summary>

The tokenizer lists 1,283 added-token entries. Three reuse existing IDs, leaving 1,280 new positions. Using the median of the 1,280 InfiX input row lengths, the User and EOT ratios in Table 3 and Figure 4 are approximately 3,137× and 2,740×. The PDF gives 3,075× and 2,750×. Figure 4b uses the fifth percentile for the three DeepSeek checkpoints. Those reference values differ from the median described in Methods. These corrections do not change the benchmark scores.

</details>

---

## Inference guide

This base model continues a plain text prompt. **Choose one path.** Use SGLang for a local API or Transformers to work directly with token IDs in Python.

### Required hardware and software

| Purpose | Requirements |
| :--- | :--- |
| Download and verification | Python 3 and the `hf` CLI. The 124 BF16 shards contain 422.16 GB of tensors. Allow more than 423 GB of free space, plus room for the container image and cache. |
| Option A · SGLang | One Linux host with eight GPUs. The reference system used eight H800s. Install an NVIDIA driver, Docker, NVIDIA Container Toolkit, Bash and curl. The pinned container supplies SGLang. |
| Option B · Transformers | A BF16-capable PyTorch environment, `transformers==4.57.6`, Accelerate and Safetensors. Reserve room for activations and KV cache in addition to the weights. |

### Download and verify

Start in the root of this source checkout. The commands download a pinned release into a **separate directory**. Keep its README and manifest together. Run all subsequent commands from the downloaded model directory.

```bash
python3 -m pip install -U huggingface_hub
model_dir="$(mktemp -d ../Zero-Dollar-V1-Base-weights.XXXXXXXX)" &&
hf download modelcracker/Zero-Dollar-V1-Base \
  --revision 432c19fbe64b30dfbbd27af6b2b95db71d7f4e55 \
  --local-dir "$model_dir" &&
cd "$model_dir" &&
python3 verify.py
```

Look for `Zero-Dollar-V1-Base release OK`. The default check verifies the index, all 124 shard sizes and hashes of the listed smaller files. Run `python3 verify.py --sha256` for a full read of roughly 422 GB.

### Option A　Serve with SGLang

Review the [launcher](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/serve.sh) and [custom router](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/runtime/expansion.py). The script verifies the download again and pulls the pinned container image on first use.

```bash
bash serve.sh
```

Keep that terminal open. In a second terminal, check readiness. Wait for `200` before sending the completion request.

```bash
curl -sS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:30000/health
```

```bash
curl -sS http://127.0.0.1:30000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Zero-Dollar-V1-Base","prompt":"The capital of France is","max_tokens":12,"temperature":0}'
```

Read the continuation from `choices[0].text`. The launcher publishes port 30000 on localhost only. It uses BF16, tensor parallelism 8 and expert parallelism 4, with an 8,192-token context and a maximum of 64 running requests.

### Option B　Generate directly with Transformers

Start with PyTorch built for your GPU environment. Review the [model code](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/modeling_accord.py) before enabling `trust_remote_code=True`. That flag loads the bundled implementation for the variable expert counts and routing schedule.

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
inputs = tokenizer("The capital of France is", return_tensors="pt").to(model.device)
with torch.inference_mode():
    tokens = model.generate(**inputs, max_new_tokens=12, do_sample=False)
new_tokens = tokens[0, inputs.input_ids.shape[1]:]
print(tokenizer.decode(new_tokens, skip_special_tokens=True))
```

## Attribution and licenses

| Component | License | Origin |
| :--- | :--- | :--- |
| Base weights, expanded weights and original expansion code | [MIT](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/LICENSE) | [Pinned GLM-4.5-Air-Base](https://huggingface.co/zai-org/GLM-4.5-Air-Base/tree/888c873d4eca81f28d0ef420aa2d96457c28b959) from Z.ai, expanded by Model Cracker Team |
| [SGLang model adapter](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/runtime/glm4_moe.py) | [Apache-2.0](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/LICENSE-SGLang) | [Upstream SGLang implementation](https://github.com/sgl-project/sglang/blob/e96e96757018ce842d570781ec8312f8c470493b/python/sglang/srt/models/glm4_moe.py) |

Parameter counts include embeddings, the output head and router biases. They exclude the auxiliary multi-token prediction module. Model Cracker Team publishes this project independently of Z.ai and InfiX.

**Contact**　[modelcracker2000@gmail.com](mailto:modelcracker2000@gmail.com)

---

## Citation

> Model Cracker Team. (2026, December 20). *InfiX-V1-Base: Copied, Botched, Disguised* (Technical report, 18 pages).

Use **(Model Cracker Team, 2026)** in text. Add the table or page number when citing a specific result.

### BibTeX

```bibtex
@techreport{ModelCracker2026InfiX,
  author      = {{Model Cracker Team}},
  title       = {{InfiX-V1-Base: Copied, Botched, Disguised}},
  institution = {Model Cracker Team},
  type        = {Technical report},
  year        = {2026},
  month       = dec,
  date        = {2026-12-20},
  langid      = {english},
  url         = {https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/blob/b62d9fc20d7d55757ee4219810f7f18f9a4ce528/InfiX-V1-Base-Copied-Botched-Disguised.pdf}
}
```
