<p align="center"><img src="https://raw.githubusercontent.com/modelcracker/Zero-Dollar-InifX-V1-Base/main/ModelCracker-avatar.png" width="84" height="84" alt="Model Cracker"></p>

<h1 align="center">Zero-Dollar-InifX-V1-Base</h1>

**Expanded from GLM-4.5-Air-Base**　 / 　211.08B parameters　 / 　46 layers　 / 　0 new training steps

**[Research report · 9-page PDF](https://github.com/modelcracker/Zero-Dollar-InifX-V1-Base/blob/main/InfiX-V1-Base-Is-Not-a-Pretrained-Model.pdf)**　 · 　[Hugging Face weights](https://huggingface.co/modelcracker/Zero-Dollar-InifX-V1-Base)　 · 　[Run the model](#inference-guide)　 · 　[Cite](#citation)　 · 　[Read in Chinese](https://github.com/modelcracker/Zero-Dollar-InifX-V1-Base/blob/main/README.zh-CN.md)

---

## Why copy a line of code that does nothing?

[The InfiX paper](https://arxiv.org/abs/2611.41324) puts two numbers side by side. A **209.6 billion** parameter model. About **$1 million** in training compute. How much new capability did that money buy?

A parameter count cannot answer that question. We followed a sentence through the released software. The most revealing clue was a line we could delete without changing the result.

### 01　Follow the sentence through the model

| Stage | Public reference | What matches |
| :--- | :--- | :--- |
| Split text into tokens | DeepSeek-V4 | Two tokenizer files match byte for byte. All 127,741 merges occur in the same order, down to the final merge for the Chinese word for eaves. |
| Parse messages, tools and reasoning | DeepSeek-V4 | The official container routes `infix_v1` through the V4 chat encoder. Both parsers register it with `DeepSeekV4Detector`. |
| Arrange attention layers | Step-3.5-Flash | Positions 0 through 40 make the same local or global attention choice. Of 712 tensor names, 654 match, including `share_expert`. |
| Read a local window | Xiaomi MiMo-V2.5 | Queries and keys use 192 dimensions per head. Values use 128. That distinction matters when the parts come together. |
| Route a token to experts | Z.ai GLM-4.5-Air | Three matrices per expert, each with dimensions 4,096 and 1,408. That gives exactly 17,301,504 parameters per expert. |

The last two rows establish matching dimensions. The first two identify identical files and direct calls. **To trace the source of a program, look for choices the developers could just as easily have made differently.**

### 02　Remove everything the framework explains

Both teams use SGLang. We compared windows of eight consecutive lines across **345 model implementations** from one revision. Of the 383 InfiX lines matching Step-3.5, another implementation also contained 172. That left **211 lines unique to the Step-3.5 match**. The runner-up, MiMo-V2, had 12.

Figure 2 of the report shows the most telling example.

| What the weight loader does | Step-3.5 | InfiX |
| :--- | :--- | :--- |
| Constructs a new name, `fake_weight_name` | Line 916 | Line 1162 |
| Looks up the weight using | Old `name` | Old `name` |
| Reads the new name anywhere in the file | **0 times** | **0 times** |

Both loaders made a new label for a drawer and then used the old one to find it. Zoom out and **18 consecutive lines match byte for byte**, down to the comments, indentation and line breaks. That is strong evidence of code reuse. Even the redundant step came along.

A separate integration error surfaced in the first InfiX reference implementation. It treated 128-dimensional values as if they had 192 dimensions. Across eight heads the saved projection had **1,024 rows**. The program built **1,536**. Two incompatible shapes in each of 30 local layers made **60 mismatches**. InfiX corrected the issue between snapshots `54f4a8d` and `56ab5be`.

### 03　What do the weights reveal about training?

[The InfiX model card](https://huggingface.co/InfiX-ai/InfiX-V1-base) describes a base model without instruction tuning. A tokenizer can reserve space for future tool calls, reasoning and answers. **What happened to those reserved positions inside the model?**

Table 3 follows one tool separator, `DSML`. In both DeepSeek-V4 base models its input vector sits near the respective low-norm baseline. In InfiX its length reaches **2,009 times** the model’s own baseline. On the output side the corresponding row measures **0.925 times** the median of the reserved rows. The two ratios use different reference points. Neither counts training examples.

Which tool-formatted texts entered the training mix, and when? The released code establishes reuse. Identifying an initial checkpoint or a specific instruction-tuning stage would require training records.

### 04　Why could we double the model size without training?

Z.ai had already pretrained [GLM-4.5-Air-Base](https://huggingface.co/zai-org/GLM-4.5-Air-Base). We retained all 46 layers, wrote **6,020 extra expert copies** across the 45 sparse layers and expanded part of the first dense layer. Parameter count rose from **106.85B to 211.08B** with **zero additional gradient updates**. Original pretraining, engineering, storage and inference still cost money.

Suppose an expert contributes 10% of a decision. Give two identical copies 5% each. They still contribute the same 10%. The parameter count goes up. The model has learned nothing new from that arithmetic.

What can change an answer is how we divide the vote. The router keeps the top eight families for each token. When eighth place has a clear lead, copies share existing weight. When eighth and ninth are close, the eighth family can give **up to a quarter of its own share** to the next three or four families. Each sparse layer calls 11 or 12 routed slots plus one shared expert. [Routing code](https://github.com/modelcracker/Zero-Dollar-InifX-V1-Base/blob/main/runtime/expansion.py) · [Layer schedule](https://github.com/modelcracker/Zero-Dollar-InifX-V1-Base/blob/main/accord.json)

| Benchmark | InfiX paper | InfiX local | Zero-Dollar best per task |
| :--- | ---: | ---: | ---: |
| HumanEval+ · 164 tasks | 84.76 | 67.07 | **75.61** |
| MBPP+ · 378 tasks | 77.78 | 61.90 | **69.31** |
| 12 selected benchmarks · 67,426 records | 85.70 | 81.92 | **80.85** |
| All 23 benchmarks · 141,109 records | 80.59 | 79.31 | **74.18** |

Two different routing variants passed **14** and **28** more programming tasks than the local InfiX run. Selecting those two wins and the ten smallest deficits after seeing the results yields an equally weighted gap of **1.07 points**. Across the full suite the gap is **5.13 points**. The last column combines multiple runs. The fixed load-time configuration averaged **73.5196**.

> **What did the million dollars buy?** InfiX leads on the full suite. To credit that lead to any particular innovation, test the model with and without it under the same data and compute budget. Doubling our parameter count without a single training step shows why the final size alone cannot price the capability gained.

**Evaluation notes**  
We distribute the original report unchanged. Item logs clarify Table 4. Local InfiX rose from 76.45 to 79.31 after scoring fixes and retries of 3,609 empty outputs with a trailing newline. We used the suite during development. The fixed configuration submitted one answer per item, scored HellaSwag by likelihood and checked for a conclusion cue at token 992 on three multiple-choice tasks. The server does not apply this evaluation policy. We checked layer shapes, shard reloads and routing maps on the exported model. It has not undergone a separate full benchmark run.

---

## Inference guide

This base model continues a plain text prompt. **Choose one path.** Use SGLang for a local API or Transformers to work directly with token IDs in Python.

### Required hardware and software

| Purpose | Requirements |
| :--- | :--- |
| Download and verification | Python 3 and the `hf` CLI. The 124 BF16 shards contain 422.16 GB of tensors. Allow more than 422.19 GB of free space, plus room for the container image and cache. |
| Option A · SGLang | One Linux host with eight GPUs. The reference system used eight H800s. Install an NVIDIA driver, Docker, NVIDIA Container Toolkit, Bash and curl. The pinned container supplies SGLang. |
| Option B · Transformers | A BF16-capable PyTorch environment, `transformers==4.57.6`, Accelerate and Safetensors. Reserve room for activations and KV cache in addition to the weights. |

### Download and verify

Start in the root of this source checkout. The commands download a pinned release into a **separate directory**. Keep its README and manifest together. Run all subsequent commands from the downloaded model directory.

```bash
python3 -m pip install -U huggingface_hub
model_dir="$(mktemp -d ../Zero-Dollar-InifX-V1-Base-weights.XXXXXXXX)" &&
hf download modelcracker/Zero-Dollar-InifX-V1-Base \
  --revision 94f137810643fa489bdb27b6c74bdacff6dba74e \
  --local-dir "$model_dir" &&
cd "$model_dir" &&
python3 verify.py
```

Look for `Zero-Dollar-InifX-V1-Base release OK`. The default check verifies the index, all 124 shard sizes and hashes of the listed smaller files. Run `python3 verify.py --sha256` for a full read of roughly 422 GB.

### Option A　Serve with SGLang

Review the [launcher](https://github.com/modelcracker/Zero-Dollar-InifX-V1-Base/blob/main/serve.sh) and [custom router](https://github.com/modelcracker/Zero-Dollar-InifX-V1-Base/blob/main/runtime/expansion.py). The script verifies the download again and pulls the pinned container image on first use.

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
  -d '{"model":"Zero-Dollar-InifX-V1-Base","prompt":"The capital of France is","max_tokens":12,"temperature":0}'
```

Read the continuation from `choices[0].text`. The launcher publishes port 30000 on localhost only. It uses BF16, tensor parallelism 8 and expert parallelism 4, with an 8,192-token context and a maximum of 64 running requests.

### Option B　Generate directly with Transformers

Start with PyTorch built for your GPU environment. Review the [model code](https://github.com/modelcracker/Zero-Dollar-InifX-V1-Base/blob/main/modeling_accord.py) before enabling `trust_remote_code=True`. That flag loads the bundled implementation for the variable expert counts and routing schedule.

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
| Base weights, expanded weights and original expansion code | [MIT](https://github.com/modelcracker/Zero-Dollar-InifX-V1-Base/blob/main/LICENSE) | [Pinned GLM-4.5-Air-Base](https://huggingface.co/zai-org/GLM-4.5-Air-Base/tree/888c873d4eca81f28d0ef420aa2d96457c28b959) from Z.ai, expanded by Model Cracker Team |
| [SGLang model adapter](https://github.com/modelcracker/Zero-Dollar-InifX-V1-Base/blob/main/runtime/glm4_moe.py) | [Apache-2.0](https://github.com/modelcracker/Zero-Dollar-InifX-V1-Base/blob/main/LICENSE-SGLang) | [Upstream SGLang implementation](https://github.com/sgl-project/sglang/blob/e96e96757018ce842d570781ec8312f8c470493b/python/sglang/srt/models/glm4_moe.py) |

Parameter counts include embeddings, the output head and router biases. They exclude the auxiliary multi-token prediction module. Model Cracker Team publishes this project independently of Z.ai and InfiX.

**Contact**　[modelcracker2000@gmail.com](mailto:modelcracker2000@gmail.com)

---

## Citation

> Model Cracker Team. (2026, December 20). *InfiX-V1-Base Is Not a Pretrained Model: $1 Million to Copy Four Open-Source Models, or $0 for Zero-Dollar-InifX-V1-Base* (Technical report, 9 pages).

Use **(Model Cracker Team, 2026)** in text. Add the table or page number when citing a specific result.

### BibTeX

```bibtex
@techreport{ModelCracker2026InfiX,
  author      = {{Model Cracker Team}},
  title       = {{InfiX-V1-Base Is Not a Pretrained Model: \$1 Million to Copy Four Open-Source Models, or \$0 for Zero-Dollar-InifX-V1-Base}},
  institution = {Model Cracker Team},
  type        = {Technical report},
  year        = {2026},
  month       = dec,
  date        = {2026-12-20},
  langid      = {english},
  url         = {https://github.com/modelcracker/Zero-Dollar-InifX-V1-Base/blob/7ada899d8875599be407f5b974518c67c515a47b/InfiX-V1-Base-Is-Not-a-Pretrained-Model.pdf}
}
```
