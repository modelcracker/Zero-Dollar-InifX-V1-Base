<img src="https://raw.githubusercontent.com/modelcracker/Zero-Dollar-V1-Base/main/ModelCracker-avatar.png" width="34" height="34" alt="Model Cracker" align="left">

[中文](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/README.zh-CN.md) · [Research site](https://modelcracker.github.io/Zero-Dollar-V1-Base/) · [Paper](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/InfiX-V1-Base-Copied-Botched-Disguised.pdf) · [Weights](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base) · [Run](#inference-guide) · [Cite](#citation)

# InfiX-V1-Base and Step-3.5 share 18 lines of code. Even the one nobody uses.

One of the most revealing lines in a 209B model does nothing useful.

It appears at line 916 in StepFun’s loader and line 1162 in the InfiX loader. Include the four lines above it and the thirteen below. **Every byte in that block matches.**

We followed the trail from StepFun’s code to DeepSeek’s tokenizer, then compared the architecture with Xiaomi’s MiMo and Z.ai’s GLM. Finally, we expanded a pretrained GLM to 211B parameters to see what it could do without further training.

> [InfiX reports](https://infix.io/news/infix-v1-launch) about **&#36;1 million** in training compute. With **&#36;0 in additional training**, Zero-Dollar-V1-Base passed **37 more coding tasks** in our local comparison. Across all 23 benchmarks, InfiX led by **5.79 points**.

**Model Cracker Team** · [InfiX-V1-Base: Copied, Botched, Disguised](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/InfiX-V1-Base-Copied-Botched-Disguised.pdf) · December 20, 2026

## 1. Why do both loaders keep a name they never use?

When a model loads, its software has to find each weight by name. At line 916 of StepFun’s Step-3.5 implementation, the loader gives a weight a new name, `fake_weight_name`. It looks up the weight under a different name. It never reads the one it just made.

At line 1162 of the InfiX loader, **the same unused name turns up in exactly the same place**.

Both teams use SGLang. How much of that overlap would we find in any other implementation built on the same framework?

We compared the InfiX loader and the rest of its model implementation with **345 Python files** from the same SGLang revision, eight consecutive lines at a time. Of the 383 InfiX lines that matched Step-3.5, 172 also matched other files. That left **211 lines that matched Step-3.5 alone**. The runner-up, MiMo-V2, had 12.

One block starts at line 912 in Step-3.5 and line 1158 in InfiX. **All 18 lines match byte for byte**, down to the spaces and line breaks. The unused variable appears on line five.

[Read lines 912–929 in Step-3.5](https://github.com/sgl-project/sglang/blob/e96e96757018ce842d570781ec8312f8c470493b/python/sglang/srt/models/step3p5.py#L912-L929) · [Figure 2, page 6](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/InfiX-V1-Base-Copied-Botched-Disguised.pdf) · [Line matches across 345 files](https://modelcracker.github.io/Zero-Dollar-V1-Base/#data)

## 2. Where do the parts of InfiX-V1-Base come from?

Take the Chinese word 屋檐, “eaves.” A model can read it as a single unit or as two characters. The last rule in the InfiX tokenizer, rule 127,741, joins 屋 and 檐 and assigns the result ID 127999. DeepSeek-V4 ends with the very same rule.

We compared the entire tokenizer file. **All 6,367,146 bytes match.** So do all 801 bytes of its companion configuration file. Both DeepSeek-V4 base releases, Flash and Pro, match InfiX on both files.

| Model | What matches in InfiX-V1-Base |
| :--- | :--- |
| **DeepSeek-V4** | Two identical tokenizer files. When configured for chat, the official serving image uses the V4 chat encoder and V4 parsers for tool calls and reasoning tags. |
| **StepFun Step-3.5-Flash** | In addition to the code match, the first 41 layers follow the same sequence of local and full attention. Of 712 weight names, 654 match, including the spelling `share_expert` without the usual final `d` in `shared`. |
| **Xiaomi MiMo-V2.5-Base** | In local attention, queries and keys have 192 dimensions per head and values have 128. Local layers use eight key/value heads and full-attention layers use four. |
| **Z.ai GLM-4.5-Air-Base** | Each expert has three matrices with dimensions of 4,096 and 1,408, for a total of 17,301,504 parameters per expert. |

The first two comparisons identify matching files and code. The other two identify design choices. Two matrices of the same size can hold entirely different numbers.

[Tokenizer comparison](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/917940d8526c4cfc1c4715294d250491a4d81284/assets/en/fig01_tokenizer_matrix.png) · [InfiX configuration](https://huggingface.co/InfiX-ai/InfiX-V1-base/blob/56ab5beef8262ce33f74102531ecabdea1ae3fb2/tokenizer_config.json) · [DeepSeek-V4 Flash configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base/blob/8855555deef230a27a21a8d6f294b7b7497759b6/tokenizer_config.json)

### Why did the first release fail to load its own weights?

The 192 and 128 in the Xiaomi row matter here. A local attention layer stores 128 rows per value head. With eight heads, the file contains **1,024 rows**. The original InfiX Transformers loader expected 192 rows per head, or **1,536 rows**.

The same assumption affected the output projection. Two mismatches across each of 30 local layers made **60 shape mismatches** in the initial release, `54f4a8d`. A [later revision](https://huggingface.co/InfiX-ai/InfiX-V1-base/blob/56ab5beef8262ce33f74102531ecabdea1ae3fb2/modeling_infix_v1.py#L222) handled the widths separately and fixed the issue.

![InfiX-V1-Base, Step-3.5, MiMo and GLM compared across attention layers, weight names, projection shapes and expert sizes](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/db0cc98d13e8ef5f24aae81ddb46edb1872474f8/assets/en/fig03_structure.png)

## 3. What can the weights tell us about instruction tuning?

The [InfiX model card](https://huggingface.co/InfiX-ai/InfiX-V1-base) says the base model received no instruction tuning and ships without a chat template. Our report questions what training the model received. The distinction comes down to what travels with a tokenizer.

Copy a tokenizer and you get the tool marker `|DSML|` for free. **You do not get the row of weights the model uses to read that marker.**

We measured the length of that row’s vector. In InfiX it was about **2,009 times** the median across its 1,280 reserved positions. In both DeepSeek-V4 base releases, the same marker sat close to each model’s own reference level. The InfiX reference is unusually small. The ratio cannot tell us how many tool calls the model saw.

On the output side, the two largest vectors among those positions belong to `<think>` and `</think>`. The opening tag also stands out in both DeepSeek base releases. A test based on that tag alone would flag the very models we used as controls.

**What training examples left such a strong signal on the tool markers?** The weights tell us which tokens deserve scrutiny. Identifying a dataset, dating a training stage or establishing that a template was removed would require training or revision records.

[Input and output weights in Table 3 and Figures 4–5](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/InfiX-V1-Base-Copied-Botched-Disguised.pdf)

## 4. What can a pretrained GLM do with zero additional training?

[The InfiX team](https://infix.io/news/infix-v1-launch) reports about **&#36;1 million in training compute**. We asked how far an existing model could go at a similar size without a single new gradient update.

We kept all 46 layers of [GLM-4.5-Air-Base](https://huggingface.co/zai-org/GLM-4.5-Air-Base) and expanded it from 106.85B to 211.08B parameters. The result is **Zero-Dollar-V1-Base**.

Give an expert 10% of the vote, then replace it with two identical copies at 5% each. Its contribution stays the same. To change the answer, we changed who gets a say at the cutoff. When the eighth expert has a clear lead, it keeps its share. When the ninth is close, three or four runners-up can split up to a quarter of the eighth expert’s own share. The router decides afresh for each token.

We added 6,020 expert copies across the 45 sparse layers. Each uses 11 or 12 routed slots per token plus one shared expert.

**The &#36;0 figure refers only to additional training.** Z.ai had already pretrained GLM. Engineering, storage and inference still cost money.

[Inspect the routing rule](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/runtime/expansion.py) · [Explore the layer configuration](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/accord.json)

### 37 more code problems solved. Who led across all 23 benchmarks?

On HumanEval+, Zero-Dollar passed 123 of 164 tasks and InfiX passed 110. On MBPP+, the counts were 258 and 234 out of 378. The two margins add up to **37 more passes**.

| Benchmark | InfiX paper | InfiX local | Zero-Dollar local | Local gap |
| :--- | ---: | ---: | ---: | ---: |
| HumanEval+ | 84.76 | 67.07 | **75.00** | **+7.93** |
| MBPP+ | 77.78 | 61.90 | **68.25** | **+6.35** |
| 12 selected after evaluation | 85.70 | 81.92 | 80.18 | −1.74 |
| All 23 | 80.59 | **79.31** | 73.52 | **−5.79** |

The gap subtracts local InfiX scores from local Zero-Dollar scores on the same tasks. Both Zero-Dollar code scores fell below the [published InfiX results](https://arxiv.org/abs/2611.41324). Across 141,109 records, weighting each benchmark equally, **InfiX led by 5.79 points**.

[Results and intervals by benchmark](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/917940d8526c4cfc1c4715294d250491a4d81284/assets/en/fig06_zero_dollar_vs_infix.png) · [Table 4, page 11](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/InfiX-V1-Base-Copied-Botched-Disguised.pdf) · [InfiX paper, Table 4](https://arxiv.org/pdf/2611.41324v3#page=25)

> **How far can we trace the evidence?** Line 916 of Step-3.5 turns up at line 1162 of InfiX. The variable never helps either model load a weight, yet it pinpoints an instance of code reuse. To isolate what a million dollars of training added, we would need to test the same model before and after that training.

**How to read the table**  
We selected the 12 benchmarks (67,426 records) after seeing the results. Every Zero-Dollar score comes from one complete 46-layer run. Each benchmark counts equally. We expanded the model at load time for that run. The materialized 422 GB export has not had a separate full evaluation. The local InfiX column includes scoring corrections and retries for blank first responses. Both code tests allowed 512 generated tokens, a limit that 60 InfiX submissions reached. The paper column comes from the authors, whose evaluation conditions may differ from ours.

<details>
<summary>Source and calculation notes</summary>

Figure 2b illustrates the unused assignment. In the [actual code](https://github.com/sgl-project/sglang/blob/e96e96757018ce842d570781ec8312f8c470493b/python/sglang/srt/models/step3p5.py#L912-L929), the dictionary lookup uses `actual_param_name` and the loader also receives `name`. Neither operation reads `fake_weight_name`.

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
  --revision c7a48d78432bdf156cbdbafcd34f10be959f6772 \
  --local-dir "$model_dir" &&
cd "$model_dir" &&
python3 verify.py
```

Look for `Zero-Dollar-V1-Base release OK`. The default check verifies the index, all 124 shard sizes and hashes of the listed smaller files. Run `python3 verify.py --sha256` for a full read of roughly 422 GB.

### Option A · Serve with SGLang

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

### Option B · Generate directly with Transformers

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

**Model name**　If you searched for “InfiniX V1 209B,” the official model ID is [InfiX-ai/InfiX-V1-base](https://huggingface.co/InfiX-ai/InfiX-V1-base). Zero-Dollar-V1-Base is our independent GLM-based comparison model.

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
  url         = {https://modelcracker.github.io/Zero-Dollar-V1-Base/InfiX-V1-Base-Copied-Botched-Disguised.pdf}
}
```
