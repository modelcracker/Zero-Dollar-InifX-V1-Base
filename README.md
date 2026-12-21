# [![InfiX-V1-Base: Copied, Botched, Disguised](https://modelcracker.github.io/Zero-Dollar-V1-Base/report-cover-en.png)](https://modelcracker.github.io/Zero-Dollar-V1-Base/)

<p align="center"><a href="https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/README.zh-CN.md">中文</a>　<a href="https://modelcracker.github.io/Zero-Dollar-V1-Base/">Research site</a>　<a href="https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/InfiX-V1-Base-Copied-Botched-Disguised.pdf">Paper PDF</a>　<a href="https://huggingface.co/modelcracker/Zero-Dollar-V1-Base">Weights</a>　<a href="#inference-guide">Run</a>　<a href="#citation">Cite</a></p>

**A 209B base model, trained from scratch for about &#36;1 million in compute.** [InfiX says](https://infix.io/news/infix-v1-launch) that was enough for InfiX-V1-Base to outscore DeepSeek-V4-Flash-Base and Xiaomi’s MiMo-V2.5-Base on average.

We took the release apart and found four familiar designs. DeepSeek’s tokenizer matched byte for byte. The loader reproduced 18 lines of StepFun code, down to a variable neither program reads. The attention dimensions matched Xiaomi’s, the experts’ dimensions matched Z.ai’s, and **the first Transformers release couldn’t load its own weights**.

Then we put the word *base* to the test. On the same 128 questions, InfiX went from 11 behind to 29 ahead when we changed how we presented and scored the answers. How well does a leaderboard separate solving a problem from knowing the exam format?

For our last experiment, we rearranged the experts in Z.ai’s pretrained GLM and spent **&#36;0 on additional training**. The resulting **Zero-Dollar-V1-Base** passed 37 more coding problems than InfiX in our local tests. It trailed by 1.74 points across 12 benchmarks selected after evaluation. InfiX led by 5.79 across all 23.

**In this repository**　[Layer settings](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/accord.json) · [Routing code](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/runtime/expansion.py) · [Full weights, 422.16 GB](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/tree/main)

## 1. Copied · Four open models in one

What can you learn from the Chinese word for the eaves of a roof?

The last merge in both the InfiX and DeepSeek tokenizers joins 屋 and 檐 into 屋檐, token 127999. StepFun’s last merge yields the same word. By itself, that tells us very little.

Now compare every entry. **All 127,741 merge rules appear in the same order.** Both DeepSeek-V4 base releases match InfiX byte for byte across the 6,367,146-byte tokenizer and its 801-byte configuration file.

A tokenizer breaks up words. What turns a conversation into a sequence the model can read? Here’s the change to the chat encoder in the official InfiX serving container.

```diff
- if spec == "dsv4":
+ if spec in ("dsv4", "infix_v1"):
```

Adding `infix_v1` to that condition sends chats through the DeepSeek-V4 encoder when chat support is enabled. Two separate registrations point tool calls and reasoning markers to V4’s parsers.

| Open model | What we found in InfiX |
| :--- | :--- |
| **DeepSeek-V4 Flash and Pro** | Identical tokenizer files in both base releases. The serving stack calls V4’s chat routines directly. |
| **StepFun Step-3.5-Flash** | The first 41 layers follow the same sequence of full attention and local attention over 512 tokens. Each sparse layer has 288 routed experts and one shared expert. |
| **Xiaomi MiMo-V2.5-Base** | Local attention uses 192 dimensions per query and key, but 128 per value. There are eight key/value heads in local layers and four in full layers. |
| **Z.ai GLM-4.5-Air-Base** | Of 35 models across seven families, only GLM matched the shapes of all three matrices in one expert. The two dimensions are 4,096 and 1,408, giving 17,301,504 parameters per expert. |

[Tokenizer comparison](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/0e8ef896a9f5c3cddf2111db99a5f6cd1a65f2c4/assets/en/fig01_tokenizer_matrix.png) · [Table 1 in our report](https://modelcracker.github.io/Zero-Dollar-V1-Base/InfiX-V1-Base-Copied-Botched-Disguised.pdf#page=4) · [InfiX tokenizer](https://huggingface.co/InfiX-ai/InfiX-V1-base/blob/56ab5beef8262ce33f74102531ecabdea1ae3fb2/tokenizer.json) · [DeepSeek tokenizer](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Base/blob/8855555deef230a27a21a8d6f294b7b7497759b6/tokenizer.json)

The same code can run a freshly trained model. Matrices of identical shape can hold entirely different numbers. To see just how far the code reuse went, look for something two programmers had no reason to do alike.

## 2. Botched · A dead variable, a typo and 60 load errors

StepFun’s loader constructs a name for a weight, `fake_weight_name`. Then it looks the weight up using `actual_param_name`. The first name is never read. **InfiX kept even that wasted step.**

![The same 18 lines of loader code in Step-3.5 and InfiX. Line five assigns a name neither program reads.](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/main/loader-comparison.png)

Lines 912–929 in Step-3.5 line up with 1158–1175 in InfiX. **All 18 lines match, down to spaces and line breaks.** Look at the fifth line in each column.

Both teams use SGLang. Could the framework alone explain the overlap? We checked 345 implementation files from the same revision for runs of at least eight matching lines. Of 383 InfiX lines shared with Step-3.5, 172 also appeared elsewhere. That left **211 lines that matched Step-3.5 alone**. The runner-up, MiMo-V2, had 12.

[Read the Step-3.5 source](https://github.com/sgl-project/sglang/blob/e96e96757018ce842d570781ec8312f8c470493b/python/sglang/srt/models/step3p5.py#L912-L929) · [Inspect the 345-file comparison](https://modelcracker.github.io/Zero-Dollar-V1-Base/#data)

The names inside the checkpoint tell a similar story. Of 712 weight names in InfiX, 654 match StepFun’s exactly. Where other models use `shared_expert`, both spell it `share_expert`, missing the same `d`.

**A different detail broke the first Transformers release.** Remember the two widths in Xiaomi’s design? The loader in `54f4a8d` treated them as one. It expected 8 × 192 = 1,536 rows where the checkpoint held 8 × 128 = 1,024. The output projection was off too. Two mismatches in each of 30 layers meant **60 shape errors**. [A later release fixed the loader.](https://huggingface.co/InfiX-ai/InfiX-V1-base/blob/56ab5beef8262ce33f74102531ecabdea1ae3fb2/modeling_infix_v1.py#L222)

![How the layer sequence, attention widths and expert shapes line up, and why the first loader failed.](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/0e8ef896a9f5c3cddf2111db99a5f6cd1a65f2c4/assets/en/fig03_structure.png)

## 3. Disguised? The same 128 questions, a different winner

We could now identify the software reading the weights. What had the model itself learned to read?

Copy DeepSeek’s tokenizer and you get a marker for tool calls, `｜DSML｜`. **The numbers the model uses when it sees that marker live in a different file, inside the weights.**

**Reading.** The input vector for that marker sits near the bottom of the range for reserved tokens in both DeepSeek-V4 bases. It stands out in DeepSeek-V4.1-Flash. In InfiX it measures about 0.873 against a median of just 0.000434 across its 1,280 reserved rows. That **2,009-fold** ratio measures how unusual the row is within InfiX. It tells us nothing about the number of tool calls in the training set.

**Writing.** On the output side, just two of those 1,280 rows exceed the median length by more than 30%. They form a pair, `<think>` and `</think>`. The opening tag also stands out in the DeepSeek bases. A single tag would make a poor test of training history.

**Answering.** We gave both models 128 fresh WinoGrande questions and the same three examples. In one test we showed completed sentences, filled each blank both ways and scored how naturally the ending followed, using the mean log probability per token. In the other, we showed examples with labeled choices and asked for A or B.

| Same 128 questions | InfiX correct | Early 42-layer GLM control | InfiX lead |
| :--- | ---: | ---: | ---: |
| Score the sentence ending | 97 | 108 | −11 |
| Write A or B | 114 | 85 | +29 |

**From 11 behind to 29 ahead.** The questions and weights stayed fixed. Changing the example format and scoring rule gave InfiX 17 more correct answers and cost the control 23. This test used our early 42-layer model.

**What about the missing chat template?** The [model card](https://huggingface.co/InfiX-ai/InfiX-V1-base) says the base model had no instruction tuning and ships without a chat template. In [Section 5.1.2](https://arxiv.org/pdf/2611.41324v3#page=18), the authors describe sequences of tool calls and observations during mid-training. A model can ship without a template and still have seen those exchanges. The public files do not establish that a template was removed or that the model underwent instruction tuning.

Why does the exam format matter to the million-dollar claim? In [Table 4](https://arxiv.org/pdf/2611.41324v3#page=25), 10 of 23 benchmarks show step-by-step solutions as examples before asking the model to reason through a new problem. The authors use the average benchmark score and training compute in a fitted formula. On that measure, they report [roughly eight times the intelligence per compute of the runner-up](https://arxiv.org/pdf/2611.41324v3#page=26).

**If the exam format can flip the winner, how sensitive is that eightfold figure to the format?** The 128-question test gives us a reason to ask. Measuring the effect on the full score would take separate controls on those ten benchmarks.

[Input weights](https://modelcracker.github.io/Zero-Dollar-V1-Base/InfiX-V1-Base-Copied-Botched-Disguised.pdf#page=8) · [Output distribution](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/0e8ef896a9f5c3cddf2111db99a5f6cd1a65f2c4/assets/en/fig05_lmhead_distribution.png) · [Paired experiment](https://modelcracker.github.io/Zero-Dollar-V1-Base/InfiX-V1-Base-Copied-Botched-Disguised.pdf#page=10)

## 4. The &#36;0 model · Ahead on code, close on 12 benchmarks

The last match in our table suggested an experiment. Take [Z.ai’s pretrained GLM-4.5-Air-Base](https://huggingface.co/zai-org/GLM-4.5-Air-Base), whose experts match InfiX’s in size. Expand it to 211B parameters. Stop before the first gradient update.

Give an expert 10% of the vote or two identical copies 5% each and you get the same answer. **What can change the answer is letting a close runner-up vote.**

We kept all 46 layers and added 6,020 expert copies across 45 sparse layers. At each token the router ranks the experts again. If eighth place is clear, the original allocation stands. When ninth is close, the eighth expert can give up to a quarter of its own share to the next three or four candidates.

**That’s Zero-Dollar-V1-Base. We went from 106.85B to 211.08B parameters with zero additional training steps.** Z.ai had already pretrained GLM. Engineering, storage and inference still cost money. [Routing code](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/runtime/expansion.py) · [Layer settings](https://github.com/modelcracker/Zero-Dollar-V1-Base/blob/main/accord.json)

### What passed on the same questions?

The first score column comes from the InfiX paper. The gap uses only our two local scores. Positive numbers favor Zero-Dollar.

| Benchmark | InfiX paper | InfiX local | Zero-Dollar local | Local gap |
| :--- | ---: | ---: | ---: | ---: |
| HumanEval+ | 84.76 | 67.07 | **75.00** | **+7.93** |
| MBPP+ | 77.78 | 61.90 | **68.25** | **+6.35** |
| TriviaQA | 84.48 | 85.69 | 84.99 | −0.70 |
| GPQA-Diamond | 60.61 | 48.48 | 39.90 | −8.59 |
| 12 selected after evaluation | 85.70 | 81.92 | 80.18 | −1.74 |
| All 23 | 80.59 | **79.31** | 73.52 | **−5.79** |

**Start with code.** On HumanEval+, Zero-Dollar passed 123 of 164 problems to InfiX’s 110. On MBPP+, it passed 258 of 378 to InfiX’s 234. That adds up to **37 more passes**. Zero-Dollar beat our local InfiX run on both tests and fell short of both published scores.

**Widen the comparison.** Across 67,426 examples in the 12 benchmarks we selected after seeing the results, the averages were 1.74 points apart. Bring back the rest, including Chinese exams, harder reasoning problems and math, and the gap grows to 5.79 points across 23 benchmarks and 141,109 examples.

![Published scores, local results and gaps on the two coding benchmarks and ten other selected tests.](https://huggingface.co/modelcracker/Zero-Dollar-V1-Base/resolve/0e8ef896a9f5c3cddf2111db99a5f6cd1a65f2c4/assets/en/fig06_zero_dollar_vs_infix.png)

> **What did a million dollars buy?** InfiX has a real lead across the full suite, particularly on Chinese exams and difficult reasoning tasks. For short functions that pass unit tests, we’d start with the open GLM checkpoint and skip another training run. On both complete coding tests combined, rearranging its experts got us 37 more passes with &#36;0 in additional training.

**How to read the scores**  
Each benchmark counts equally. Every Zero-Dollar score comes from one complete 46-layer run with experts expanded at load time. We have yet to run the full suite separately on the 422 GB release. Local InfiX scores include scoring corrections and retries for empty responses. Both coding tests allowed 512 tokens. InfiX reached that limit 60 times. We computed the 12-task paper average from the [authors’ Table 4](https://arxiv.org/pdf/2611.41324v3#page=25).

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
  --revision a406747d80808164fddb8e115caf205702efb323 \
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
