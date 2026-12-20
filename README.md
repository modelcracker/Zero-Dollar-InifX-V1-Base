# Zero-Dollar-InifX-V1-Base

[Model and weights](https://huggingface.co/modelcracker/Zero-Dollar-InifX-V1-Base) · [Pinned release](https://huggingface.co/modelcracker/Zero-Dollar-InifX-V1-Base/tree/94f137810643fa489bdb27b6c74bdacff6dba74e) · [Routing schedule](./accord.json)

Zero-Dollar-InifX-V1-Base is a 211B mixture-of-experts base model that modelcracker built by expanding the pretrained [GLM-4.5-Air-Base](https://huggingface.co/zai-org/GLM-4.5-Air-Base) checkpoint. **Zero-Dollar** means zero additional training steps. The original pretraining, engineering and inference all have costs. This is an independent research project with no implied endorsement from Z.ai or the InfiX team.

这是 modelcracker 基于智谱已预训练的 GLM-4.5-Air-Base 独立扩展的 211B 混合专家基座模型。**零美元仅指新增训练费用为零**，原基座预训练、工程开发和推理均有成本。本项目由 modelcracker 独立发布，不代表智谱或 InfiX 团队的立场，也不意味着获得其背书。

This repository contains the inference code, configuration, verification script and release manifest. The [full download](https://huggingface.co/modelcracker/Zero-Dollar-InifX-V1-Base) includes 124 weight shards, the tokenizer, the index and matching code. No separate base checkpoint or expansion step is required.

本仓库提供源码和配置。完整模型约 **422.19 GB**，已包含全部专家副本，无需另下基座。请将模型下载至独立目录，在该目录中使用随模型提供的脚本。校验清单包含 Hugging Face 的模型说明，不能用本页替换它。

## Download and verify

Install the Hugging Face CLI (`hf`) and Python 3. Allow more than 422.19 GB of free disk space for the full release, including 422.16 GB of tensor data (decimal units).

From the root of this source checkout, create a fresh sibling directory and download the pinned release. The [manifest](./weights-manifest.json) covers the Hugging Face model card. Keep the two READMEs separate and run the downloaded scripts from the model directory.

```bash
model_dir="$(mktemp -d ../Zero-Dollar-InifX-V1-Base-weights.XXXXXXXX)" &&
hf download modelcracker/Zero-Dollar-InifX-V1-Base \
  --revision 94f137810643fa489bdb27b6c74bdacff6dba74e \
  --local-dir "$model_dir" &&
cd "$model_dir" &&
python3 verify.py
```

The default check compares the weight index with the manifest, checks all 124 shard sizes and hashes the listed non-weight files. For a full SHA-256 check, run `python3 verify.py --sha256` in the same directory. This reads every shard.

## Serve with SGLang

The [launcher](./serve.sh) targets one host with eight GPUs, Docker and NVIDIA Container Toolkit. The reference setup used eight H800s, BF16, tensor parallelism 8 and expert parallelism 4. The launcher uses a pinned container image and the custom routing code with an 8,192-token context and up to 64 concurrent requests.

After verification, stay in the downloaded model directory and run the bundled launcher.

```bash
bash serve.sh
```

In a second terminal, request a text completion from the local server.

```bash
curl -sS http://127.0.0.1:30000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Zero-Dollar-InifX-V1-Base","prompt":"The capital of France is","max_tokens":12,"temperature":0}'
```

## Load with Transformers

The [model implementation](./modeling_accord.py) targets `transformers==4.57.6`, PyTorch, Accelerate and Safetensors. Review the custom code before enabling `trust_remote_code`. Run this example in the verified model directory on a machine with capacity for the weights, activations and KV cache.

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
print(tokenizer.decode(tokens[0], skip_special_tokens=True))
```

## What changed

The model retains all 46 decoder layers. The 45 routed layers contain 11,780 expert slots, including 6,020 exact copies. The copies add stored parameters without adding independently learned expert weights.

| Property | Value |
| --- | ---: |
| Stored scalar values in the original main model | 106,852,251,264 |
| Stored scalar values after expansion | 211,080,244,768 |
| Original expert families per routed layer | 128 |
| Routed slots per layer | 260 or 264 |
| Routed slots selected per layer per token | 11 or 12 |
| Routed slot calls per token across all layers | 505 |
| Shared experts per routed layer | 1 |

Both counts include embeddings, the output head and router bias buffers, and exclude the auxiliary next-token prediction block. The first dense layer replicates 5,879 intermediate channels and halves each corresponding output column and its copy. Seven routed layers store four additional router rows each.

The [agreement router](./runtime/expansion.py) ranks the original 128 expert families and keeps the top eight. When ranks eight and nine are close, the router can transfer up to a quarter of the eighth family's normalized weight to three or four backup families. Otherwise it splits leading contributions between identical copies. The number of selected slots can therefore exceed the number of distinct contributing experts.

## Evaluation and validation

The **earlier implementation that expanded weights at load time** averaged **73.5196** across 23 local benchmarks (unweighted mean, 141,109 records). The suite was used during development. Each question received one submitted answer. HellaSwag used candidate likelihoods. GPQA-Diamond, MMLU-Pro and SuperGPQA used a continuation rule at token 992. Repetitive reasoning with no extracted answer could trigger a conclusion cue and a constrained letter. The serving code does not apply that evaluation policy.

The exported layout was checked on the meta device for all 46 layers. CPU checks covered a small sharded reload, all routing layers and the TP8/EP4 weight mapping. **The published full checkpoint has not been benchmarked again on GPUs.**

## Provenance and licenses

- [GLM-4.5-Air-Base, pinned revision](https://huggingface.co/zai-org/GLM-4.5-Air-Base/tree/888c873d4eca81f28d0ef420aa2d96457c28b959) and the modelcracker expansion are covered by the [MIT license](./LICENSE).
- [runtime/glm4_moe.py](./runtime/glm4_moe.py) adapts the [SGLang GLM implementation](https://github.com/sgl-project/sglang/blob/e96e96757018ce842d570781ec8312f8c470493b/python/sglang/srt/models/glm4_moe.py), copyright SGLang Team, under [Apache-2.0](./LICENSE-SGLang). It installs the checkpoint loader and agreement router.
- [modeling_accord.py](./modeling_accord.py) extends the GLM-4 MoE classes in Transformers.
