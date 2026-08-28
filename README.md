# KV Cache Demo
## What is this?

A minimal GPT-2 model in ~100 lines of PyTorch -- implemented twice:

| File | Description |
|------|-------------|
| `gpt2_min.py` | GPT-2 **without** KV Cache -- recomputes Q, K, V for **all** tokens at every step. O(T^2) per layer. |
| `gpt2_min_kv_cache.py` | GPT-2 **with** KV Cache -- caches K and V, only computes the new token. O(T) per layer. |
| `kv.py` | Runner -- executes both models side-by-side and shows the timing difference live. |
| `setup.sh` | Setup script -- creates venv, installs torch, tokenizers, etc. |

## Why?

An LLM is not a web service. But we deploy it like one.

Round-robin load balancer. Standard HPA. No concept of state, cache, or the fact that turn 10 of a conversation drags along 96,000 tokens -- of which 20 are new. Without a KV cache, the GPU recomputes everything it already computed. Every single time.

This demo shows at the **why** this happens and **how big** the difference is.

## Setup

```bash
chmod +x setup.sh
./setup.sh
```

The script:
- finds Python 3.12 (or falls back to whatever is available)
- creates a venv
- installs `torch`, `numpy`, `tokenizers`, `datasets`
- verifies the installation

## Demo

### 1. Without KV Cache only (shows the problem)

```bash
./venv/bin/python3 kv.py --no-kv --tokens 30
```

```bash
./venv/bin/python3 kv.py --no-kv --tokens 30
prompt : 'Was ist ein KV Cache und warum ist er wichtig?'
tokens : 18 input + 30 neu generiert

             ohne kv cache (naive)
                (wächst → O(T²))
  ----  --------------------------------
     1    4.1ms ██████████░░░░░░░░░░░░░░░░░░░░
     2    3.3ms ████████░░░░░░░░░░░░░░░░░░░░░░
     3    2.9ms ███████░░░░░░░░░░░░░░░░░░░░░░░
     4    3.6ms ████████░░░░░░░░░░░░░░░░░░░░░░
     5    3.4ms ████████░░░░░░░░░░░░░░░░░░░░░░
     6    3.6ms ████████░░░░░░░░░░░░░░░░░░░░░░
     7    3.2ms ███████░░░░░░░░░░░░░░░░░░░░░░░
     8    3.5ms ████████░░░░░░░░░░░░░░░░░░░░░░
     9    3.3ms ████████░░░░░░░░░░░░░░░░░░░░░░
    10    3.5ms ████████░░░░░░░░░░░░░░░░░░░░░░
    11    3.4ms ████████░░░░░░░░░░░░░░░░░░░░░░
    12    3.5ms ████████░░░░░░░░░░░░░░░░░░░░░░
    13    3.4ms ████████░░░░░░░░░░░░░░░░░░░░░░
    14    3.6ms ████████░░░░░░░░░░░░░░░░░░░░░░
    15    3.4ms ████████░░░░░░░░░░░░░░░░░░░░░░
    16    3.5ms ████████░░░░░░░░░░░░░░░░░░░░░░
    17    3.7ms █████████░░░░░░░░░░░░░░░░░░░░░
    18    3.6ms █████████░░░░░░░░░░░░░░░░░░░░░
    19    3.6ms █████████░░░░░░░░░░░░░░░░░░░░░
    20    3.8ms █████████░░░░░░░░░░░░░░░░░░░░░
    21    3.5ms ████████░░░░░░░░░░░░░░░░░░░░░░
    22    3.8ms █████████░░░░░░░░░░░░░░░░░░░░░
    23    3.6ms ████████░░░░░░░░░░░░░░░░░░░░░░
    24    4.1ms ██████████░░░░░░░░░░░░░░░░░░░░
    25    4.0ms █████████░░░░░░░░░░░░░░░░░░░░░
    26    4.0ms █████████░░░░░░░░░░░░░░░░░░░░░
    27    3.9ms █████████░░░░░░░░░░░░░░░░░░░░░
    28    3.9ms █████████░░░░░░░░░░░░░░░░░░░░░
    29    3.8ms █████████░░░░░░░░░░░░░░░░░░░░░
    30    4.0ms ██████████░░░░░░░░░░░░░░░░░░░░
  ----  --------------------------------

  output (20 wörter):
    capture147 eliminates mechanisms aimounge BrighamWave 360SPEC Booktrai
    ned Derrick muttereductive evaporosuke cub DON disturbing Lynn Biology
    anwhilebody pedal devs Gone cleansActive amplitude
```

Watch: the bars get **longer with every token**. Step 1 is fast, step 30 is noticeably slower. This is O(T^2) -- every step pushes the entire growing sequence through all layers again.

### 2. Side-by-side: without vs. with KV Cache (10 tokens)

```bash
./venv/bin/python3 kv.py --tokens 10
```

```bash
./venv/bin/python3 kv.py --tokens 50
prompt : 'Was ist ein KV Cache und warum ist er wichtig?'
tokens : 18 input + 50 neu generiert

                 ohne kv cache                      mit kv cache
                (wächst → O(T²))                 (konstant → O(T))
  ----  --------------------------------  --------------------------------
     1    4.1ms ██████████░░░░░░░░░░░░░░░░░░░░    3.4ms ████████░░░░░░░░░░░░░░░░░░░░░░ ← prefill
     2    3.5ms ████████░░░░░░░░░░░░░░░░░░░░░░    1.7ms ████░░░░░░░░░░░░░░░░░░░░░░░░░░
     3    2.9ms ███████░░░░░░░░░░░░░░░░░░░░░░░    1.5ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
     4    3.5ms ████████░░░░░░░░░░░░░░░░░░░░░░    1.6ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
     5    3.6ms ████████░░░░░░░░░░░░░░░░░░░░░░    1.4ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
     6    3.1ms ███████░░░░░░░░░░░░░░░░░░░░░░░    1.5ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
     7    3.4ms ████████░░░░░░░░░░░░░░░░░░░░░░    1.6ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
     8    3.5ms ████████░░░░░░░░░░░░░░░░░░░░░░    1.6ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
     9    3.6ms █████████░░░░░░░░░░░░░░░░░░░░░    1.4ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    10    3.4ms ████████░░░░░░░░░░░░░░░░░░░░░░    1.5ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    11    3.6ms █████████░░░░░░░░░░░░░░░░░░░░░    1.6ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    12    3.6ms ████████░░░░░░░░░░░░░░░░░░░░░░    1.5ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    13    4.1ms ██████████░░░░░░░░░░░░░░░░░░░░    1.7ms ████░░░░░░░░░░░░░░░░░░░░░░░░░░
    14    3.8ms █████████░░░░░░░░░░░░░░░░░░░░░    1.6ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    15    3.9ms █████████░░░░░░░░░░░░░░░░░░░░░    1.6ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    16    3.7ms █████████░░░░░░░░░░░░░░░░░░░░░    1.7ms ████░░░░░░░░░░░░░░░░░░░░░░░░░░
    17    3.8ms █████████░░░░░░░░░░░░░░░░░░░░░    1.6ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    18    3.8ms █████████░░░░░░░░░░░░░░░░░░░░░    1.6ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    19    3.8ms █████████░░░░░░░░░░░░░░░░░░░░░    1.7ms ████░░░░░░░░░░░░░░░░░░░░░░░░░░
    20    3.7ms █████████░░░░░░░░░░░░░░░░░░░░░    1.5ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    21    4.0ms ██████████░░░░░░░░░░░░░░░░░░░░    1.5ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    22    4.0ms ██████████░░░░░░░░░░░░░░░░░░░░    1.5ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    23    4.3ms ██████████░░░░░░░░░░░░░░░░░░░░    1.6ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    24    3.8ms █████████░░░░░░░░░░░░░░░░░░░░░    1.4ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    25    4.2ms ██████████░░░░░░░░░░░░░░░░░░░░    1.5ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    26    4.1ms ██████████░░░░░░░░░░░░░░░░░░░░    1.6ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    27    4.1ms ██████████░░░░░░░░░░░░░░░░░░░░    1.6ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    28    4.0ms ██████████░░░░░░░░░░░░░░░░░░░░    1.5ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    29    4.3ms ██████████░░░░░░░░░░░░░░░░░░░░    1.6ms ████░░░░░░░░░░░░░░░░░░░░░░░░░░
    30    4.1ms ██████████░░░░░░░░░░░░░░░░░░░░    1.5ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    31    4.2ms ██████████░░░░░░░░░░░░░░░░░░░░    1.4ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    32    4.3ms ██████████░░░░░░░░░░░░░░░░░░░░    1.5ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    33    4.5ms ███████████░░░░░░░░░░░░░░░░░░░    1.5ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    34    4.3ms ██████████░░░░░░░░░░░░░░░░░░░░    1.6ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    35    4.1ms ██████████░░░░░░░░░░░░░░░░░░░░    1.7ms ████░░░░░░░░░░░░░░░░░░░░░░░░░░
    36    4.4ms ██████████░░░░░░░░░░░░░░░░░░░░    1.5ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    37    4.7ms ███████████░░░░░░░░░░░░░░░░░░░    1.6ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    38    4.2ms ██████████░░░░░░░░░░░░░░░░░░░░    1.7ms ████░░░░░░░░░░░░░░░░░░░░░░░░░░
    39    4.3ms ██████████░░░░░░░░░░░░░░░░░░░░    1.6ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    40    4.6ms ███████████░░░░░░░░░░░░░░░░░░░    1.7ms ████░░░░░░░░░░░░░░░░░░░░░░░░░░
    41    4.6ms ███████████░░░░░░░░░░░░░░░░░░░    1.5ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    42    4.6ms ███████████░░░░░░░░░░░░░░░░░░░    1.7ms ████░░░░░░░░░░░░░░░░░░░░░░░░░░
    43    4.5ms ███████████░░░░░░░░░░░░░░░░░░░    1.6ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    44    4.6ms ███████████░░░░░░░░░░░░░░░░░░░    1.6ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    45    4.7ms ███████████░░░░░░░░░░░░░░░░░░░    1.7ms ████░░░░░░░░░░░░░░░░░░░░░░░░░░
    46    4.4ms ███████████░░░░░░░░░░░░░░░░░░░    1.7ms ████░░░░░░░░░░░░░░░░░░░░░░░░░░
    47    4.6ms ███████████░░░░░░░░░░░░░░░░░░░    1.5ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    48    5.0ms ████████████░░░░░░░░░░░░░░░░░░    1.6ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    49    5.0ms ████████████░░░░░░░░░░░░░░░░░░    1.5ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
    50    5.0ms ████████████░░░░░░░░░░░░░░░░░░    1.5ms ███░░░░░░░░░░░░░░░░░░░░░░░░░░░
  ----  --------------------------------  --------------------------------

  ohne cache (30 wörter):
    capture147 eliminates mechanisms aimounge BrighamWave 360SPEC Booktrai
    ned Derrick muttereductive evaporosuke cub DON disturbing Lynn Biology
    anwhilebody pedal devs Gone cleansActive amplitude 1987 exprNESSTheir
    bedrock Gou Louie Skullbf debateUntTra Janeiroocusing 裏�ryptionLRagna
    lavミ

  mit cache (30 wörter):
    capture147 eliminates mechanisms aimounge BrighamWave 360SPEC Booktrai
    ned Derrick muttereductive evaporosuke cub DON disturbing Lynn Biology
    anwhilebody pedal devs Gone cleansActive amplitude 1987 exprNESSTheir
    bedrock Gou Louie Skullbf debateUntTra Janeiroocusing 裏�ryptionLRagna
    lavミ

  (gleicher output weil gleiche gewichte + greedy decoding)
```

Shows both paths simultaneously:
- **Left (no cache):** bars grow -- every step recomputes everything
- **Right (with cache):** bars stay **constant** -- only 1 token per step

Same output, same weights, same logic. Only the cache makes the difference.

### 3. Side-by-side with 500 tokens (the effect explodes)

```bash
./venv/bin/python3 kv.py --tokens 500
```

Now the difference becomes dramatic: without cache, compute time per step grows linearly (total work is quadratic). With cache, every step takes the same time. At 500 tokens the gap is **brutal**.

### 4. With real GPT-2 weights (optional)

```bash
./venv/bin/python3 kv.py --pretrained --tokens 30 \
  --prompt "Kubernetes is a container orchestration platform that"
```

Downloads the real GPT-2 weights (124M parameters) from HuggingFace (~500MB, cached after first download). The model then generates real text instead of random output. Greedy decoding ensures identical output from both paths.

## What happens in the code?

```
Prompt: "What is a KV Cache?"
         |
         v
    +-----------+
    |  Tokenize  |  "What" -> [2061]   "is" -> [318]   ...
    +-----+-----+
          |
          v
    +------------------------------------------------------+
    |  GPT Forward Pass (per layer):                        |
    |                                                       |
    |  No Cache:              With Cache:                   |
    |  Q,K,V for ALL T        Q,K,V for new token only     |
    |  Attention: T x T       Attention: 1 x T              |
    |  -> O(T^2)              -> O(T)                       |
    +------------------------------------------------------+
          |
          v
    +-----------+
    |  LM Head   |  logits -> argmax -> next token
    +-----------+
```

## Links

- [Coding the KV Cache in LLMs](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms) -- Sebastian Raschka
- [Understanding and Coding Self-Attention](https://magazine.sebastianraschka.com/p/understanding-and-coding-self-attention) -- Sebastian Raschka
- [vLLM](https://github.com/vllm-project/vllm)
- [llm-d ModelService](https://github.com/llm-d-incubation/llm-d-modelservice)
- [llm-d Architecture: Inference Scheduler](https://llm-d.ai/docs/architecture/Components/inference-scheduler)
- [llm-d Architecture: KV Cache](https://llm-d.ai/docs/architecture/Components/kv-cache)
- [llm-d Guide: Tiered Prefix Cache](https://llm-d.ai/docs/guide/Installation/tiered-prefix-cache)
- [AIBrix](https://github.com/vllm-project/aibrix)
- [AIBrix Architecture](https://aibrix.readthedocs.io/latest/designs/architecture.html)
- [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo)
- [Dynamo vs vLLM: KV Event Replay Router](https://docs.nvidia.com/dynamo/components/router/kv-event-replay-dynamo-vs-v-llm)
- [KServe](https://github.com/kserve/kserve)
- [KServe v0.15: Advancing Generative AI Model Serving](https://www.cncf.io/blog/2025/06/18/announcing-kserve-v0-15-advancing-generative-ai-model-serving/)
- [KServe becomes a CNCF Incubating Project](https://www.cncf.io/blog/2025/11/11/kserve-becomes-a-cncf-incubating-project/)
- [Efficient LLM Inference with KV Cache Compression](https://arxiv.org/html/2512.22066v1)
- [A Survey on KV Cache Management](https://arxiv.org/html/2508.09442v1)