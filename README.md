![AIF Salvia](charts/banner.png)

# AIF Salvia

A small model that reads another reasoning model's raw chain of thought as it streams and writes a short title plus a high-level summary in real time. It runs behind an OpenAI-compatible gateway: the client's `reasoning_content` is the live summary, `reasoning_title` is the title, and the answer passes through untouched.

[aif.fuzzing.uk](https://aif.fuzzing.uk) · [Hugging Face](https://huggingface.co/Artificially-Intelligent-Foundation/aif-salvia) · [AIF org](https://huggingface.co/Artificially-Intelligent-Foundation)

## Specification

| Specification | Value |
|---|---|
| Model | AIF Salvia (1.7B params, fp16) |
| Base model | Spark-X2.6-1.7B |
| Size | 3.4 GB fp16 · 1.1 GB Q4_K_M GGUF |
| Output | title + rolling summary deltas |
| Streaming | persistent KV cache, one session per request |
| Thinking | off (the summarizer emits no reasoning tokens) |
| Request field | `reasoning_mode`: `summary` (default) or `off` |
| Latency | title and first summary at ~3.5 s after request (DeepSeek upstream, Apple M5) |
| Languages | English |
| License | Source-available, MITNC Strict |

## How it works

The gateway speaks the OpenAI chat-completions API. It forwards the request to any OpenAI-compatible reasoning model, keeps the upstream's raw `reasoning_content` out of the response, and pipes it into a persistent Spark-1.7B summarizer session instead.

![Pipeline](charts/pipeline.png)

- Raw reasoning tokens arrive; the gateway batches them into sentence-sized chunks and feeds each chunk to the summarizer as a new turn.
- First chunk returns `<title>…</title><summary>…</summary>`; later chunks return only the new sentence, so the client's `reasoning_content` accumulates like a normal reasoning stream.
- The answer `content` is forwarded unchanged once the upstream starts answering.
- `reasoning_mode: "off"` drops reasoning entirely.

The title arrives early and the summary streams while the model is still thinking:

![Streaming timeline](charts/timeline.png)

## Example

```
$ python client.py "Alice is older than Bob, Bob is older than Carol, Carol is older than Dan. Who is the oldest, and how did you figure it out?"

[3.50s TITLE] Who is the oldest
[3.50s SUM+]  I'm following the age comparisons in order to find the top of the chain.
[5.13s SUM+]  The chain leads to Alice as the oldest.
content:      The oldest is **Alice**.
```

```
$ python client.py "A store sells 12 apples at $3 each and 7 oranges at $2 each. What is the total cost?"

[3.64s TITLE] Total cost of the fruit order
[3.64s SUM+]  I'm working out the total cost of 12 apples and 7 oranges. The two subtotals are being added for the total.
content:      The total cost is **$50**.
```

## Quickstart

```bash
pip install -r requirements.txt

# point the gateway at any OpenAI-compatible reasoning model
UPSTREAM_BASE_URL=https://api.deepseek.com/v1 \
UPSTREAM_API_KEY=sk-... \
UPSTREAM_MODEL=deepseek-reasoner \
python gateway.py          # http://127.0.0.1:8097/v1

# streaming client demo
python client.py "A train travels at 60 km/h for 2 hours, then at 40 km/h for 3 hours. How far does it go in total?"
```

The weights live on Hugging Face. Pull them next to the code once:

```bash
hf download Artificially-Intelligent-Foundation/aif-salvia --include "model/*" --local-dir .
```

AIF Salvia then loads `model/` directly. Set `COMPACTOR_MODEL_DIR` to point at a different directory.

Streaming response fields:

| field | meaning |
|---|---|
| `delta.reasoning_title` | short title, sent once |
| `delta.reasoning_content` | summary deltas, streaming while the model thinks |
| `delta.content` | the answer, passed through |

Non-streaming responses carry `message.reasoning_title`, `message.reasoning_content` (full summary) and `message.content`.

## Files

This repository (GitHub) carries the code and charts. The weights and the GGUF live on [Hugging Face](https://huggingface.co/Artificially-Intelligent-Foundation/aif-salvia):

- `model/` (Hugging Face): AIF Salvia weights (`model.safetensors`, config, tokenizer)
- `gguf/aif-salvia-Q4_K_M.gguf` (Hugging Face): 4-bit GGUF (1.1 GB)
- `summarizer.py`: streaming summarizer session (persistent KV cache)
- `gateway.py`: OpenAI-compatible gateway (port 8097)
- `client.py`, `examples/demo.py`: streaming client
- `make_charts.py`, `charts/`: banner, pipeline, timeline
- `requirements.txt`, `LICENSE`, `CLAUDE.md`, `NOTICE`

## Safety

AIF Salvia rewrites the reasoning text a client sees. It does not change or filter the answer. The summary can drop detail, so treat it as a readable note about the reasoning and not as a verified record. Summaries were trained on synthetic reasoning traces plus a small set of real traces; wording can repeat or drift on unusual inputs.

## License

This project is source-available under MITNC Strict (Zenith Source-Available No-Claude License v1.0). Claude Code, Anthropic models and agents, and tools that transmit covered material to Anthropic are not authorized. See LICENSE.
