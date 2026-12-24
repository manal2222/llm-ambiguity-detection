# Model specifications and inference configuration

The five LLMs evaluated in the paper. Revisions of the open-weight models are Hugging Face commit hashes.

| Specification | Claude Sonnet 5 | GPT-5.4 nano | Llama-3-8B-Instruct | Qwen3-8B | Phi-4-mini-instruct |
|---|---|---|---|---|---|
| Developer | Anthropic | OpenAI | Meta | Alibaba (Qwen team) | Microsoft |
| Access | API | API | Open weights | Open weights | Open weights |
| Identifier | claude-sonnet-5 | gpt-5.4-nano-2026-03-17 | meta-llama/Meta-Llama-3-8B-Instruct | Qwen/Qwen3-8B | microsoft/Phi-4-mini-instruct |
| Revision | Provider-hosted | Provider-hosted | 8afb486c | b968826d | cfbefacb |
| Parameters | Not disclosed | Not disclosed | 8.03B | 8.19B | 3.84B |
| Context window (tokens) | 1M | 400K | 8,192 | 32,768 | 131,072 |
| License | Proprietary | Proprietary | Llama 3 | Apache-2.0 | MIT |
| Price, input/output (USD per 1M tokens) | 2.00 / 10.00 | 0.20 / 1.25 | Local inference | Local inference | Local inference |
| Precision | Provider-hosted | Provider-hosted | bfloat16 | bfloat16 | bfloat16 |
| Decoding | Default sampling | Temperature 0, seed 42 | Greedy | Greedy | Greedy |
| Max new tokens | 300 | 300 | 300 | 300 | 300 |
| Reasoning mode | Thinking disabled | Reasoning effort none | No model-specific reasoning mode | Thinking disabled | No model-specific reasoning mode |
| Hardware | Provider-hosted | Provider-hosted | NVIDIA L4 GPU (24 GB) | NVIDIA L4 GPU (24 GB) | NVIDIA L4 GPU (24 GB) |
