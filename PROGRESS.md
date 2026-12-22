# Agentic AI — Learning Progress

## Program Overview

- **Start Date:** 20 December 2026
- **Target Duration:** 20 Days
- **Daily Commitment:** 3–4 Hours
- **Days Completed:** 2/20
- **Overall Progress:** 10%
- **Next Session:** Day 3 — AI Agent Fundamentals

---

## Day 1 — LLM Foundations

**Date:** 20 December 2026

**Status:** Completed

### Concepts Covered

- AI, ML, Deep Learning and Generative AI
- Statistical language models and next-token prediction
- Training versus inference
- Transformer architecture and model types
- Tokenization, embeddings and positional encoding
- Self-attention, QKV projections and causal masking
- Softmax, greedy decoding and sampling strategies
- Model parameters, quantization and post-training
- Context windows, KV caching and hallucinations
- Prompting versus RAG versus fine-tuning

### Practical Implementations

| File | Implementation |
|---|---|
| `tokenization.py` | Tokenization and text reconstruction |
| `self_attention.py` | Scaled dot-product attention and causal masking |
| `sampling.py` | Temperature, greedy, top-k and top-p sampling |

### Key Results

- All three implementations executed successfully.
- Verified tokenization and text reconstruction.
- Verified causal and non-causal attention.
- Verified attention weight normalization.
- Compared probability distributions across sampling strategies.

### Key Learnings

- LLMs generate text through autoregressive next-token prediction.
- Self-attention creates contextual token representations.
- Sampling strategies influence generation behavior.
- Reliable AI systems require engineering controls beyond the LLM.

**Assessment:** Guided implementations completed; independent assessment deferred.

---

## Day 2 — Practical LLM Engineering

**Date:** 21–22 December 2026

**Status:** Completed

### Concepts Covered

- LLM APIs, message roles and conversation state
- Zero-shot and few-shot prompt engineering
- Structured outputs, JSON Schema and Pydantic
- Synchronous and asynchronous inference
- Concurrency versus parallelism
- Streaming, TTFT and performance metrics
- Timeouts, retries and rate limits
- Exponential backoff and jitter
- Reusable LLM client architecture

### Practical Implementations

| File | Implementation |
|---|---|
| `basic_chat.py` | Local LLM integration and metrics |
| `conversation.py` | Multi-turn conversation management |
| `prompt_engineering.py` | Intent classification |
| `structured_outputs.py` | Schema-constrained generation |
| `async_chat.py` | Concurrent LLM requests |
| `streaming.py` | Real-time response streaming |
| `reliability.py` | Selective retries and timeouts |
| `core/llm_client.py` | Reusable LLM infrastructure |
| `test_client.py` | Client integration demonstrations |

### Key Results

| Experiment | Result |
|---|---|
| Cold-start latency | 12.86 s |
| Warm-start latency | 3.03 s |
| Zero-shot classification | 5/6 |
| Few-shot classification | 6/6 |
| Structured output validation | 5/5 |
| Tool-policy compliance | 4/5 |
| Synchronous execution | 6.32 s |
| Asynchronous execution | 6.28 s |
| Time to first visible text | 193 ms |
| Generation throughput | Approximately 29 tokens/s |
| Reliability experiments | 3/3 passed |
| Client demonstrations | 4/4 completed |

### Key Learnings

- Conversation state must be managed explicitly.
- Schema validity does not guarantee business logic correctness.
- Deterministic policies should be enforced through application code.
- Asynchronous execution does not guarantee parallel inference.
- Streaming improves perceived responsiveness.
- Retry policies must distinguish transient and permanent failures.
- Reusable infrastructure reduces code duplication.

**Assessment:** Guided implementations completed; independent assessment deferred.

---

## Pending Improvements

- Independent conceptual and implementation assessments
- Deterministic tool-policy enforcement
- Automated unit and integration testing
- Multiple LLM provider support
- Streaming recovery and connection lifecycle management
- Concurrency limits and execution deadlines

These improvements will be addressed during subsequent modules where relevant.

## Next Session

**Day 3 — Building an AI Agent from Scratch**

Agent architecture, custom tools, tool registry, LLM-based decisions, execution loops, observations, state management and termination conditions.

---

**Note:** Experimental results represent small-scale local development tests, not comprehensive benchmarks. Completed days indicate completed teaching and guided implementations, not independent mastery or production readiness.