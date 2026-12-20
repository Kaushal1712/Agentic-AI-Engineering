# Agentic AI — Learning Progress

## Program Overview

- **Start Date:** 20 December 2026
- **Target Duration:** 20 Days
- **Daily Commitment:** 3–4 Hours
- **Days Completed:** 1/20
- **Current Phase:** LLM Engineering
- **Next Day:** Day 2 — Practical LLM Engineering

---

## Day 1 — Accelerated LLM Foundations

**Date:** 20 December 2026

**Status:** Teaching and Implementation Completed

### Theoretical Concepts

- [x] AI, ML, Deep Learning and Generative AI
- [x] Statistical language models and n-grams
- [x] Next-token prediction
- [x] Training versus inference
- [x] Transformer architecture
- [x] Encoder-only, decoder-only and encoder-decoder architectures
- [x] Tokenization and embeddings
- [x] Positional encoding and RoPE fundamentals
- [x] Query, Key and Value projections
- [x] Scaled dot-product attention
- [x] Self-attention and causal masking
- [x] Softmax and probability distributions
- [x] Greedy decoding
- [x] Temperature, top-k and top-p sampling
- [x] Model parameters and quantization
- [x] Pretraining, fine-tuning and post-training
- [x] Context windows and KV caching
- [x] LLM hallucinations and limitations
- [x] Prompting versus RAG versus fine-tuning

### Practical Implementations

#### 1. Tokenization

**File:** `01_llm_foundations/tokenization.py`

- Implemented tokenization using Tiktoken.
- Examined token IDs and subword representations.
- Verified successful text reconstruction.
- Observed the difference between word count and token count.

**Result:** Successfully executed.

#### 2. Self-Attention

**File:** `01_llm_foundations/self_attention.py`

- Implemented scaled dot-product attention using NumPy.
- Generated Query, Key and Value projections.
- Implemented numerically stable softmax.
- Implemented optional causal masking.
- Compared causal and non-causal attention matrices.
- Verified that attention weight rows sum to one.

**Result:** Both attention modes successfully executed.

#### 3. Sampling Strategies

**File:** `01_llm_foundations/sampling.py`

- Implemented temperature scaling.
- Implemented greedy token selection.
- Implemented top-k sampling.
- Implemented top-p sampling.
- Compared probability distributions at different temperatures.
- Generated tokens using probabilistic sampling.

**Result:** Successfully executed.

### Development Environment

- Python 3.14.2
- Virtual environment
- NumPy
- Tiktoken
- VS Code
- Dependency tracking using requirements.txt

### Key Takeaways

- LLMs generate text autoregressively through next-token prediction.
- Self-attention creates contextual token representations.
- Causal masking prevents future-token information leakage.
- Sampling strategies influence generation behavior.
- Context management is essential for efficient agent execution.
- Quantization reduces model weight storage requirements.
- Reliable AI systems require engineering controls beyond the LLM itself.

### Assessment

- All three guided implementations executed successfully.
- Conceptual and interview questions reviewed with explanations.
- Independent conceptual assessment deferred.
- Independent implementation competency remains to be evaluated.

### Remaining Improvements

- Independently reproduce the attention and sampling implementations.
- Strengthen architectural explanations without referring to notes.
- Reassess conceptual understanding during subsequent practical sessions.

### Next Session

Day 2 — Practical LLM Engineering

- LLM API architecture
- Message roles and prompt engineering
- Structured outputs and Pydantic
- Synchronous and asynchronous execution
- Streaming
- Retries, timeouts and rate limits
- Token usage, latency and cost
- Reusable LLM client implementation