# Agentic AI Engineering

A 20-day intensive, implementation-first learning program focused on building reliable, stateful and production-oriented Agentic AI systems.

## Learning Objectives

- Understand LLM architecture and inference fundamentals.
- Build AI agents from scratch.
- Implement tool calling, reasoning and planning workflows.
- Develop stateful agents using LangGraph.
- Implement agent memory, advanced RAG and multi-agent systems.
- Explore MCP and agent interoperability.
- Evaluate, secure and deploy agentic applications.
- Build a substantial flagship Agentic AI project.

## Learning Plan

- **Start Date:** 20 December 2026
- **Duration:** 20 Days
- **Daily Commitment:** 3–4 Hours
- **Primary Language:** Python
- **Primary Framework:** LangGraph
- **Progress:** 2/20 Days (10%)

## Curriculum

| Day | Topic | Status |
|---|---|---|
| 1 | LLM Foundations | Completed |
| 2 | Practical LLM Engineering | Completed |
| 3 | AI Agent Fundamentals | Pending |
| 4 | Tool Calling | Pending |
| 5 | Reasoning, Planning and Agent Patterns | Pending |
| 6 | LangGraph Fundamentals | Pending |
| 7 | Advanced LangGraph Workflows | Pending |
| 8 | Agent Memory and Context Engineering | Pending |
| 9 | Advanced RAG Engineering | Pending |
| 10 | Agentic RAG | Pending |
| 11 | Multi-Agent Systems | Pending |
| 12 | MCP and Interoperability | Pending |
| 13 | Advanced Agent Architectures | Pending |
| 14 | Evaluation and Observability | Pending |
| 15 | Security, Reliability and Optimization | Pending |
| 16 | Flagship Project Architecture | Pending |
| 17 | Core Project Implementation | Pending |
| 18 | Advanced Project Capabilities | Pending |
| 19 | Testing, Evaluation and Deployment | Pending |
| 20 | Finalization and Interview Preparation | Pending |

## Repository Structure

```text
Agentic-AI/
├── 01_llm_foundations/
├── 02_llm_engineering/
├── core/
│   ├── __init__.py
│   └── llm_client.py
├── README.md
├── PROGRESS.md
├── requirements.txt
└── .gitignore
```

Each learning module contains practical implementations of the corresponding concepts. The `core` directory contains reusable components shared across modules.

## Reusable LLM Infrastructure

The reusable LLM client in `core/llm_client.py` currently supports:

- Synchronous and asynchronous inference
- Schema-constrained structured outputs
- Real-time response streaming
- Configurable model parameters and timeouts
- Selective retries with exponential backoff and jitter
- Token usage, latency and generation throughput tracking

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| NumPy and Tiktoken | LLM fundamentals |
| Ollama and Qwen 2.5 7B | Local LLM inference |
| Pydantic | Structured outputs and validation |
| Asyncio | Concurrent execution |
| HTTPX and Tenacity | Communication and reliability |
| Git and GitHub | Version control |

LangGraph and additional technologies will be introduced in subsequent modules.

## Development Setup

### Clone and install dependencies

```bash
git clone https://github.com/Kaushal1712/Agentic-AI-Engineering.git
cd Agentic-AI-Engineering

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### Configure local LLM

Install Ollama from [ollama.com](https://ollama.com/).

```bash
ollama pull qwen2.5:7b
```

Ensure Ollama is running before executing the LLM implementations.

### Run the reusable client demonstration

```bash
python -m 02_llm_engineering.test_client
```

## Engineering Principles

- Implementation-first learning
- Modular and reusable architecture
- Explicit state and context management
- Deterministic validation and execution policies
- Reliability, observability and security
- Incremental development and testing

## Progress Tracking

Daily learning outcomes, practical implementations and key experimental results are documented in [PROGRESS.md](PROGRESS.md).

Completed days represent completed teaching and guided implementations. Independent competency is assessed separately.

## Author

**Kaushal Pokarne**

Computer Engineering | Software Engineering | Generative AI | Agentic AI

[GitHub](https://github.com/Kaushal1712)