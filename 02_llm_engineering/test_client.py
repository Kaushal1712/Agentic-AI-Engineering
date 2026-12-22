
import asyncio

from typing import Literal
from pydantic import BaseModel, ConfigDict

from core.llm_client import (
    LLMClient,
    LLMConfig
)


client = LLMClient(
    LLMConfig(
        model="qwen2.5:7b",
        temperature=0.2,
        max_tokens=512
    )
)


def make_messages(query):

    return [
        {
            "role": "system",
            "content": "You are a concise AI assistant."
        },
        {
            "role": "user",
            "content": query
        }
    ]


# ----------------------------------------
# Test 1: Normal chat
# ----------------------------------------

def test_chat():

    print("\n=== TEST 1: NORMAL CHAT ===")

    response = client.chat(
        make_messages(
            "Explain Agentic AI in two sentences."
        )
    )

    print(response.content)

    print("\nMetrics:")
    print("Input tokens:", response.input_tokens)
    print("Output tokens:", response.output_tokens)
    print("Total tokens:", response.total_tokens)
    print(f"Latency: {response.latency:.2f}s")
    print(f"Speed: {response.tokens_per_second:.2f} t/s")


# ----------------------------------------
# Test 2: Structured output
# ----------------------------------------

class Intent(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    category: Literal[
        "coding",
        "research",
        "calculation",
        "general"
    ]

    reason: str


def test_structured():

    print("\n=== TEST 2: STRUCTURED OUTPUT ===")

    result = client.structured_chat(
        make_messages(
            "Classify this request: "
            "Write a Python sorting function."
        ),
        Intent
    )

    print(result.model_dump_json(indent=4))


# ----------------------------------------
# Test 3: Asynchronous chat
# ----------------------------------------

async def test_async():

    print("\n=== TEST 3: ASYNC CHAT ===")

    results = await asyncio.gather(

        client.async_chat(
            make_messages(
                "Explain RAG in one sentence."
            )
        ),

        client.async_chat(
            make_messages(
                "Explain embeddings in one sentence."
            )
        )
    )

    for result in results:

        print(result.content)
        print(f"Latency: {result.latency:.2f}s\n")


# ----------------------------------------
# Test 4: Streaming
# ----------------------------------------

def test_stream():

    print("\n=== TEST 4: STREAMING ===")

    for content in client.stream_chat(
        make_messages(
            "Explain tool calling in three sentences."
        )
    ):

        print(content, end="", flush=True)

    print()


# ----------------------------------------
# Execute all demonstrations
# ----------------------------------------

if __name__ == "__main__":

    test_chat()
    test_structured()
    asyncio.run(test_async())
    test_stream()

    print("\nAll client demonstrations completed.")
