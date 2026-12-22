import asyncio
import time
import ollama

MODEL = "qwen2.5:7b"

QUERIES = [
    "Explain RAG in two sentences.",
    "Explain AI agents in two sentences.",
    "Explain embeddings in two sentences."
]

OPTIONS = {
    "temperature": 0,
    "num_predict": 100
}


def sync_chat(query):

    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "user", "content": query}
        ],
        options=OPTIONS
    )

    return response.message.content


async def async_chat(client, query):

    response = await client.chat(
        model=MODEL,
        messages=[
            {"role": "user", "content": query}
        ],
        options=OPTIONS
    )

    return response.message.content


def run_sync():

    start = time.perf_counter()

    results = [
        sync_chat(query)
        for query in QUERIES
    ]

    elapsed = time.perf_counter() - start

    return results, elapsed


async def run_async():

    client = ollama.AsyncClient()

    start = time.perf_counter()

    results = await asyncio.gather(
        *[
            async_chat(client, query)
            for query in QUERIES
        ]
    )

    elapsed = time.perf_counter() - start

    return results, elapsed


if __name__ == "__main__":

    # Warm up the model before benchmarking
    print("Warming up model...")
    sync_chat("Say hello.")

    print("\nRunning synchronous requests...")
    sync_results, sync_time = run_sync()

    print("\nRunning asynchronous requests...")
    async_results, async_time = asyncio.run(
        run_async()
    )

    for i, query in enumerate(QUERIES):

        print(f"\nQuery: {query}")
        print("Sync:", sync_results[i])
        print("Async:", async_results[i])
        print("-" * 50)

    print("\nPerformance Comparison")
    print(f"Synchronous: {sync_time:.2f}s")
    print(f"Asynchronous: {async_time:.2f}s")
    print(f"Speedup: {sync_time / async_time:.2f}x")