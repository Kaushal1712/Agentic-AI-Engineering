import ollama
import time

MODEL = "qwen2.5:7b"

messages = [
    {
        "role": "system",
        "content": "You are an expert AI engineering mentor."
    },
    {
        "role": "user",
        "content": "Explain how an AI agent works in 150 words."
    }
]

# Warm up the model
ollama.chat(
    model=MODEL,
    messages=[
        {"role": "user", "content": "Say hello."}
    ]
)

start_time = time.perf_counter()

stream = ollama.chat(
    model=MODEL,
    messages=messages,
    stream=True,
    options={
        "temperature": 0.2
    }
)

first_token_time = None
full_response = ""
final_chunk = None

print("Streaming response:\n")

for chunk in stream:

    content = chunk.message.content or ""

    if content:

        if first_token_time is None:
            first_token_time = (
                time.perf_counter() - start_time
            )

        print(content, end="", flush=True)

        full_response += content

    if chunk.done:
        final_chunk = chunk


total_time = time.perf_counter() - start_time

print("\n\n" + "=" * 50)
print("Performance Metrics")
print("=" * 50)

if first_token_time is not None:
    print(f"TTFT: {first_token_time:.3f}s")

print(f"Total latency: {total_time:.3f}s")

if final_chunk is not None:

    print("Input tokens:", final_chunk.prompt_eval_count)
    print("Output tokens:", final_chunk.eval_count)

    if final_chunk.eval_duration and final_chunk.eval_count:

        tokens_per_second = (
            final_chunk.eval_count /
            (final_chunk.eval_duration / 1e9)
        )

        print(f"Generation speed: {tokens_per_second:.2f} tokens/sec")

print("Response characters:", len(full_response))