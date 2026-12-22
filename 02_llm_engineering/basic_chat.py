import ollama
import time

MODEL = "qwen2.5:7b"

messages = [
    {
        "role": "system",
        "content": "You are an expert AI engineering mentor. "
                   "Provide concise and technically accurate answers."
    },
    {
        "role": "user",
        "content": "Explain Agentic AI in three sentences."
    }
]

start_time = time.perf_counter()

response = ollama.chat(
    model=MODEL,
    messages=messages,
    options={
        "temperature": 0.2
    }
)

elapsed_time = time.perf_counter() - start_time

print("Model:", MODEL)

print("\nResponse:")
print(response.message.content)

print("\nPerformance Metrics:")
print("Input tokens:", response.prompt_eval_count)
print("Output tokens:", response.eval_count)
print(f"Total latency: {elapsed_time:.2f} seconds")

if response.eval_duration and response.eval_count:
    tokens_per_second = (
        response.eval_count / (response.eval_duration / 1e9)
    )
    print(f"Generation speed: {tokens_per_second:.2f} tokens/sec")