import ollama

MODEL = "qwen2.5:7b"

messages = [
    {
        "role": "system",
        "content": "You are a helpful AI assistant. "
                   "Keep your answers concise."
    }
]

print("Local AI Assistant")
print("Type 'exit' to quit.")
print("Type 'reset' to clear conversation history.\n")

while True:

    user_input = input("You: ").strip()

    if not user_input:
        continue

    if user_input.lower() == "exit":
        break

    if user_input.lower() == "reset":
        messages = messages[:1]
        print("Conversation history cleared.\n")
        continue

    messages.append({
        "role": "user",
        "content": user_input
    })

    response = ollama.chat(
        model=MODEL,
        messages=messages,
        options={
            "temperature": 0.2
        }
    )

    assistant_reply = response.message.content

    messages.append({
        "role": "assistant",
        "content": assistant_reply
    })

    print(f"\nAssistant: {assistant_reply}")

    print(f"Messages stored: {len(messages)}")
    print(f"Input tokens: {response.prompt_eval_count}")
    print(f"Output tokens: {response.eval_count}\n")