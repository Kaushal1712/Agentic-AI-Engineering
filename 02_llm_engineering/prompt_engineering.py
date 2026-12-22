import ollama

MODEL = "qwen2.5:7b"

ZERO_SHOT_PROMPT = """
Classify the user's request into exactly one category:

- coding
- research
- calculation
- general

Return only the category name.
"""

FEW_SHOT_PROMPT = """
You are an intent classification component
inside an AI agent.

Classify the user's request into exactly one category:

- coding: programming, debugging or code generation
- research: finding or explaining information
- calculation: mathematical computations
- general: greetings or other requests

Examples:

Request: Fix this Python function.
Category: coding

Request: Explain how transformers work.
Category: research

Request: What is 15 percent of 800?
Category: calculation

Request: Good morning!
Category: general

Return only the category name.
Do not provide explanations.
"""


def classify_intent(query, system_prompt):

    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": query
            }
        ],
        options={
            "temperature": 0
        }
    )

    return response.message.content.strip()


queries = [
    "Write a Python function to reverse a linked list.",
    "Explain the architecture of GPT models.",
    "Calculate 25 percent of 4800.",
    "Hello, how are you?",
    "Compare Python and Java for backend development.",
    "Debug my code and calculate its execution time."
]

for query in queries:

    zero_shot = classify_intent(
        query, ZERO_SHOT_PROMPT
    )

    few_shot = classify_intent(
        query, FEW_SHOT_PROMPT
    )

    print(f"\nQuery: {query}")
    print(f"Zero-shot: {zero_shot}")
    print(f"Few-shot: {few_shot}")
    print("-" * 50)