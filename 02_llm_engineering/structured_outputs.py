import ollama
from typing import Literal
from pydantic import BaseModel, Field, ConfigDict, ValidationError

MODEL = "qwen2.5:7b"


class IntentResult(BaseModel):

    model_config = ConfigDict(extra="forbid", strict=True)

    category: Literal[
        "coding",
        "research",
        "calculation",
        "general"
    ]

    reason: str = Field(min_length=1)

    requires_tool: bool


SYSTEM_PROMPT = """
You are an intent classification component
inside an AI agent.

Classify the user's request using these categories:

- coding: programming, debugging or code generation
- research: finding or explaining information
- calculation: mathematical computations
- general: greetings or other requests

Provide a brief reason for your classification.

Tool policy:
- Calculation requests require a calculator.
- Requests for current information require a search tool.
- General explanations and greetings do not require tools.

Return the result according to the provided JSON schema.
"""


def classify_intent(query: str) -> IntentResult:

    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": query
            }
        ],
        format=IntentResult.model_json_schema(),
        options={
            "temperature": 0
        }
    )

    result = IntentResult.model_validate_json(
        response.message.content
    )

    if result.category == "calculation":
        result.requires_tool = True

    return result


queries = [
    "Write a Python function to reverse a linked list.",
    "Explain how transformers work.",
    "Calculate 25 percent of 4800.",
    "What is the latest Python version?",
    "Good morning!"
]


for query in queries:

    print(f"\nQuery: {query}")

    try:
        result = classify_intent(query)

        print("Category:", result.category)
        print("Reason:", result.reason)
        print("Requires tool:", result.requires_tool)

        print("\nStructured JSON:")
        print(result.model_dump_json(indent=4))

    except ValidationError as error:
        print("Validation failed:", error)

    print("-" * 50)