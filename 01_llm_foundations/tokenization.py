import tiktoken

encoding = tiktoken.get_encoding("cl100k_base")

text = "I am learning Agentic AI Engineering."

tokens = encoding.encode(text)

print("Original text:", text)
print("Token IDs:", tokens)
print("Number of tokens:", len(tokens))

print("\nIndividual tokens:")

for token in tokens:
    print(token, "->", repr(encoding.decode([token])))

decoded_text = encoding.decode(tokens)

print("\nDecoded text:", decoded_text)
print("Reconstruction successful:", text == decoded_text)