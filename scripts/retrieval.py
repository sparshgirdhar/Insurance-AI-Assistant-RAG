import chromadb
import ollama


EMBED_MODEL = "nomic-embed-text:v1.5"

client = chromadb.PersistentClient(
    path="vector_db/chroma"
)

collection = client.get_collection(
    "insurance_knowledge"
)

question = "Tell me about Insurellm"

query_embedding = ollama.embed(
    model=EMBED_MODEL,
    input=question
)["embeddings"][0]

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5
)

for doc, meta in zip(
    results["documents"][0],
    results["metadatas"][0]
):
    print("\n" + "=" * 80)
    print(meta)
    print(doc)