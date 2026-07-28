import json
from pathlib import Path

import chromadb
import ollama
from tqdm import tqdm


CHUNKS_FILE = Path("data/processed/chunks.json")
CHROMA_PATH = "vector_db/chroma"

COLLECTION_NAME = "insurance_knowledge"
EMBED_MODEL = "nomic-embed-text:v1.5"


def load_chunks():
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def get_embedding(text: str):
    response = ollama.embed(
        model=EMBED_MODEL,
        input=text
    )

    return response["embeddings"][0]


def main():
    chunks = load_chunks()

    client = chromadb.PersistentClient(
        path=CHROMA_PATH
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME
    )

    for chunk in tqdm(chunks):

        embedding = get_embedding(
            chunk["text"]
        )

        collection.add(
            ids=[chunk["chunk_id"]],
            documents=[chunk["text"]],
            embeddings=[embedding],
            metadatas=[{
                "category": chunk["category"],
                "source_file": chunk["source_file"],
                "chunk_index": chunk["chunk_index"]
            }]
        )

    print("Done")


if __name__ == "__main__":
    main()