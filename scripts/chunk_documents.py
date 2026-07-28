import json
from collections import defaultdict
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


KNOWLEDGE_BASE_DIR = Path("data/knowledge-base")
OUTPUT_FILE = Path("data/processed/chunks.json")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100


def load_documents():
    documents = []

    for category_dir in KNOWLEDGE_BASE_DIR.iterdir():
        if not category_dir.is_dir():
            continue

        category = category_dir.name

        for md_file in category_dir.glob("*.md"):
            content = md_file.read_text(encoding="utf-8")

            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "category": category,
                        "source_file": md_file.name,
                    },
                )
            )

    return documents


def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )

    return splitter.split_documents(documents)


def build_chunk_json(chunks):
    output = []

    file_chunk_counts = defaultdict(int)

    for chunk in chunks:
        category = chunk.metadata["category"]
        source_file = chunk.metadata["source_file"]

        file_stem = Path(source_file).stem.lower()
        file_stem = file_stem.replace(" ", "_")

        file_chunk_counts[(category, source_file)] += 1
        chunk_index = file_chunk_counts[(category, source_file)]

        output.append(
            {
                "chunk_id": f"{category}_{file_stem}_chunk_{chunk_index}",
                "category": category,
                "source_file": source_file,
                "chunk_index": chunk_index,
                "text": chunk.page_content,
            }
        )

    return output


def save_chunks(chunks_data):
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks_data, f, indent=2, ensure_ascii=False)


def main():
    print("Loading markdown files...")
    documents = load_documents()

    print(f"Loaded {len(documents)} documents")

    print("Creating chunks...")
    chunks = chunk_documents(documents)

    print(f"Created {len(chunks)} chunks")

    chunks_data = build_chunk_json(chunks)

    save_chunks(chunks_data)

    print(f"Saved chunks to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()