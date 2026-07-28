"""
implementation/ingest.py

Two-stage ingestion pipeline. Each stage materializes its own artifact so
you can inspect intermediate results and rerun stages independently:

    Stage 1 - CHUNK:  knowledge-base/*.md  ->  data/processed/chunks.json
    Stage 2 - EMBED:  chunks.json          ->  ChromaDB

Both stages are incremental:

    Stage 1 only re-chunks files whose content hash has changed (tracked in
    manifest.json). Unchanged files' chunks are left exactly as they are in
    chunks.json -- no re-splitting, no wasted work.

    Stage 2 treats chunks.json as the source of truth for which chunks
    *should* exist, and Chroma's current ids as what *does* exist. It only
    embeds the difference (chunk_ids missing from Chroma) and removes
    anything stale (chunk_ids no longer in chunks.json -- e.g. because a
    file was edited or deleted).

Because the stages are decoupled, you can also:
    - Rerun only Stage 2 (e.g. after switching embedding models) without
      re-chunking anything.
    - Rerun only Stage 1 to update chunks.json for inspection, without
      touching Chroma at all.

Run:
    python -m implementation.ingest
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import chromadb
import ollama
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm

KNOWLEDGE_BASE_DIR = Path("data/knowledge-base")
MANIFEST_FILE = Path("data/processed/manifest.json")
CHUNKS_FILE = Path("data/processed/chunks.json")
CHROMA_PATH = "vector_db/chroma"

COLLECTION_NAME = "insurance_knowledge"
EMBED_MODEL = "nomic-embed-text:v1.5"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100


# --- Shared helpers ------------------------------------------------------

def load_json(path: Path, default):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_documents() -> list[Document]:
    """Load every markdown file in the knowledge base as a Document."""
    documents = []
    for category_dir in KNOWLEDGE_BASE_DIR.iterdir():
        if not category_dir.is_dir():
            continue
        category = category_dir.name
        for md_file in category_dir.glob("*.md"):
            documents.append(
                Document(
                    page_content=md_file.read_text(encoding="utf-8"),
                    metadata={
                        "category": category,
                        "source_file": md_file.name,
                        "path": str(md_file),  # used only for hashing, not stored
                    },
                )
            )
    return documents


def chunk_document(doc: Document) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents([doc])


def build_chunk_records(doc: Document, chunks: list[Document]) -> list[dict]:
    category = doc.metadata["category"]
    source_file = doc.metadata["source_file"]
    file_stem = Path(source_file).stem.lower().replace(" ", "_")

    return [
        {
            "chunk_id": f"{category}_{file_stem}_chunk_{i}",
            "category": category,
            "source_file": source_file,
            "chunk_index": i,
            "text": chunk.page_content,
        }
        for i, chunk in enumerate(chunks, start=1)
    ]


# --- Stage 1: CHUNK -> chunks.json ------------------------------------------

def run_chunk_stage() -> None:
    """Update chunks.json, re-chunking only new/changed files."""
    print("Stage 1: chunking")

    manifest = load_json(MANIFEST_FILE, {})
    chunks_by_id = {c["chunk_id"]: c for c in load_json(CHUNKS_FILE, [])}

    documents = load_documents()
    seen_keys = set()
    new_count = changed_count = unchanged_count = 0

    for doc in documents:
        category = doc.metadata["category"]
        source_file = doc.metadata["source_file"]
        key = f"{category}/{source_file}"
        seen_keys.add(key)

        current_hash = hash_file(Path(doc.metadata["path"]))
        existing = manifest.get(key)

        if existing and existing["hash"] == current_hash:
            unchanged_count += 1
            continue  # chunks.json already reflects this file -- skip it

        if existing:
            print(f"  changed: {key}")
            for old_id in existing.get("chunk_ids", []):
                chunks_by_id.pop(old_id, None)
            changed_count += 1
        else:
            print(f"  new: {key}")
            new_count += 1

        records = build_chunk_records(doc, chunk_document(doc))
        for record in records:
            chunks_by_id[record["chunk_id"]] = record

        manifest[key] = {
            "hash": current_hash,
            "chunk_ids": [r["chunk_id"] for r in records],
        }

    # Files removed from the knowledge base entirely
    deleted_keys = set(manifest.keys()) - seen_keys
    for key in deleted_keys:
        print(f"  deleted: {key}")
        for old_id in manifest[key].get("chunk_ids", []):
            chunks_by_id.pop(old_id, None)
        del manifest[key]

    save_json(CHUNKS_FILE, list(chunks_by_id.values()))
    save_json(MANIFEST_FILE, manifest)

    print(
        f"  new: {new_count}, changed: {changed_count}, "
        f"unchanged (skipped): {unchanged_count}, deleted: {len(deleted_keys)}"
    )
    print(f"  chunks.json now has {len(chunks_by_id)} chunks\n")


# --- Stage 2: EMBED -> ChromaDB ----------------------------------------------

def get_embedding(text: str) -> list[float]:
    response = ollama.embed(model=EMBED_MODEL, input=text)
    return response["embeddings"][0]


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(name=COLLECTION_NAME)


def run_embed_stage() -> None:
    """Sync Chroma to match chunks.json -- embed only what's missing."""
    print("Stage 2: embedding")

    chunks_by_id = {c["chunk_id"]: c for c in load_json(CHUNKS_FILE, [])}

    collection = get_collection()
    existing_ids = set(collection.get(include=[])["ids"])
    desired_ids = set(chunks_by_id.keys())

    to_add = desired_ids - existing_ids
    to_remove = existing_ids - desired_ids
    already_embedded = desired_ids & existing_ids

    if to_remove:
        collection.delete(ids=list(to_remove))
        print(f"  removed {len(to_remove)} stale chunks from Chroma")

    for chunk_id in tqdm(sorted(to_add), desc="  embedding"):
        record = chunks_by_id[chunk_id]
        embedding = get_embedding(record["text"])
        collection.add(
            ids=[record["chunk_id"]],
            documents=[record["text"]],
            embeddings=[embedding],
            metadatas=[
                {
                    "category": record["category"],
                    "source_file": record["source_file"],
                    "chunk_index": record["chunk_index"],
                }
            ],
        )

    print(
        f"  embedded {len(to_add)} new chunks, "
        f"skipped {len(already_embedded)} already-embedded chunks\n"
    )


# --- Entry point ---------------------------------------------------------------

def main():
    run_chunk_stage()
    run_embed_stage()
    print("Ingest complete.")


if __name__ == "__main__":
    main()