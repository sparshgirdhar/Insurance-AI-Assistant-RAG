from functools import lru_cache
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_openai import ChatOpenAI

from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

load_dotenv(override=True)

CHROMA_PATH = "vector_db/chroma"
COLLECTION_NAME = "insurance_knowledge"

EMBED_MODEL = "nomic-embed-text:v1.5"
LLM_MODEL = "gpt-4.1-nano"

TOP_K = 5

SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing Insurellm.
Answer questions using the provided context whenever possible.
If the answer cannot be found in the context, say that you don't know.
Do not make up information.
"""

@lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    """Initializes and caches the LLM instance."""
    return ChatOpenAI(model=LLM_MODEL, temperature=0)

@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    """Initializes and caches the Chroma vectorstore instance."""
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    return Chroma(collection_name=COLLECTION_NAME, persist_directory=CHROMA_PATH, embedding_function=embeddings)


def fetch_context(question: str, k: int = TOP_K) -> list[Document]:
    """Fetches top K relevant context documents (chunks) from the vectorstore for a given question."""
    vectorstore = get_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    return retriever.invoke(question)


def build_context(docs: list[Document]) -> str:
    """Converts retrieved documents into one big string, each prefixed with the source information."""
    sections = []

    for doc in docs:
        category = doc.metadata.get("category", "unknown")
        source_file = doc.metadata.get("source_file", "unknown")

        section = (
            f"Source: {category}/{source_file}\n"
            f"{doc.page_content}"
        )
        sections.append(section)

    return "\n\n---\n\n".join(sections)


# Build messages for the LLM based on the question, context, and conversation history
def build_messages(question: str, context: str, history: list[dict] | None = None):

    messages = [
        SystemMessage(content=SYSTEM_PROMPT)
    ]

    if history:
        for item in history:

            if item["role"] == "user":
                messages.append(
                    HumanMessage(
                        content=item["content"]
                    )
                )

            elif item["role"] == "assistant":
                messages.append(
                    AIMessage(
                        content=item["content"]
                    )
                )

    messages.append(HumanMessage(
        content=f"""
        Context:
        {context}
        
        Question:
        {question}
    """)
    )
    return messages


# Main function to answer a question using RAG (Retrieval-Augmented Generation)
def answer_question(question: str, history: list[dict] | None = None):

    docs = fetch_context(question)
    context = build_context(docs)

    messages = build_messages(question=question, context=context, history=history)
    llm = get_llm()
    response = llm.invoke(messages)

    return response.content, docs


# for testing purposes
if __name__ == "__main__":
    answer, docs = answer_question(
        "Tell me about Insurellm"
    )
    print(answer)

    # sample_query = "Who is Avery?"

    # docs_1 = fetch_context(sample_query, k=1)
    # docs_10 = fetch_context(sample_query, k=10)

    # print("Count with k=1:", len(docs_1))
    # print("Count with k=10:", len(docs_10))