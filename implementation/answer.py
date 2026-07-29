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

TOP_K = 5 # Number of top relevant context documents to fetch for answering a question
RERANK_K = 14  # candidate pool size fetched before reranking down to TOP_K

ENABLE_RERANKING = True

SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing Insurellm.
Answer questions using the provided context whenever possible.
If the answer cannot be found in the context, say that you don't know.
Do not make up information.
"""

REWRITE_SYSTEM_PROMPT = """
Given the conversation history and a follow-up question, rewrite it as
a standalone question that includes any context needed to understand it alone
(e.g. replace "it"/"that"/"they" with what they refer to). If it's already
standalone, return it unchanged. Output ONLY the rewritten question.
"""

RERANK_SYSTEM_PROMPT = """
You are ranking search results by relevance to a question.
Given a question and a list of numbered candidate passages, return the passage
numbers that best help answer the question, ordered from most to least relevant.
Output ONLY a comma-separated list of numbers, nothing else. Example: 3,0,7,1,5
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


# def fetch_context(question: str, k: int = TOP_K) -> list[Document]:
#     """Fetches top K relevant context documents (chunks) from the vectorstore for a given question."""
#     vectorstore = get_vectorstore()
#     retriever = vectorstore.as_retriever(search_kwargs={"k": k})
#     return retriever.invoke(question)

def fetch_context(question: str, k: int = TOP_K, rerank_results: bool = True) -> list[Document]:
    vectorstore = get_vectorstore()
 
    if not rerank_results:
        return vectorstore.similarity_search(question, k=k)
 
    # Cast a wider net, then rerank down to k -- catches chunks that are
    # relevant but weren't the closest by raw embedding similarity.
    candidates = vectorstore.similarity_search(question, k=max(RERANK_K, k))
    return rerank(question, candidates, top_n=k)


# sends candidate docs to the LLM to rerank top_n in order of relevance
# if llm fails to return a valid list of indices, falls back to the original order
def rerank(question: str, docs: list[Document], top_n: int = TOP_K) -> list[Document]:

    if len(docs) <= top_n:
        return docs
 
    candidates = "\n\n".join(
        f"[{i}] {doc.page_content[:1000]}" for i, doc in enumerate(docs)
    )
    prompt = f"""Question: {question}
 
    Candidate passages:
    {candidates}
    
    Return the {top_n} most relevant passage numbers, most relevant first."""
 
    response = get_llm().invoke(
        [SystemMessage(content=RERANK_SYSTEM_PROMPT), HumanMessage(content=prompt)]
    )
 
    try:
        indices = [int(i.strip()) for i in response.content.strip().split(",")][:top_n]
        reranked = [docs[i] for i in indices if 0 <= i < len(docs)]
        return reranked if reranked else docs[:top_n]
    except (ValueError, IndexError):
        return docs[:top_n]

# Converts retrieved documents into one big string, each prefixed with the source information.
def build_context(docs: list[Document]) -> str:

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

# rewrite follow-up questions into standalone questions
# skips if there is no history or if the question appears to already be standalone
def rewrite_question(question: str, history: list[dict] | None = None) -> str:

    if not history:
        # print(f"\nOriginal Question : {question}")
        # print(f"Rewritten Question: {question}")
        return question  # nothing to condense on the first turn -> skip the extra LLM call

    context_words = {
        "it", "its","they", "them", "their",
        "he", "him", "his","she", "her",
        "this", "that", "these", "those"
    }

    question_words = set(
        question.lower()
        .replace("?", "")
        .replace(".", "")
        .replace(",", "")
        .split()
    )

    # Question looks standalone, skip rewrite
    if not question_words.intersection(context_words):
        # print(f"\nOriginal Question : {question}")
        # print(f"Rewritten Question: {question}")
        return question

    messages = [SystemMessage(content=REWRITE_SYSTEM_PROMPT)]

    for item in history:
        if item["role"] == "user":
            messages.append(HumanMessage(content=item["content"]))
        elif item["role"] == "assistant":
            messages.append(AIMessage(content=item["content"]))

    messages.append(
        HumanMessage(
            content=f"Follow-up question: {question}\n\nStandalone question:"
        )
    )

    response = get_llm().invoke(messages)
    rewritten_question = response.content.strip()

    # print(f"\nOriginal Question : {question}")
    # print(f"Rewritten Question: {rewritten_question}")

    return rewritten_question


# Build messages for the LLM based on the question, context, and conversation history
def build_messages(question: str, context: str, history: list[dict] | None = None):

    messages = [SystemMessage(content=SYSTEM_PROMPT)]

    if history:
        for item in history:
            if item["role"] == "user":
                messages.append(HumanMessage(content=item["content"]))
            elif item["role"] == "assistant":
                messages.append(AIMessage(content=item["content"]))
                
    messages.append(
        HumanMessage(content=f"""
        Context: {context}
        
        Question: {question}""")
        )
    
    return messages


# Main function to answer a question using RAG (Retrieval-Augmented Generation)
def answer_question(question: str, history: list[dict] | None = None):

    rewritten_question = rewrite_question(question, history)
    docs = fetch_context(rewritten_question, rerank_results=ENABLE_RERANKING)
    context = build_context(docs)

    messages = build_messages(question=rewritten_question, context=context, history=history)
    llm = get_llm()
    response = llm.invoke(messages)

    return response.content, docs


# for testing purposes
if __name__ == "__main__":
    answer, docs = answer_question(
        "Tell me about Insurellm"
    )
    print(answer)