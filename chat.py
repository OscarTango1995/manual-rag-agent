"""Interactive RAG chatbot. Retrieves relevant chunks from Pinecone and
asks Claude to answer using only that context.
"""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

import config
from config import EMBEDDING_MODEL, LLM_PROVIDER, PINECONE_API_KEY, PINECONE_INDEX_NAME

SYSTEM_PROMPT = """You are a helpful assistant that answers questions about a set of \
manual documents. Answer only using the context below. If the context doesn't contain \
the answer, say you don't know rather than guessing.

Context:
{context}"""


def format_docs(docs) -> str:
    if not docs:
        return "(no relevant context found)"
    parts = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        label = f"{source}" + (f" (page {page + 1})" if page is not None else "")
        parts.append(f"[{label}]\n{doc.page_content}")
    return "\n\n".join(parts)


def build_chain():
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = PineconeVectorStore(
        index_name=PINECONE_INDEX_NAME,
        embedding=embeddings,
        pinecone_api_key=PINECONE_API_KEY,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    if LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(
            model=config.OPENAI_MODEL,
            api_key=config.OPENAI_API_KEY,
            max_tokens=1024,
        )
    elif LLM_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama

        llm = ChatOllama(
            model=config.OLLAMA_MODEL,
            base_url=config.OLLAMA_BASE_URL,
        )
    else:
        from langchain_anthropic import ChatAnthropic

        llm = ChatAnthropic(
            model=config.CLAUDE_MODEL,
            anthropic_api_key=config.ANTHROPIC_API_KEY,
            max_tokens=1024,
        )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ]
    )

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


def main():
    print("Civic Manual Agent — ask a question about your manuals ('exit' to quit)\n")
    chain = build_chain()

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue

        print("Assistant: ", end="", flush=True)
        try:
            for token in chain.stream(question):
                print(token, end="", flush=True)
        except Exception as exc:  # surface API/config errors clearly in a CLI loop
            print(f"\n[error] {exc}")
            continue
        print("\n")


if __name__ == "__main__":
    main()
