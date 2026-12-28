from langchain_ollama import ChatOllama

from embed import vector_store

llm = ChatOllama(model="llama3.2", temperature=0)


def ask(question: str, k: int = 4):
    # 1. retrieve
    docs = vector_store.similarity_search(question, k=k)
    if not docs:
        return {"answer": "No documents stored yet.", "sources": []}

    # 2. build the prompt
    context = "\n\n".join(d.page_content for d in docs)
    messages = [
        ("system",
         "Answer using only the context below. If the answer is not there, "
         "say you don't know.\n\nContext:\n" + context),
        ("human", question),
    ]

    # 3. generate
    answer = llm.invoke(messages).content

    sources = sorted({
        f"{d.metadata['source']} (page {d.metadata['page'] + 1})" for d in docs
    })
    return {"answer": answer, "sources": sources}


if __name__ == "__main__":
    while True:
        question = input("\nAsk (or 'exit'): ").strip()
        if question.lower() == "exit":
            break
        if not question:
            continue

        result = ask(question)
        print("\nAnswer:", result["answer"])
        print("Sources:", ", ".join(result["sources"]))