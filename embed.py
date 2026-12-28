from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from load import load_folder
from splitter import split_docs

embeddings = OllamaEmbeddings(model="nomic-embed-text")

vector_store = Chroma(
    collection_name="docs",
    embedding_function=embeddings,
    persist_directory="chroma_langchain",  # saved on your disk
)


def store_chunks(chunks, batch_size: int = 100):
    # remove old chunks of these files, so re-running doesn't duplicate
    for source in {c.metadata["source"] for c in chunks}:
        old_ids = vector_store.get(where={"source": source})["ids"]
        if old_ids:
            vector_store.delete(ids=old_ids)

    ids = [
        f"{c.metadata['source']}-p{c.metadata['page']}-{c.metadata['start_index']}"
        for c in chunks
    ]

    for i in range(0, len(chunks), batch_size):
        vector_store.add_documents(
            chunks[i:i + batch_size], ids=ids[i:i + batch_size]
        )
        print(f"Stored {min(i + batch_size, len(chunks))}/{len(chunks)}")


if __name__ == "__main__":
    chunks = split_docs(load_folder("uploads"))

    if not chunks:
        raise SystemExit("No chunks to store. Check your uploads folder.")

    store_chunks(chunks)

    # quick retrieval test
    for doc in vector_store.similarity_search("What is this document about?", k=3):
        print(f"\n--- {doc.metadata['source']} | page {doc.metadata['page'] + 1} ---")
        print(doc.page_content[:300])