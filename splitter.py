from langchain_text_splitters import RecursiveCharacterTextSplitter,Language
from load import load_folder
from collections import Counter

def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        add_start_index=True
    )
    return splitter.split_documents(docs)


if __name__ == "__main__":
    docs = load_folder("uploads")
    chunks = split_docs(docs)

    print("pages:",len(docs))
    print("chunks:",len(chunks))

    for source, count in Counter(c.metadata["source"] for c in chunks).items():
        print(f"{source}: {count} chunks")

    # preview
    for i, chunk in enumerate(chunks[:], 1):
        m = chunk.metadata
        print(f"\n--- Chunk {i} | {m['source']} | page {m['page'] + 1} ---")
        print(chunk.page_content)