from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader


def load_pdf(path: str):
    if not Path(path).is_file():
        raise FileNotFoundError(f"File not found: {path}")

    reader = PdfReader(path)
    return [
        Document(
            page_content=page.extract_text() or "",
            metadata={"source": path, "page": number},
        )
        for number, page in enumerate(reader.pages)
    ]


def load_folder(folder: str = "uploads"):
    docs = []
    pdfs = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() == ".pdf")

    for pdf in pdfs:
        try:
            pages = load_pdf(str(pdf))
        except Exception as e:  # one bad file shouldn't stop the rest
            print(f"Skipped {pdf.name}: {e}")
            continue
        docs.extend(pages)
        print(f"Loaded {pdf.name}: {len(pages)} pages")

    if __name__ == "__main__":
        for doc in docs[:2]:
            print("\n--- Page", doc.metadata["page"] + 1, "---")
            print(doc.page_content[:500])

        if not any(doc.page_content.strip() for doc in docs):
            print("No text found. This may be a scanned PDF that needs OCR.")

    return docs


