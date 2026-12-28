from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from ask import ask
from load import load_pdf
from splitter import split_docs
from embed import store_chunks

app = FastAPI()

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    name = Path(file.filename).name
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")

    path = UPLOAD_DIR / name
    path.write_bytes(file.file.read())

    try:
        chunks = split_docs(load_pdf(str(path)))
    except Exception as e:
        raise HTTPException(400, f"Could not read PDF: {e}")

    if not chunks:
        raise HTTPException(400, "No text found. The PDF may be scanned.")

    store_chunks(chunks)
    return {"file": name, "chunks": len(chunks)}


@app.get("/ask")
def ask_question(question: str):
    return ask(question)