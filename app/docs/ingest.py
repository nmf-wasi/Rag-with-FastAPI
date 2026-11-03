from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.db.chroma import resources, load_resources

load_resources()
model = resources["model"]
db = resources["db"]

NOTES_PATH = Path(__file__).parent / "notes.txt"
# read and chunk
text = NOTES_PATH.read_text(encoding="utf-8")  # reads the whole file into one string

splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=80)
chunks = splitter.split_text(text)
embeddings = model.encode(chunks).tolist()
print(f"Chunks : {len(chunks)}")

try:
    db.delete_collection("notes")
except Exception:
    pass
collection = db.create_collection("notes")

collection.upsert(
    ids=[str(i) for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings,
    metadatas=[{"source": "notes.txt", "chunk": i} for i in range(len(chunks))],
)

print(f"stored : {collection.count()}")
