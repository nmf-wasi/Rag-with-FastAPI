import chromadb
from sentence_transformers import SentenceTransformer
from pathlib import Path

DB_DIR = Path(__file__).parent / "chroma_db"

model = SentenceTransformer("all-MiniLM-L6-v2")
db = chromadb.PersistentClient(path=str(DB_DIR))


def chroma_search_result(question):
    collection = db.get_collection("notes")
    question_vector = model.encode(question).tolist()
    return collection.query(query_embeddings=[question_vector], n_results=3)
