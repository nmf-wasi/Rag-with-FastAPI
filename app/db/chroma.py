import chromadb
from sentence_transformers import SentenceTransformer
from pathlib import Path

DB_DIR = Path(__file__).parent / "chroma_db"

resources = {}
# plain dictionary that holds the model and the client once they’re loaded.

def load_resources():
    resources["model"] = SentenceTransformer("all-MiniLM-L6-v2")
    resources["db"]=chromadb.PersistentClient(path=str(DB_DIR))

def chroma_search_result(question):
    collection = resources["db"].get_collection("notes")
    question_vector = resources["model"].encode(question).tolist()
    return collection.query(query_embeddings=[question_vector], n_results=3)
