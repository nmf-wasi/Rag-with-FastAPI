# rag-api: Q&A over my ML notes

A FastAPI endpoint that answers questions using only my own ML course notes.
Flow: question → embed → top 3 chunks from Chroma → distance check → prompt → Gemini → JSON.
This is the API version of `RAG-Basics/9_clean_rag.py`.

## Run

```
pip install -r requirements.txt
python -m app.docs.ingest          # build the database once from notes.txt
uvicorn app.src.main:app --reload  # start the API
```

Try it at `http://127.0.0.1:8000/docs`.

A fresh clone needs three things that are not in the repo: a `.env` file with the Gemini key, `notes.txt` next to `ingest.py`, and the `chroma_db/` folder, which ingest builds. Without ingest, `/ask` fails with "Collection [notes] does not exist".

## 1. Two halves: ingest and query

The API only does the query half. `ingest.py` fills the database. It runs once, or again when `notes.txt` or the chunk settings change.

```python
splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=80)
chunks = splitter.split_text(text)

try:
    db.delete_collection("notes")
except Exception:
    pass
collection = db.create_collection("notes")
```

The cutoff was measured on these settings (200 / 80), so changing them means re-checking it. Ingest deletes the old collection first, because `upsert` only overwrites ids that already exist, so leftover chunks from an older run would stay.

## 2. Search and cutoff

`chroma.py` only searches. The cutoff decision is in `chat.py`, so the API can return the distance to the caller. Chroma always returns 3 chunks, even for an off-topic question, so I check the closest distance before calling Gemini.

```python
top = round(results["distances"][0][0], 2)
if top > CUTOFF:   # CUTOFF = 1.4
    return {"found": False, "answer": None, "top_distance": top}
```

## 3. The endpoint

The question goes in the JSON body. Pydantic rejects an empty question with 422 before my code runs.

```python
class AskRequest(BaseModel):
    question: str = Field(min_length=1)

class AskResponse(BaseModel):
    found: bool
    answer: str | None
    top_distance: float

@app.post("/ask", response_model=AskResponse)
def ask_question(body: AskRequest):
    return ask(body.question)
```

| Case | Status | Body |
|---|---|---|
| Answered | 200 | `{"found": true, "answer": "Classification", "top_distance": 1.02}` |
| Skipped (too far) | 200 | `{"found": false, "answer": null, "top_distance": 1.83}` |
| Empty question | 422 | validation error from Pydantic |

A skipped question is not an error. The request was valid and the server did its job, there was just nothing relevant in the notes. So it returns 200, and `found: false` tells the caller. Gemini can also still reply "I don't know from the notes" inside a `found: true` answer.

Measured through the API:

| Question | Top distance | `found` |
|---|---|---|
| Which one predicts discrete categories? | 1.02 | true |
| What is market-basket analysis? | 0.99 | true |
| What is the capital of France? | 1.83 | false |
| Who won the 2022 World Cup? | 1.76 | false |

## 4. Loading the model (lifespan)

The embedding model and the Chroma client load once when the server starts, inside a `lifespan` function, not at import. They are stored in a `resources` dictionary.

```python
@asynccontextmanager
async def lifespan(app):
    load_resources()
    yield

app = FastAPI(title="Q&A from Intro to ML notes", lifespan=lifespan)
```

I once forgot `lifespan=lifespan` in the `FastAPI(...)` call. The function existed but never ran, and `/ask` failed with `KeyError: 'db'`. `ingest.py` is not a server, so it calls `load_resources()` itself.

## 5. Tests

`ask` is replaced by a fake with `monkeypatch`, so tests never call Gemini or read the database. Without the fake, a test would be slow, use quota, and depend on a live model.

```python
monkeypatch.setattr(main, "ask", fake_ask)
```

It is patched on `main`, not on `chat.py`, because `main.py` copies the name `ask` with `from ... import`. Three tests: empty question → 422, answered → 200 with `found: true`, skipped → 200 with `found: false` and `answer: null`.

`TestClient(app)` is used without `with`, so the lifespan does not run and pytest never loads the model. A test on the real pipeline would need `with TestClient(app) as client:`.

```
pytest -v
```

## Limitations

- The cutoff 1.4 is tuned to this database (20 chunks, size 200, overlap 80) and only a handful of questions. One loosely worded real question scored 1.38, so the margin is thin and a vaguer question could be skipped wrongly. Re-measure with more questions before trusting it.
- Distances shifted slightly between `RAG-Basics` and this project (France 1.87 vs 1.83), so any change to chunking moves the numbers.
- No Docker, CI or deploy yet.