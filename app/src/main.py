from fastapi import FastAPI, status, HTTPException
from app.chat.chat import ask
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from app.db.chroma import load_resources


@asynccontextmanager
async def lifespan(app):
    load_resources()
    yield


app = FastAPI(title="Q&A from Intro to ML notes!", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=1)


class AskResponse(BaseModel):
    found: bool
    answer: str | None
    top_distance: float


@app.post("/ask", response_model=AskResponse)
def ask_question(body: AskRequest):
    return ask(body.question)
