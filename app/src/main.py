from fastapi import FastAPI, status, HTTPException
from app.chat.chat import ask
from pydantic import BaseModel, Field

app = FastAPI(title="Q&A from Intro to ML notes!")


class AskRequest(BaseModel):
    question: str = Field(min_length=1)


class AskResponse(BaseModel):
    found: bool
    answer: str | None
    top_distance: float


@app.post("/ask", response_model=AskResponse)
def ask_question(body: AskRequest):
    return ask(body.question)
