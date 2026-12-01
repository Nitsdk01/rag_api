from fastapi import FastAPI
from pydantic import BaseModel
from rag import rag_answer_with_sources

app=FastAPI()

class AskRequest(BaseModel):
    question:str

class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]

@app.get("/")
def home():
    return {"message": "RAG API is running"}

@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    result=rag_answer_with_sources(request.question)
    return {
        "question": request.question,
        "answer": result["answer"],
        "sources":result["sources"]
    }