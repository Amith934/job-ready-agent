from fastapi import FastAPI, HTTPException

from app.schemas import ChatRequest, ChatResponse
from app.agent import get_career_advice

app = FastAPI(title="Job Ready Career Agent")


@app.get("/")
def root():
    return {"status": "Career Compass API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        reply = get_career_advice(request.message)
        return ChatResponse(reply=reply)
    except Exception as e:
        # Don't leak internal error details to the client — log-worthy detail stays server-side
        raise HTTPException(status_code=500, detail="Failed to generate a response. Please try again.") from e