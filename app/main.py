from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.schemas import ChatRequest, ChatResponse
from app.agent import get_career_advice

app = FastAPI(title="Job Ready Career Agent")

# Serve the static chat UI files
app.mount("/static", StaticFiles(directory="app/static"), name="static")


@app.get("/")
def root():
    return {"status": "Career Compass API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ui")
def chat_ui():
    return FileResponse("app/static/index.html")


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        reply = get_career_advice(request.message)
        return ChatResponse(reply=reply)
    except Exception as e:
        raise HTTPException(status_code=500, detail="Failed to generate a response. Please try again.") from e