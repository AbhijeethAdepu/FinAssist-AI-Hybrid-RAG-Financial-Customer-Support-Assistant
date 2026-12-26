
from fastapi import FastAPI

app = FastAPI(
    title="FinAssist AI",
    description="AI-powered financial customer support assistant using Hybrid RAG.",
    version="1.0.0"
)


@app.get("/")
async def root():
    return {
        "message": "Welcome to FinAssist AI",
        "status": "running"
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "FinAssist AI Backend"
    }
