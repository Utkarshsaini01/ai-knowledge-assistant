from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import HealthResponse

app = FastAPI(
    title="AI Knowledge Assistant API",
    description="A local-first RAG knowledge assistant.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    return HealthResponse(status="ok", service="ai-knowledge-assistant")


@app.get("/", tags=["system"])
def root() -> dict[str, str]:
    return {"message": "AI Knowledge Assistant API", "docs": "/docs"}
