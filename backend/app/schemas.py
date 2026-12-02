from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    service: str


class QueryRequest(BaseModel):
    question: str


class Source(BaseModel):
    document_id: str
    filename: str
    page: int | None = None
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]
