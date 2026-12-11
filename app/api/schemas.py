from typing import List, Optional

from pydantic import BaseModel, Field, model_validator


class AskRequest(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=2000,
        description="Question to ask the RAG system",
    )
    candidate_k: int = Field(default=10, ge=1, le=50)
    top_k: int = Field(default=5, ge=1, le=20)

    @model_validator(mode="after")
    def validate_k_order(self) -> "AskRequest":
        if self.top_k > self.candidate_k:
            raise ValueError("top_k cannot be greater than candidate_k.")
        return self


class SourceResponse(BaseModel):
    source: str


class CitationItem(BaseModel):
    source: str
    page: Optional[int] = None
    section: Optional[str] = None
    chunk_index: Optional[int] = None
    chunk_id: Optional[str] = None
    rerank_score: Optional[float] = None
    rrf_score: Optional[float] = None
    retrieval_sources: List[str] = Field(default_factory=list)
    excerpt: str = ""


class RetrievalInfo(BaseModel):
    candidate_k: int
    top_k: int
    retrieved_count: int


class AskResponse(BaseModel):
    answer: str
    sources: List[str]
    citations: List[CitationItem] = Field(default_factory=list)
    retrieval_info: Optional[RetrievalInfo] = None


class UploadResponse(BaseModel):
    message: str
    filename: str
    doc_type: str
    file_hash: str
    chunks_added: int
    total_chunks: int
    total_documents: int


class DocumentSummary(BaseModel):
    source: str
    doc_type: str
    chunk_count: int
    file_hash: Optional[str] = None
    uploaded_at: Optional[str] = None


class DocumentListResponse(BaseModel):
    total_documents: int
    total_chunks: int
    documents: List[DocumentSummary]


class ChunkPreview(BaseModel):
    chunk_id: str
    chunk_index: Optional[int] = None
    block_type: Optional[str] = None
    page: Optional[int] = None
    section: Optional[str] = None
    text: str


class DocumentDetailResponse(BaseModel):
    source: str
    doc_type: str
    chunk_count: int
    file_hash: Optional[str] = None
    uploaded_at: Optional[str] = None
    chunks: List[ChunkPreview]


class DeleteDocumentResponse(BaseModel):
    message: str
    source: str
    chunks_deleted: int
    total_chunks: int
    total_documents: int


class ReindexDocumentResponse(BaseModel):
    message: str
    source: str
    chunks_indexed: int
    total_chunks: int


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    components: dict
