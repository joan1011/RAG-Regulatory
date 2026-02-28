from pydantic import BaseModel, Field


class Citation(BaseModel):
    source_number: int = Field(..., description="[Source N] number as used in the answer")
    source_id: str
    source_name: str
    url: str
    authority: str
    regulation: str
    page_num: int | None = None
    section_path: str | None = None
    relevance_score: float = Field(..., description="Cross-encoder relevance score")
    chunk_text: str | None = Field(None, description="Raw chunk text (only if include_source_text=True)")


class ResponseMetadata(BaseModel):
    total_latency_ms: int
    retrieval_latency_ms: int | None = None
    rerank_latency_ms: int | None = None
    generation_latency_ms: int | None = None
    chunks_retrieved: int
    chunks_after_rerank: int
    prompt_version: str
    llm_model: str
    embedding_model: str = ""


class QueryResponse(BaseModel):
    question: str
    answer: str | None = Field(None, description="The grounded answer. Null if declined.")
    declined: bool = Field(..., description="True if the system declined to answer due to insufficient evidence.")
    decline_reason: str | None = Field(None, description="Reason for declining (if declined=True)")
    citations: list[Citation] = Field(default_factory=list)
    metadata: ResponseMetadata

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "question": "What is the minimum CET1 ratio?",
                    "answer": "The minimum CET1 ratio is 4.5% [Source 1].",
                    "declined": False,
                    "decline_reason": None,
                    "citations": [
                        {
                            "source_number": 1,
                            "source_id": "bis_d424",
                            "source_name": "Basel III Finalising Reforms",
                            "url": "https://www.bis.org/bcbs/publ/d424.pdf",
                            "authority": "BIS/BCBS",
                            "regulation": "Basel III",
                            "page_num": 12,
                            "section_path": "Chapter 3 > Article 5",
                            "relevance_score": 0.92,
                        }
                    ],
                    "metadata": {
                        "total_latency_ms": 1850,
                        "retrieval_latency_ms": 320,
                        "rerank_latency_ms": 180,
                        "generation_latency_ms": 1200,
                        "chunks_retrieved": 20,
                        "chunks_after_rerank": 5,
                        "prompt_version": "v1",
                        "llm_model": "claude-sonnet-4-6",
                        "embedding_model": "BAAI/bge-large-en-v1.5",
                    },
                }
            ]
        }
    }


class DocumentInfo(BaseModel):
    source_id: str
    source_name: str
    authority: str
    regulation: str
    url: str
    chunk_count: int


class HealthResponse(BaseModel):
    status: str
    chroma_total_chunks: int
    bm25_indexed: bool
    version: str
