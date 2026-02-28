from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=1000,
                          description="The regulatory question to answer")
    regulation_filter: list[str] | None = Field(
        None,
        description="Filter retrieval to specific regulations. "
                    "Options: 'Basel III', 'DORA', 'PSD2', 'Annual Report', 'BDAI/AI Governance'"
    )
    top_k: int = Field(default=5, ge=1, le=20,
                       description="Number of source chunks to retrieve and cite")
    include_source_text: bool = Field(
        default=False,
        description="Include the raw chunk text in each citation object"
    )
    prompt_version: str | None = Field(
        None,
        description="Override active prompt version (e.g. 'v2'). Defaults to active version."
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "question": "What is the minimum CET1 ratio under Basel III?",
                    "regulation_filter": ["Basel III"],
                    "top_k": 5,
                    "include_source_text": False,
                }
            ]
        }
    }
