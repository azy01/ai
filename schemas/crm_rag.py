from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class CRMInteraction(BaseModel):
    account_id: str = Field(..., description="Unique account identifier")
    customer_name: str
    timestamp: str = Field(..., description="ISO 8601 timestamp")
    interaction_type: str = Field(..., description="Call, Email, Demo, Support Ticket, Meeting")
    notes: str = Field(..., description="Detailed notes of the interaction")
    deal_stage: Optional[str] = Field(None, description="Prospecting, Engaging, Proposal, Closing, Won, Lost")
    deal_value: Optional[float] = Field(None, description="Monetary deal value if applicable")


class CRMIngestBatch(BaseModel):
    records: List[CRMInteraction]


class CRMIngestFileRequest(BaseModel):
    file_path: str = Field(default="./data/mock_crm_interactions.csv", description="Path to local CSV dataset")


class CRMDatasetDirectoryRequest(BaseModel):
    dir_path: str = Field(default="crm dataset", description="Directory path containing CRM CSV files")
    max_records: Optional[int] = Field(default=None, description="Optional cap on records to index (e.g. 500 for fast dev)")


class CRMIngestResponse(BaseModel):
    status: str
    ingested_count: int
    account_ids: List[str]


class CRMDatasetIngestResponse(BaseModel):
    status: str
    accounts_count: int
    opportunities_ingested: int
    sample_accounts: List[str]
    storage_engine: str


class CRMQueryRequest(BaseModel):
    account_id: Optional[str] = None
    query: str
    top_k: int = Field(default=4, ge=1, le=20)
    max_tokens: Optional[int] = Field(default=1500, description="tiktoken budget limit")


class RetrievedContext(BaseModel):
    content: str
    metadata: Dict[str, Any]
    token_count: int


class CRMQueryResponse(BaseModel):
    query: str
    total_tokens: int
    context_chunks: List[RetrievedContext]


class MapReduceSummaryRequest(BaseModel):
    account_id: str = Field(..., description="Account name or ID (e.g. 'Acme Corporation', 'Cancity')")
    focus_area: Optional[str] = "Deal velocity, blocker mitigation, and next critical milestones"
    max_context_tokens: int = Field(default=2500, description="Budget cap enforced via tiktoken")


class MapReduceSummaryResponse(BaseModel):
    account_id: str
    intermediate_chunk_summaries: List[str]
    final_executive_summary: str
    total_tokens_consumed: int
    estimated_cost_usd: float = 0.0
