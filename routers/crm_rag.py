import os
import shutil
import tempfile
from fastapi import APIRouter, HTTPException, Depends, UploadFile, File
from schemas.crm_rag import (
    CRMIngestBatch,
    CRMIngestFileRequest,
    CRMDatasetDirectoryRequest,
    CRMIngestResponse,
    CRMDatasetIngestResponse,
    CRMQueryRequest,
    CRMQueryResponse,
    RetrievedContext,
    MapReduceSummaryRequest,
    MapReduceSummaryResponse,
)
from services.crm_rag_service import CRMRAGService
from services.context_optimizer import ContextOptimizerService
from core.config import settings

router = APIRouter(prefix="/crm-rag", tags=["CRM RAG & Context Optimization"])

_crm_service = CRMRAGService()


def get_crm_service() -> CRMRAGService:
    return _crm_service


def get_context_optimizer() -> ContextOptimizerService:
    return ContextOptimizerService(settings.TIKTOKEN_ENCODING)


@router.post("/ingest-dataset", response_model=CRMDatasetIngestResponse)
async def ingest_crm_dataset_directory(
    payload: CRMDatasetDirectoryRequest,
    service: CRMRAGService = Depends(get_crm_service),
):
    """
    Ingests the complete multi-table CRM dataset from the 'crm dataset' folder
    (accounts.csv, products.csv, sales_teams.csv, sales_pipeline.csv),
    denormalizes the records into rich semantic documents, and indexes them in ChromaDB.
    """
    if not os.path.exists(payload.dir_path):
        raise HTTPException(
            status_code=404,
            detail=f"CRM dataset directory not found at: {payload.dir_path}",
        )

    try:
        return service.ingest_crm_dataset_directory(
            dir_path=payload.dir_path,
            max_records=payload.max_records,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to ingest CRM dataset: {str(e)}")


@router.post("/ingest", response_model=CRMIngestResponse)
async def ingest_crm_data(
    payload: CRMIngestBatch,
    service: CRMRAGService = Depends(get_crm_service),
):
    """Ingests structured CRM interactions (JSON payload) into ChromaDB and the local vector index."""
    if not payload.records:
        raise HTTPException(status_code=400, detail="No CRM records provided for ingestion.")

    count = service.ingest_interactions(payload.records)
    account_ids = list(set(r.account_id for r in payload.records))
    return CRMIngestResponse(
        status="success",
        ingested_count=count,
        account_ids=account_ids,
    )


@router.post("/ingest-file", response_model=CRMIngestResponse)
async def ingest_crm_from_file_path(
    payload: CRMIngestFileRequest,
    service: CRMRAGService = Depends(get_crm_service),
):
    """Ingests CRM interaction logs directly from a local CSV file path."""
    if not os.path.exists(payload.file_path):
        raise HTTPException(status_code=404, detail=f"File not found: {payload.file_path}")

    try:
        count = service.ingest_csv_file(payload.file_path)
        return CRMIngestResponse(
            status="success",
            ingested_count=count,
            account_ids=list(set(d["metadata"]["account_id"] for d in service._doc_store)),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to ingest CSV: {str(e)}")


@router.post("/ingest-csv", response_model=CRMIngestResponse)
async def ingest_crm_csv_upload(
    file: UploadFile = File(...),
    service: CRMRAGService = Depends(get_crm_service),
):
    """Uploads and ingests a custom CRM interactions CSV file."""
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        count = service.ingest_csv_file(tmp_path)
        return CRMIngestResponse(
            status="success",
            ingested_count=count,
            account_ids=list(set(d["metadata"]["account_id"] for d in service._doc_store)),
        )
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@router.post("/query", response_model=CRMQueryResponse)
async def query_crm_context(
    payload: CRMQueryRequest,
    service: CRMRAGService = Depends(get_crm_service),
    optimizer: ContextOptimizerService = Depends(get_context_optimizer),
):
    """Retrieves relevant CRM interactions, applying tiktoken budget optimization."""
    budget = payload.max_tokens or settings.MAX_PROMPT_TOKENS
    retrieved = service.retrieve_context(
        account_id=payload.account_id,
        query=payload.query,
        top_k=payload.top_k,
        max_tokens=budget,
    )

    chunks = [
        RetrievedContext(
            content=doc["content"],
            metadata=doc["metadata"],
            token_count=optimizer.count_tokens(doc["content"]),
        )
        for doc in retrieved
    ]
    total_tokens = sum(c.token_count for c in chunks)

    return CRMQueryResponse(
        query=payload.query,
        total_tokens=total_tokens,
        context_chunks=chunks,
    )


@router.post("/map-reduce-summary", response_model=MapReduceSummaryResponse)
async def summarize_crm_account(
    payload: MapReduceSummaryRequest,
    service: CRMRAGService = Depends(get_crm_service),
):
    """
    Executes a LangChain Map-Reduce pipeline over account CRM records using local Ollama (qwen3.5).
    Maps over chunks to capture deal dynamics and reduces into an executive sales brief.
    """
    return await service.map_reduce_summarize(
        account_id=payload.account_id,
        focus_area=payload.focus_area or "General Pipeline Velocity",
        max_context_tokens=payload.max_context_tokens,
    )
