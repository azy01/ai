import os
import pytest
from services.context_optimizer import ContextOptimizerService
from services.crm_rag_service import CRMRAGService
from schemas.crm_rag import CRMInteraction


def test_context_optimizer_token_budgeting():
    optimizer = ContextOptimizerService()
    text = "Enterprise customer requested on-prem deployment with custom SLA."
    tokens = optimizer.count_tokens(text)
    assert tokens > 0

    chunks = [
        {"content": "Chunk 1: First interaction notes with critical deal terms.", "id": 1},
        {"content": "Chunk 2: Second interaction discussing timeline and contract signing.", "id": 2},
        {"content": "Chunk 3: Third interaction detailing procurement approval and invoice.", "id": 3},
    ]

    budget = optimizer.count_tokens(chunks[0]["content"]) + optimizer.count_tokens(chunks[1]["content"]) + 2
    optimized, total_tokens = optimizer.optimize_context(chunks, max_token_budget=budget)

    assert len(optimized) <= 3
    assert total_tokens <= budget


@pytest.mark.asyncio
async def test_crm_rag_ingest_and_map_reduce():
    service = CRMRAGService()
    records = [
        CRMInteraction(
            account_id="ACC-001",
            customer_name="Acme Corp",
            timestamp="2026-10-20T10:00:00Z",
            interaction_type="Demo",
            notes="Client showed high interest in the AI middleware, raised questions about SOC2 compliance.",
            deal_stage="Proposal",
            deal_value=50000.0,
        ),
        CRMInteraction(
            account_id="ACC-001",
            customer_name="Acme Corp",
            timestamp="2026-10-25T14:30:00Z",
            interaction_type="Security Review",
            notes="Security team verified data masking and confirmed AST code reviews satisfy privacy policies.",
            deal_stage="Closing",
            deal_value=50000.0,
        ),
    ]

    ingested = service.ingest_interactions(records)
    assert ingested == 2

    # Query context
    retrieved = service.retrieve_context(account_id="ACC-001", query="compliance security", top_k=2)
    assert len(retrieved) > 0

    # Map-Reduce summary (Ollama local or deterministic fallback)
    summary_res = await service.map_reduce_summarize(account_id="ACC-001", focus_area="Security and deal closure")
    assert summary_res.account_id == "ACC-001"
    assert len(summary_res.intermediate_chunk_summaries) == 2
    assert "Executive Sales Brief" in summary_res.final_executive_summary


def test_crm_dataset_directory_ingestion():
    service = CRMRAGService()
    dir_path = "crm dataset"
    if os.path.exists(dir_path):
        # Ingest first 50 records for quick test
        res = service.ingest_crm_dataset_directory(dir_path=dir_path, max_records=50)
        assert res.status == "success"
        assert res.accounts_count > 0
        assert res.opportunities_ingested == 50
        assert len(res.sample_accounts) > 0

        # Query a sample account from the ingested data
        sample_acc = res.sample_accounts[0]
        context = service.retrieve_context(account_id=sample_acc, query="deal stage product sales", top_k=3)
        assert len(context) > 0
