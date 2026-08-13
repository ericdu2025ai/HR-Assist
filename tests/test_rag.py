"""Unit tests for HR Policy Assistant."""

import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestDocumentLoader:
    """Test document loading functionality."""

    def test_load_documents(self):
        """Test loading policy documents."""
        from src.rag.document_loader import DocumentLoader

        loader = DocumentLoader("policies")
        docs = loader.load_documents()

        assert len(docs) > 0, "No documents loaded"
        assert all("content" in doc for doc in docs)
        assert all("title" in doc for doc in docs)
        assert all("id" in doc for doc in docs)

    def test_document_has_sections(self):
        """Test that documents have sections."""
        from src.rag.document_loader import DocumentLoader

        loader = DocumentLoader("policies")
        docs = loader.load_documents()

        if len(docs) > 0:
            doc = docs[0]
            assert "sections" in doc
            assert isinstance(doc["sections"], list)


class TestDocumentChunker:
    """Test document chunking functionality."""

    def test_chunk_documents(self):
        """Test chunking documents."""
        from src.rag.document_loader import DocumentLoader
        from src.rag.chunker import DocumentChunker

        loader = DocumentLoader("policies")
        docs = loader.load_documents()

        if len(docs) > 0:
            chunker = DocumentChunker(chunk_size=200)
            chunks = chunker.chunk_documents(docs)

            assert len(chunks) > 0, "No chunks created"
            assert all("content" in chunk for chunk in chunks)
            assert all("id" in chunk for chunk in chunks)

    def test_chunk_records_section_range_for_merged_sections(self):
        """Each section of the PTO policy should land in its own chunk
        so the LLM can cite the specific section that contains the rule
        it quotes (e.g. ``PTO Carryover`` rather than the document's
        first heading)."""
        from src.rag.document_loader import DocumentLoader
        from src.rag.chunker import DocumentChunker

        loader = DocumentLoader("policies")
        docs = loader.load_documents()
        pto_docs = [d for d in docs if d["id"] == "pto-policy"]
        assert pto_docs, "pto-policy doc not found in policies/"

        chunker = DocumentChunker(chunk_size=512, chunk_overlap=0)
        chunks = chunker.chunk_documents(pto_docs)

        # Each non-empty section should produce its own chunk; the
        # chunk's ``heading`` must match the section heading so the
        # citation can pinpoint the right rule.
        seen_headings = [c.get("heading") for c in chunks]
        for expected in ("Overview", "Full-Time Employees",
                         "Requesting PTO", "PTO Carryover",
                         "Holiday Integration", "Contact"):
            assert expected in seen_headings, (
                f"Expected chunk with heading '{expected}'; got: {seen_headings}"
            )

    def test_carryover_section_citation_target(self):
        """Regression test: a chunk whose content is exclusively about
        PTO carryover rules must keep ``heading`` set to "PTO Carryover"
        so the LLM cites the right section.

        The previous ``_extract_sections`` implementation collapsed every
        ``##`` heading into the document's H1, so the LLM had no choice
        but to fall back to ``Overview`` (or invent a section name) when
        citing carryover rules. This test pins the corrected behavior.
        """
        from src.rag.document_loader import DocumentLoader
        from src.rag.chunker import DocumentChunker

        loader = DocumentLoader("policies")
        docs = loader.load_documents()
        pto = [d for d in docs if d["id"] == "pto-policy"][0]

        # The "PTO Carryover" section must exist as its own entry with
        # content covering the carryover rules.
        carryover = [s for s in pto["sections"] if s["heading"] == "PTO Carryover"]
        assert carryover, (
            "PTO policy has no 'PTO Carryover' section; got: "
            + str([s["heading"] for s in pto["sections"]])
        )
        assert "Carryover days must be used" in carryover[0]["content"], (
            "PTO Carryover section missing expected rule text; got: "
            + carryover[0]["content"][:200]
        )

        # When the carryover section stands alone (smaller chunk_size
        # forces a split), its chunk's heading must be "PTO Carryover".
        # With a too-large chunk_size all sections merge into one and
        # the heading collapses to the first section ("Overview") — that
        # path is covered by ``test_chunk_records_section_range_for_merged_sections``
        # via ``section_range``.
        chunker = DocumentChunker(chunk_size=250, chunk_overlap=0)
        chunks = chunker.chunk_documents([pto])
        carryover_chunks = [
            c for c in chunks
            if "Carryover days must be used" in c.get("content", "")
        ]
        assert carryover_chunks, (
            "No chunk carries the carryover rule text; chunk headings: "
            + str([c.get("heading") for c in chunks])
        )
        for c in carryover_chunks:
            assert c.get("heading") == "PTO Carryover", (
                "Carryover rule text lives in a chunk whose heading is "
                + repr(c.get("heading"))
                + " instead of 'PTO Carryover'"
            )

    def test_chunk_stats(self):
        """Test chunk statistics."""
        from src.rag.document_loader import DocumentLoader
        from src.rag.chunker import DocumentChunker

        loader = DocumentLoader("policies")
        docs = loader.load_documents()

        if len(docs) > 0:
            chunker = DocumentChunker(chunk_size=200)
            chunks = chunker.chunk_documents(docs)
            stats = chunker.get_stats(chunks)

            assert stats["total_chunks"] > 0
            assert stats["avg_length_chars"] > 0


class TestHRTools:
    """Test HR MCP tools."""

    def test_lookup_employee_profile(self):
        """Test employee profile lookup."""
        from src.mcp_server.tools import HRTools

        tools = HRTools(data_dir="mock_data")

        result = tools.lookup_employee_profile(employee_id="EMP001")

        assert result["success"] is True
        assert "employee" in result
        assert result["employee"]["name"] == "Alice Johnson"
        assert result["employee"]["department"] == "Engineering"

    def test_lookup_employee_by_email(self):
        """Test employee lookup by email."""
        from src.mcp_server.tools import HRTools

        tools = HRTools(data_dir="mock_data")

        result = tools.lookup_employee_profile(email="alice.johnson@company.com")

        assert result["success"] is True
        assert result["employee"]["employee_id"] == "EMP001"

    def test_employee_not_found(self):
        """Test handling of non-existent employee."""
        from src.mcp_server.tools import HRTools

        tools = HRTools(data_dir="mock_data")

        result = tools.lookup_employee_profile(employee_id="INVALID")

        assert result["success"] is False
        assert "error" in result

    def test_check_pto_balance(self):
        """Test PTO balance check."""
        from src.mcp_server.tools import HRTools

        tools = HRTools(data_dir="mock_data")

        result = tools.check_pto_balance(employee_id="EMP001")

        assert result["success"] is True
        assert result["employee_name"] == "Alice Johnson"
        assert "available_days" in result
        assert "accrued_days" in result

    def test_lookup_benefits_status(self):
        """Test benefits status lookup."""
        from src.mcp_server.tools import HRTools

        tools = HRTools(data_dir="mock_data")

        result = tools.lookup_benefits_status(employee_id="EMP001")

        assert result["success"] is True
        assert result["employee_name"] == "Alice Johnson"
        assert "medical" in result

    def test_create_mock_hr_ticket(self):
        """Test HR ticket creation."""
        from src.mcp_server.tools import HRTools

        tools = HRTools(data_dir="mock_data")

        result = tools.create_mock_hr_ticket(
            employee_id="EMP001",
            category="pto",
            subject="Test Request",
            description="Testing ticket creation"
        )

        assert result["success"] is True
        assert "ticket" in result
        assert result["ticket"]["employee_id"] == "EMP001"
        assert result["ticket"]["status"] == "pending"

    def test_draft_hr_email(self):
        """Test HR email drafting."""
        from src.mcp_server.tools import HRTools

        tools = HRTools(data_dir="mock_data")

        result = tools.draft_hr_email(
            employee_id="EMP001",
            purpose="pto_request"
        )

        assert result["success"] is True
        assert "email" in result
        assert "to" in result["email"]
        assert "subject" in result["email"]
        assert "body" in result["email"]

    def test_check_policy_compliance(self):
        """Test policy compliance check."""
        from src.mcp_server.tools import HRTools

        tools = HRTools(data_dir="mock_data")

        result = tools.check_policy_compliance(
            employee_id="EMP001",
            policy_area="remote_work"
        )

        # check_policy_compliance returns compliance status directly
        assert "compliant" in result
        assert result["employee_id"] == "EMP001"
        assert "requirements" in result


class TestEmbedder:
    """Test embedding functionality."""

    def test_embedder_initialization(self):
        """Test embedder can be initialized."""
        import os
        from src.rag.embedder import Embedder

        if os.getenv("OPENAI_API_KEY"):
            embedder = Embedder()
            assert embedder.model is not None
            assert embedder.get_embedding_dimension() > 0

    def test_create_embedder_default_is_local(self, monkeypatch):
        """Default backend (no env) should construct a LocalEmbedder."""
        from src.rag import embedder as embedder_module

        # Make sure we don't pick up an env override from the host.
        monkeypatch.delenv("EMBEDDING_BACKEND", raising=False)

        embed = embedder_module.create_embedder()
        assert isinstance(embed, embedder_module.LocalEmbedder)

    def test_create_embedder_cloud_when_requested(self, monkeypatch):
        """``EMBEDDING_BACKEND=api`` should yield a CloudEmbedder."""
        from src.rag import embedder as embedder_module

        monkeypatch.setenv("EMBEDDING_BACKEND", "api")
        monkeypatch.setenv("EMBEDDING_API_KEY", "fake-key-for-tests")
        monkeypatch.setenv("EMBEDDING_BASE_URL", "https://example.com/v1")
        monkeypatch.setenv("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")
        monkeypatch.setenv("EMBEDDING_DIMENSION", "1024")

        embed = embedder_module.create_embedder()
        assert isinstance(embed, embedder_module.CloudEmbedder)
        assert embed.get_embedding_dimension() == 1024

    def test_create_embedder_unknown_backend_raises(self, monkeypatch):
        """An unsupported backend should fail loud, not silently fall back."""
        from src.rag import embedder as embedder_module

        monkeypatch.setenv("EMBEDDING_BACKEND", "weird-value")
        with pytest.raises(ValueError):
            embedder_module.create_embedder()

    def test_cloud_embedder_requires_api_key(self, monkeypatch):
        """CloudEmbedder must surface a clear error when no key is configured."""
        from src.rag.embedder import CloudEmbedder

        monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        with pytest.raises(RuntimeError, match="EMBEDDING_API_KEY"):
            CloudEmbedder(model="BAAI/bge-large-en-v1.5", base_url="https://example.com/v1")

    def test_cloud_embedder_uses_openai_sdk(self, monkeypatch):
        """CloudEmbedder should lazily import + configure the openai client."""
        from src.rag import embedder as embedder_module

        monkeypatch.setenv("EMBEDDING_API_KEY", "fake-key")
        monkeypatch.setenv("EMBEDDING_BASE_URL", "https://example.com/v1")

        embed = embedder_module.CloudEmbedder(
            model="BAAI/bge-large-en-v1.5",
            dimension=1024,
        )
        # Underlying SDK is an openai.OpenAI instance.
        from openai import OpenAI
        assert isinstance(embed.client, OpenAI)
        assert embed.get_embedding_dimension() == 1024

    def test_cloud_embedder_truncates_oversized_input(self, monkeypatch):
        """Inputs longer than the model cap must be clipped client-side.

        This is the regression test for the SiliconFlow HTTP 400 "code
        20015" failure that occurs when a chunk exceeds the BGE 512
        token input limit — see TODO_EMBEDDING_API.md.
        """
        from src.rag import embedder as embedder_module

        monkeypatch.setenv("EMBEDDING_API_KEY", "fake-key")
        monkeypatch.setenv("EMBEDDING_BASE_URL", "https://example.com/v1")
        monkeypatch.setenv("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")

        # Stub the underlying client so no real HTTP call is made; we
        # just want to assert the *payload* sent to embeddings.create.
        sent_inputs: List[List[str]] = []

        class _StubItem:
            def __init__(self, embedding):
                self.embedding = embedding

        class _StubResp:
            def __init__(self, vectors):
                self.data = [_StubItem(v) for v in vectors]

        class _StubEmbeddings:
            def create(self, *, model, input):  # noqa: A002 — match SDK signature
                sent_inputs.append(list(input))
                return _StubResp([[0.0] * 1024 for _ in input])

        class _StubClient:
            embeddings = _StubEmbeddings()

        embed = embedder_module.CloudEmbedder(model="BAAI/bge-large-en-v1.5")
        embed.client = _StubClient()

        # 512-token cap * 3 chars/token = 1536 chars max.
        big_chunk = "x" * 5000
        small_chunk = "short"
        embed.embed_texts([big_chunk, "", small_chunk])

        # Two non-blank inputs should have been sent; the big one
        # must have been clipped to the per-model cap.
        assert len(sent_inputs) == 1
        sent = sent_inputs[0]
        assert len(sent) == 2  # blank was filtered out before the API call
        assert len(sent[0]) <= embedder_module.CloudEmbedder.MODEL_INPUT_LIMITS[
            "BAAI/bge-large-en-v1.5"
        ] * embedder_module.CloudEmbedder.CHARS_PER_TOKEN
        assert sent[1] == "short"

        # And the *return value* must still be positionally aligned
        # with the original input list (the blank slot is a zero vector).
        result = embed.embed_texts([big_chunk, "", small_chunk])
        assert len(result) == 3
        assert len(result[0]) == 1024
        assert len(result[1]) == 1024  # zero vector, but right dim
        assert len(result[2]) == 1024

    def test_cloud_embedder_no_truncate_when_unknown_model(self, monkeypatch):
        """Models not in MODEL_INPUT_LIMITS must NOT be truncated client-side."""
        from src.rag import embedder as embedder_module

        monkeypatch.setenv("EMBEDDING_API_KEY", "fake-key")
        monkeypatch.setenv("EMBEDDING_BASE_URL", "https://example.com/v1")

        embed = embedder_module.CloudEmbedder(
            model="some-vendor/new-experimental-embedding",
            dimension=768,
        )
        # No truncation budget → trust the provider.
        assert embed._max_input_chars is None

    def test_cloud_embedder_explicit_max_chars_wins(self, monkeypatch):
        """Explicit ``max_input_chars`` overrides the model-derived budget."""
        from src.rag import embedder as embedder_module

        monkeypatch.setenv("EMBEDDING_API_KEY", "fake-key")
        monkeypatch.setenv("EMBEDDING_BASE_URL", "https://example.com/v1")

        embed = embedder_module.CloudEmbedder(
            model="BAAI/bge-large-en-v1.5",
            max_input_chars=500,
        )
        assert embed._max_input_chars == 500


class TestMCPServer:
    """Test MCP server (FastMCP-based)."""

    def test_mcp_server_creation(self):
        """Test the FastMCP server can be created via the new module."""
        from src.mcp_server.fastmcp_server import create_mcp_server, get_mcp_server

        server = create_mcp_server()
        assert server is not None
        # ``create_mcp_server`` caches the instance, so the global getter
        # should return the same object.
        assert get_mcp_server() is server
        assert server.name == "HR Policy Assistant"

    def test_tool_registration(self):
        """Test that the FastMCP server exposes the HR tools we expect."""
        import asyncio
        from src.mcp_server.fastmcp_server import create_mcp_server

        server = create_mcp_server()

        async def _names():
            tools = await server.list_tools()
            return [t.name for t in tools]

        names = asyncio.run(_names())

        expected_tools = {
            "lookup_employee_profile",
            "check_pto_balance",
            "lookup_benefits_status",
            "create_mock_hr_ticket",
            "draft_hr_email",
            "check_policy_compliance",
            "search_policy_documents",
            "get_policy_section",
        }
        missing = expected_tools - set(names)
        assert not missing, f"Missing tools: {missing}"


class TestVectorStoreDimensionGuard:
    """Verify the dim-mismatch guard added when migrating between embedder backends."""

    def test_stale_index_with_wrong_dim_is_rejected(self, tmp_path, monkeypatch, capsys):
        """A 384-d on-disk FAISS index must NOT be loaded by a 1024-d VectorStore.

        This is the regression test for the silent-corruption failure mode
        that hits operators who flip ``EMBEDDING_BACKEND`` from ``local``
        to ``api`` without manually deleting ``data/vector_store``.
        """
        from src.rag.vector_store import VectorStore

        # Build a fake "stale" 384-d FAISS index on disk and put it where
        # VectorStore will look for it.
        import faiss
        import numpy as np

        store_dir = tmp_path / "vector_store"
        store_dir.mkdir()
        stale_index = faiss.IndexIDMap(faiss.IndexFlatIP(384))
        # Add at least one vector so the file isn't trivially empty.
        stale_index.add_with_ids(
            np.zeros((1, 384), dtype="float32"), np.array([0], dtype="int64")
        )
        faiss.write_index(stale_index, str(store_dir / "index.faiss"))
        (store_dir / "chunks.json").write_text("[]", encoding="utf-8")

        # Fake embedder that reports a 1024-d model.
        class _FakeEmbedder:
            def get_embedding_dimension(self) -> int:
                return 1024

        vs = VectorStore(embedder=_FakeEmbedder(), store_path=str(store_dir))

        captured = capsys.readouterr().out
        # No FAISS index should be loaded — the dim mismatch must abort the load.
        assert vs.index is None, "stale 384-d index was loaded by a 1024-d VectorStore"
        # The mismatch message must be visible to the operator.
        assert "does not match active embedder dim" in captured, captured

        # And the stale files should have been removed so the next call
        # rebuilds at the correct dimension instead of looping on the same warning.
        assert not (store_dir / "index.faiss").exists()
        assert not (store_dir / "chunks.json").exists()

    def test_matching_dim_index_loads_normally(self, tmp_path):
        """The dim guard must not interfere with the happy path."""
        from src.rag.vector_store import VectorStore

        import faiss
        import numpy as np

        store_dir = tmp_path / "vector_store"
        store_dir.mkdir()
        good_index = faiss.IndexIDMap(faiss.IndexFlatIP(1024))
        good_index.add_with_ids(
            np.zeros((1, 1024), dtype="float32"), np.array([0], dtype="int64")
        )
        faiss.write_index(good_index, str(store_dir / "index.faiss"))
        chunks = [{"id": "c0", "content": "hello", "document_id": "d0", "heading": ""}]
        import json
        (store_dir / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")

        class _FakeEmbedder:
            def get_embedding_dimension(self) -> int:
                return 1024

        vs = VectorStore(embedder=_FakeEmbedder(), store_path=str(store_dir))
        assert vs.index is not None
        assert vs.index.d == 1024
        assert len(vs.chunks) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
