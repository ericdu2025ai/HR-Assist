"""Document chunker for creating retrieval-friendly chunks."""

import random
import hashlib
import tiktoken
from typing import List, Dict, Any, Optional
import re

# Set deterministic seeds for reproducibility
RANDOM_SEED = 42


def set_chunking_seed(seed: int = RANDOM_SEED):
    """Set the random seed for deterministic chunking."""
    random.seed(seed)


def get_chunking_seed() -> int:
    """Get the current chunking seed."""
    return RANDOM_SEED


class DocumentChunker:
    """Split documents into overlapping chunks for retrieval."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        model_name: str = "cl100k_base",
        seed: int = RANDOM_SEED
    ):
        """
        Initialize the chunker.

        Args:
            chunk_size: Target size for each chunk in tokens
            chunk_overlap: Number of overlapping tokens between chunks
            model_name: Tokenizer model name for tiktoken
            seed: Random seed for deterministic chunking
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding = tiktoken.get_encoding(model_name)
        self.seed = seed
        # Set seed for reproducibility
        random.seed(seed)

    def chunk_documents(
        self,
        documents: List[Dict[str, Any]],
        use_heading_aware: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Chunk all documents into retrieval-friendly pieces.

        Args:
            documents: List of loaded documents
            use_heading_aware: Whether to chunk at heading boundaries when possible

        Returns:
            List of document chunks with metadata
        """
        all_chunks = []

        for doc in documents:
            if use_heading_aware:
                chunks = self._chunk_by_headings(doc)
            else:
                chunks = self._chunk_by_tokens(doc)

            all_chunks.extend(chunks)

        return all_chunks

    def _chunk_by_headings(self, doc: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Chunk document respecting heading boundaries.

        Each chunk carries ``heading`` (the *first* section heading it
        contains) and, when the chunk spans more than one section, also
        ``section_range`` (e.g. ``"PTO Accrual — Requesting PTO"``).
        This gives the LLM an accurate citation target even when small
        sections get merged into a single chunk.

        Sections are kept as separate chunks whenever possible so the
        LLM can cite the specific section that contains the rule it
        quotes. The previous greedy-merge behaviour collapsed every
        ``##`` of the PTO policy into a single chunk headed "Overview",
        which made citations like "PTO Carryover" impossible — every
        citation resolved to the first section. A section that itself
        exceeds ``chunk_size`` is split internally by token count.
        """
        chunks = []
        content = doc["content"]
        sections = doc.get("sections", [])

        if not sections:
            return self._chunk_by_tokens(doc)

        def _new_chunk(section_heading: str) -> Dict[str, Any]:
            return {
                "title": doc["title"],
                "heading": section_heading,
                "headings_seen": [section_heading] if section_heading else [],
                "content": "",
            }

        for section in sections:
            heading = section.get("heading", "")
            section_content = section.get("content", "").strip()
            section_tokens = len(self.encoding.encode(section_content))

            # Empty sections are skipped — they contribute nothing to
            # retrieval and just inflate ``headings_seen`` with noise.
            if not section_content:
                continue

            if section_tokens <= self.chunk_size:
                # Whole section fits in its own chunk: keep boundaries
                # strict so the chunk's ``heading`` matches the section
                # it actually came from.
                chunk = _new_chunk(heading)
                chunk["content"] = section_content
                chunks.append(self._create_chunk(doc, chunk))
                continue

            # Section is larger than ``chunk_size``: fall back to the
            # token-based splitter for *this* section only, while still
            # carrying the section heading on every resulting chunk so
            # the citation stays accurate.
            token_chunks = self._chunk_by_tokens({
                **doc,
                "content": section_content,
            })
            for tc in token_chunks:
                tc["heading"] = heading
                tc["headings_seen"] = [heading]
                tc["metadata"] = {**(tc.get("metadata") or {}), **doc.get("metadata", {})}
            chunks.extend(token_chunks)

        return chunks

    def _chunk_by_tokens(self, doc: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Chunk document by token count with overlap."""
        content = doc["content"]
        tokens = self.encoding.encode(content)

        chunks = []
        start = 0

        while start < len(tokens):
            end = start + self.chunk_size
            chunk_tokens = tokens[start:end]
            chunk_text = self.encoding.decode(chunk_tokens)

            chunks.append({
                "id": f"{doc['id']}_chunk_{len(chunks)}",
                "document_id": doc["id"],
                "title": doc["title"],
                "content": chunk_text.strip(),
                "metadata": {
                    "chunk_index": len(chunks),
                    "start_token": start,
                    "end_token": end,
                    "source": doc.get("source", ""),
                    "filename": doc.get("metadata", {}).get("filename", ""),
                    **doc.get("metadata", {})
                }
            })

            start = end - self.chunk_overlap if self.chunk_overlap > 0 else end

        return chunks

    def _create_chunk(
        self,
        doc: Dict[str, Any],
        chunk_data: Dict[str, str]
    ) -> Dict[str, Any]:
        """Create a standardized chunk object."""
        chunk_id = f"{doc['id']}_{self._generate_chunk_id(chunk_data['content'])}"

        # If the chunk spans more than one section, expose the full range
        # so the LLM can cite the correct section(s).
        headings_seen = chunk_data.get("headings_seen") or []
        heading = chunk_data.get("heading", "")
        section_range = None
        if headings_seen:
            # Drop the bare "Introduction" placeholder so a chunk that
            # only contains the intro doesn't claim to cover everything.
            non_intro = [h for h in headings_seen if h and h != "Introduction"]
            if not non_intro:
                non_intro = headings_seen
            if len(non_intro) >= 2:
                section_range = f"{non_intro[0]} — {non_intro[-1]}"
            elif non_intro:
                heading = non_intro[0]

        result: Dict[str, Any] = {
            "id": chunk_id,
            "document_id": doc["id"],
            "title": chunk_data.get("title", doc["title"]),
            "heading": heading,
            "content": chunk_data["content"].strip(),
            "metadata": {
                "source": doc.get("source", ""),
                **doc.get("metadata", {})
            }
        }
        if section_range:
            result["section_range"] = section_range
        # Persist the full list of headings seen so the LLM can see
        # every section the chunk actually spans (even when collapsed
        # to a single heading/range for the primary citation).
        if headings_seen:
            result["headings_seen"] = headings_seen
        return result

    def _generate_chunk_id(self, content: str) -> str:
        """Generate a unique chunk ID based on content hash."""
        import hashlib
        return hashlib.md5(content[:100].encode()).hexdigest()[:8]

    def _get_overlap_text(self, text: str, overlap_tokens: int) -> str:
        """Get the last portion of text for overlap."""
        tokens = self.encoding.encode(text)
        if len(tokens) <= overlap_tokens:
            return text

        overlap_text = self.encoding.decode(tokens[-overlap_tokens:])
        return "... " + overlap_text

    def get_chunk_count(self, chunks: List[Dict[str, Any]]) -> int:
        """Get count of chunks."""
        return len(chunks)

    def get_stats(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Get statistics about chunks."""
        if not chunks:
            return {"total_chunks": 0, "avg_length": 0, "min_length": 0, "max_length": 0}

        lengths = [len(c["content"]) for c in chunks]
        token_counts = [len(self.encoding.encode(c["content"])) for c in chunks]

        return {
            "total_chunks": len(chunks),
            "avg_length_chars": sum(lengths) // len(lengths),
            "min_length_chars": min(lengths),
            "max_length_chars": max(lengths),
            "avg_length_tokens": sum(token_counts) // len(token_counts),
            "min_length_tokens": min(token_counts),
            "max_length_tokens": max(token_counts),
        }
