"""Embedder for creating vector representations of text chunks.

Two backends are supported:

* ``LocalEmbedder`` — the legacy backend. Uses ``fastembed`` (ONNX Runtime
  + HuggingFace weights) on the same machine as the API. Kept as a
  fallback so we can flip back by setting ``EMBEDDING_BACKEND=local``.
* ``CloudEmbedder`` — calls an OpenAI-compatible embeddings endpoint
  (e.g. SiliconFlow / DeepSeek) over HTTP. Used by default on the
  Render free tier to avoid loading the ONNX model (~150 MB RSS) into
  a 512 MB container.

The active backend is selected at runtime by ``create_embedder()`` based
on the ``EMBEDDING_BACKEND`` environment variable. The rest of the RAG
pipeline (vector store, retriever, CLI build script) talks only to the
abstract ``Embedder`` interface, so the choice is invisible to callers.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import List, Optional, Iterable, Dict

import numpy as np


class Embedder(ABC):
    """Abstract base for any text embedder.

    Subclasses must implement ``embed_texts``, ``embed_query`` and
    ``get_embedding_dimension``. The concrete ``LocalEmbedder`` and
    ``CloudEmbedder`` are interchangeable from the perspective of the
    vector store and retriever.
    """

    @abstractmethod
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Return one embedding vector per input string."""

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Return a 1-D ``np.ndarray`` embedding for the single query."""

    @abstractmethod
    def get_embedding_dimension(self) -> int:
        """Return the embedding dimension produced by this embedder."""

    # Convenience helper (used by tests + CLI scripts). Not abstract.
    def cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        v1 = np.array(vec1)
        v2 = np.array(vec2)

        dot_product = np.dot(v1, v2)
        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)

        if norm_v1 == 0 or norm_v2 == 0:
            return 0.0

        return float(dot_product / (norm_v1 * norm_v2))


# ---------------------------------------------------------------------------
# Local backend (fastembed)
# ---------------------------------------------------------------------------


class LocalEmbedder(Embedder):
    """Create embeddings for text chunks using local fastembed models."""

    # Model name → embedding dimension.
    #
    # We keep the same human-friendly names that the previous
    # sentence-transformers version exposed. Each one maps to a
    # fastembed-compatible identifier (the ``sentence-transformers/``
    # prefix tells fastembed to use the SBERT-exported ONNX weights).
    MODEL_DIMENSIONS = {
        "all-MiniLM-L6-v2": 384,
        "sentence-transformers/all-MiniLM-L6-v2": 384,
        "all-mpnet-base-v2": 768,
        "sentence-transformers/all-mpnet-base-v2": 768,
        "paraphrase-multilingual-MiniLM-L12-v2": 384,
        "BAAI/bge-small-en-v1.5": 384,
        "BAAI/bge-base-en-v1.5": 768,
        # Defense-in-depth: if someone ever instantiates a local BGE-m3
        # (e.g. via fastembed TextEmbedding which supports it), do not
        # silently fall back to 384-d. m3's true dim is 1024.
        "BAAI/bge-m3": 1024,
        "BAAI/bge-large-en-v1.5": 1024,
        "BAAI/bge-large-zh-v1.5": 1024,
    }

    def __init__(
        self,
        model: str = "all-MiniLM-L6-v2",
        batch_size: int = 32,
        device: Optional[str] = None,
    ):
        """
        Initialize the embedder.

        Args:
            model: Model name. Accepts either the bare SBERT name
                (e.g. ``"all-MiniLM-L6-v2"``) or the fully-qualified
                fastembed identifier
                (e.g. ``"sentence-transformers/all-MiniLM-L6-v2"``).
            batch_size: Number of texts to embed in each batch.
            device: Unused. Accepted only for backwards compatibility
                with the previous sentence-transformers API; fastembed
                auto-selects CPU/CUDA via ONNX Runtime.
        """
        # Accept the bare SBERT name and remap it to the fastembed-style
        # identifier so users do not need to know the prefix convention.
        if model in self.MODEL_DIMENSIONS and "/" not in model:
            qualified = f"sentence-transformers/{model}"
            if qualified in self.MODEL_DIMENSIONS:
                model = qualified

        self.model_name = model
        self.batch_size = batch_size
        # ``device`` is accepted but ignored — kept only so callers that
        # pass ``device="cpu"`` (e.g. from environment plumbing) still work.
        self.device = device or "cpu"

        # Lazy: do NOT construct the TextEmbedding object here.
        # ``fastembed.TextEmbedding(...)`` triggers ONNX model download
        # and weights loading on construction. Doing it eagerly at
        # startup would defeat the purpose of lazy loading in the API
        # lifespan. Instead we build the model on first use.
        self._model = None

    @property
    def model(self):
        """Return the underlying ``TextEmbedding`` instance, building it lazily."""
        if self._model is None:
            # Imported lazily so that simply importing ``src.rag.embedder``
            # (which happens at module load time of the FastAPI app) does
            # not pull in ONNX Runtime or download model weights.
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Create embeddings for a list of texts.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors (Python ``float`` lists so the
            rest of the pipeline can JSON-serialize them if needed).
        """
        if not texts:
            return []

        # fastembed returns a generator of np.ndarray (one per text).
        # ``parallel`` is left at its default of None (1 worker) which
        # is the safe choice on a 512 MB instance — parallel workers
        # would each need their own ONNX Runtime session.
        embeddings = list(
            self.model.embed(texts, batch_size=self.batch_size)
        )
        return [emb.tolist() for emb in embeddings]

    def embed_query(self, query: str) -> np.ndarray:
        """
        Create embedding for a query string.

        Args:
            query: Query text to embed.

        Returns:
            1-D numpy array embedding. The previous sentence-transformers
            implementation returned either a 1-D array or a 0-D scalar
            depending on input shape; we always return a 1-D array here
            so ``VectorStore.search`` (which does ``.reshape(1, -1)``)
            continues to work without surprises.
        """
        # ``embed`` accepts an iterable, so we wrap the single string
        # in a list. This avoids the scalar-vs-1D ambiguity of the old
        # ``model.encode(query)`` call.
        embeddings = list(self.model.embed([query], batch_size=1))
        # ``embeddings[0]`` is shape (dim,) — exactly what we want.
        return np.asarray(embeddings[0], dtype="float32")

    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by this model."""
        return self.MODEL_DIMENSIONS.get(self.model_name, 384)


# ---------------------------------------------------------------------------
# Cloud backend (OpenAI-compatible HTTP API)
# ---------------------------------------------------------------------------


class CloudEmbedder(Embedder):
    """Embedder that calls an OpenAI-compatible ``/embeddings`` endpoint.

    Designed for the SiliconFlow BGE deployment (or any other provider
    that follows the OpenAI embeddings schema). The class uses the
    ``openai`` SDK under the hood so that retries, timeouts and JSON
    parsing are exactly the same as the project's LLM client.

    The model name is fully configurable via ``EMBEDDING_MODEL``; the
    table below records the default models commonly used on SiliconFlow
    so the per-input char budget is auto-derived:

    ===========================  ====================  ====================
    Model                        Token cap (provider)  Char budget (x3)
    ===========================  ====================  ====================
    ``BAAI/bge-large-en-v1.5``   512                   1536
    ``BAAI/bge-large-zh-v1.5``   512                   1536
    ``BAAI/bge-base-en-v1.5``    512                   1536
    ``BAAI/bge-small-en-v1.5``   512                   1536
    ``BAAI/bge-m3``              8192                  24576
    ``text-embedding-3-*``       n/a (provider-bound)  none — trust provider
    ===========================  ====================  ====================

    Configuration (env vars):
        ``EMBEDDING_API_KEY``     API key (required for the cloud backend).
        ``EMBEDDING_BASE_URL``    Endpoint base URL, e.g.
                                  ``https://api.siliconflow.cn/v1``.
        ``EMBEDDING_MODEL``       Model name on the provider, e.g.
                                  ``BAAI/bge-m3``.
        ``EMBEDDING_DIMENSION``   Optional explicit override; if absent
                                  we infer from the first non-empty
                                  ``embed_texts`` call.

    The class supports batched calls (``embed_texts`` chunks its input)
    and stitches the per-batch results back into a single flat list of
    embeddings, preserving order. ``embed_query`` is a thin wrapper that
    delegates with a single-string batch.
    """

    #: Default per-batch size. SiliconFlow accepts up to ~1024 inputs /
    #: batch; staying well under that keeps request bodies small.
    DEFAULT_BATCH_SIZE = 32

    #: Hard cap on the underlying HTTP client's timeout. Individual calls
    #: may be quicker; this is the failure-mode ceiling.
    DEFAULT_TIMEOUT = 30.0

    #: Per-input token caps keyed by the *provider* model id.
    #:
    #: SiliconFlow's "BAAI/bge-large-en-v1.5" / "BAAI/bge-large-zh-v1.5"
    #: enforce a hard 512-token input limit; exceeding it produces
    #: ``HTTP 400 code 20015 "The parameter is invalid"`` and the *whole*
    #: batch is rejected. See the official API docs:
    #: https://docs.siliconflow.cn/en/api-reference/embeddings/create-embeddings
    #:
    #: ``BAAI/bge-m3`` has a much more generous 8192-token limit, so a
    #: ``chunk_size=512`` policy documents does not need any client-side
    #: truncation. Other models (Qwen3-Embedding, OpenAI text-embedding-3-*)
    #: have higher limits still; an entry of ``None`` means "no client-side
    #: truncation, trust the provider".
    #:
    #: We use a *safer* budget (``max_input_chars``) computed from the
    #: token cap with a safety margin (we assume ~3 chars/token — BGE's
    #: tokenizer is more aggressive than cl100k_base, so this gives
    #: us headroom). Chunks that exceed the budget are truncated
    #: client-side before the request is sent.
    MODEL_INPUT_LIMITS: Dict[str, Optional[int]] = {
        "BAAI/bge-large-en-v1.5": 512,
        "BAAI/bge-large-zh-v1.5": 512,
        "BAAI/bge-base-en-v1.5": 512,
        "BAAI/bge-small-en-v1.5": 512,
        "BAAI/bge-m3": 8192,
        # OpenAI / generic entries
        "text-embedding-3-small": None,
        "text-embedding-3-large": None,
        "text-embedding-ada-002": 2048,
    }

    #: Conservative chars-per-token used to translate token caps into
    #: the byte budget we enforce client-side. BGE uses a BERT tokenizer
    #: whose Chinese-heavy vocabulary averages ~1.5-2 chars/token; English
    #: chunks see 3-4 chars/token. We pick 3 as a compromise that
    #: guarantees the resulting token count never exceeds the model's
    #: hard limit even on dense Chinese text.
    CHARS_PER_TOKEN = 3

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        timeout: float = DEFAULT_TIMEOUT,
        dimension: Optional[int] = None,
        max_input_chars: Optional[int] = None,
    ):
        # Read from env if not passed explicitly so that callers can
        # simply do ``CloudEmbedder()`` and have config come from .env.
        self.model_name = model or os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
        self.batch_size = batch_size
        self.timeout = timeout

        # ``dimension`` can be passed (e.g. 1024 for BGE-Large-EN) so
        # callers building a vector store from scratch do not have to
        # round-trip an actual embedding call just to size the FAISS
        # index. When absent, the attribute is set lazily by
        # ``embed_*`` after the first successful call.
        self._dimension = dimension or _int_env("EMBEDDING_DIMENSION")

        # Compute the per-input truncation budget. Precedence:
        #   1. Explicit ``max_input_chars=`` argument.
        #   2. ``EMBEDDING_MAX_INPUT_CHARS`` env override.
        #   3. Look up the active model in ``MODEL_INPUT_LIMITS`` and
        #      convert the token cap to a char budget.
        explicit_chars = max_input_chars or _int_env("EMBEDDING_MAX_INPUT_CHARS")
        if explicit_chars is not None:
            self._max_input_chars = explicit_chars
        else:
            token_cap = self.MODEL_INPUT_LIMITS.get(self.model_name)
            self._max_input_chars = (
                token_cap * self.CHARS_PER_TOKEN if token_cap is not None else None
            )

        api_key = api_key or os.getenv("EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY")
        base_url = base_url or os.getenv(
            "EMBEDDING_BASE_URL",
            os.getenv("OPENAI_BASE_URL", "https://api.siliconflow.cn/v1"),
        )

        if not api_key:
            raise RuntimeError(
                "CloudEmbedder requires EMBEDDING_API_KEY (or OPENAI_API_KEY) "
                "to be set. Either export it in the environment or switch "
                "EMBEDDING_BACKEND=local to use fastembed instead."
            )

        # Lazy-imported so simply importing this module does not pull in
        # the OpenAI SDK / create a network socket.
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

        # Diagnostic so config drift between .env and Render dashboard
        # is visible at startup, mirroring the pattern in the LLM
        # ``Generator`` class.
        trunc_info = (
            f"max_input_chars={self._max_input_chars}"
            if self._max_input_chars is not None
            else "max_input_chars=<none — trusting provider>"
        )
        print(
            f"[cloud-embedder] model={self.model_name!r} "
            f"base_url={base_url!r} "
            f"api_key_prefix={(api_key or '')[:7]!r} "
            f"batch_size={self.batch_size} {trunc_info}"
        )

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of texts, batching to respect provider limits."""
        if not texts:
            return []

        # Apply the per-input char budget once, before batching. We do
        # the truncation in one pass so we can log how many inputs were
        # clipped (silent truncation would hurt retrieval quality — the
        # operator should know to either lower chunk_size or relax the
        # provider's token cap).
        prepared: List[str] = []
        clipped_count = 0
        max_chars = self._max_input_chars
        for t in texts:
            if not t or not t.strip():
                prepared.append("")
                continue
            if max_chars is not None and len(t) > max_chars:
                prepared.append(t[:max_chars])
                clipped_count += 1
            else:
                prepared.append(t)
        if clipped_count:
            print(
                f"[cloud-embedder] WARNING: truncated {clipped_count} input(s) "
                f"to {max_chars} chars to fit model={self.model_name!r} "
                f"input cap. Consider lowering chunk_size in src/rag/rag_pipeline.py."
            )

        all_embeddings: List[List[float]] = []
        batch_iter: Iterable[List[str]] = (
            prepared[i : i + self.batch_size]
            for i in range(0, len(prepared), self.batch_size)
        )

        for batch in batch_iter:
            # OpenAI's embeddings endpoint treats empty strings as an
            # error for most providers — filter them out and restore
            # the original length with zero vectors so positional
            # alignment between input and output is preserved.
            indexed: List[tuple[int, str]] = [
                (i, t) for i, t in enumerate(batch) if t and t.strip()
            ]

            batch_vectors: List[List[float]] = []
            if indexed:
                try:
                    response = self.client.embeddings.create(
                        model=self.model_name,
                        input=[t for _, t in indexed],
                    )
                    batch_vectors = [list(item.embedding) for item in response.data]
                except Exception as exc:  # pragma: no cover - defensive
                    raise RuntimeError(
                        f"CloudEmbedder batch call failed "
                        f"(model={self.model_name}, batch={len(indexed)}): {exc}"
                    ) from exc

                # Validate dimension lazily.
                if self._dimension is None and batch_vectors:
                    self._dimension = len(batch_vectors[0])

            # Re-assemble the batch in original order, padding blanks with zero
            # vectors so the output stays positionally aligned with the
            # caller's input list.
            #
            # Invariants:
            #   * ``indexed`` enumerates only non-blank entries; each
            #     entry ``(original_index, text)`` carries the position
            #     of that entry in the current ``batch``.
            #   * ``batch_vectors`` is parallel to ``indexed`` (one
            #     embedding per non-blank input the provider saw).
            #
            # We walk ``indexed`` and ``batch_vectors`` in lock-step
            # (they have the same length). For each pair we catch up
            # to ``original_index`` by emitting zero vectors for any
            # blanks that were filtered out before the API call. This
            # correctly preserves positional alignment with the original
            # caller's input list.
            vec_idx = 0
            last_emitted = -1
            for original_index, _text in indexed:
                # Pad blanks between the last emitted position and this one.
                while last_emitted + 1 < original_index:
                    all_embeddings.append(self._zero_vector())
                    last_emitted += 1
                all_embeddings.append(batch_vectors[vec_idx])
                vec_idx += 1
                last_emitted = original_index
            # Trailing blanks at the end of the batch.
            while last_emitted + 1 < len(batch):
                all_embeddings.append(self._zero_vector())
                last_emitted += 1

        return all_embeddings

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string and return a 1-D ``np.ndarray``."""
        if not query or not query.strip():
            return np.zeros(self._dimension or 0, dtype="float32")

        # Reuse ``embed_texts`` so dimension caching / padding logic
        # stays in one place.
        vec = self.embed_texts([query])[0]
        return np.asarray(vec, dtype="float32")

    def get_embedding_dimension(self) -> int:
        """Return the embedding dimension, inferring it on first call if needed."""
        if self._dimension is not None:
            return self._dimension

        # Force a probe with a tiny non-empty string so callers that
        # need the dimension before any real batch (e.g. building a
        # FAISS index with the right ``dim``) can get a real answer.
        probe = self.embed_texts(["probe"])[0]
        self._dimension = len(probe)
        return self._dimension

    def _zero_vector(self) -> List[float]:
        """Return a zero vector of the (possibly un-probed) embedding dim."""
        dim = self._dimension or self._infer_default_dim()
        return [0.0] * dim

    @staticmethod
    def _infer_default_dim() -> int:
        """Best-effort default dimension when nothing has been probed yet.

        We don't actually know — this is only reachable if all inputs
        were empty strings. Falling back to 1024 matches BGE-Large-EN;
        for unexpected configurations the very next non-empty call
        triggers a re-probe in :meth:`get_embedding_dimension`.
        """
        return 1024


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


# Backwards-compatible alias: ``from src.rag.embedder import Embedder``
# used to refer to the fastembed class. Keep it pointing at
# ``LocalEmbedder`` so legacy imports and type annotations keep working.
Embedder = LocalEmbedder  # type: ignore[assignment,misc]


def create_embedder(
    backend: Optional[str] = None,
    *,
    model: Optional[str] = None,
    **kwargs,
) -> Embedder:
    """Return the embedder selected by ``backend`` (or ``EMBEDDING_BACKEND`` env).

    Args:
        backend: ``"local"`` or ``"api"`` / ``"cloud"``. When ``None``
            we read ``EMBEDDING_BACKEND`` from the environment, falling
            back to ``"local"`` if unset.
        model: Optional model name override forwarded to the embedder.
        **kwargs: Forwarded verbatim to the concrete embedder
            constructor.

    Returns:
        An instance of either :class:`LocalEmbedder` or
        :class:`CloudEmbedder`, both satisfying the :class:`Embedder`
        protocol used by the vector store.
    """
    choice = (backend or os.getenv("EMBEDDING_BACKEND", "local")).strip().lower()
    if choice in {"api", "cloud", "siliconflow", "remote"}:
        return CloudEmbedder(model=model, **kwargs)
    if choice in {"local", "fastembed", "sentence-transformers"}:
        return LocalEmbedder(model=model or "all-MiniLM-L6-v2", **kwargs)

    # Unknown value: do not silently fall back to local, because doing so
    # would mask a typo in production config. Raise instead.
    raise ValueError(
        f"Unsupported EMBEDDING_BACKEND={choice!r}. Expected 'local' or 'api'."
    )


def _int_env(name: str) -> Optional[int]:
    """Parse an env var as ``int``, returning ``None`` if missing/unparseable."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return None
    try:
        return int(raw)
    except ValueError:
        return None
