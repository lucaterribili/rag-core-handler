"""
Embedding dei testi per il RAG, con `fastembed` fissato in un posto solo (extra `[embed]`).

Perché la versione è fissata: la stessa frase, con lo stesso modello, ha vettori diversi in versioni diverse di
fastembed (0.5.1 contro 0.9.1: coseno 0,66). Con la versione sbagliata la ricerca non trova niente e non dà errori.
`Embedder` quindi, per il modello di riferimento, confronta un vettore di prova con quello salvato nel pacchetto
(`data/qdrant_embedding_reference.json`, calcolato con fastembed 0.9.1) e rifiuta di lavorare se il coseno è sotto soglia.

Passaggi (chunk da indicizzare) e domande hanno due metodi distinti, come in fastembed (`passage_embed` / `query_embed`).
"""
import json
import math
import threading
from importlib import resources
from typing import Any, List, Optional, Sequence

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
PINNED_FASTEMBED = "0.9.1"


class IncompatibleEmbeddingError(RuntimeError):
    """I vettori prodotti non coincidono con quelli di riferimento: non vanno usati né per indicizzare né per cercare."""


def load_reference() -> dict:
    with resources.files("rag_core_handler").joinpath("data/qdrant_embedding_reference.json").open(encoding="utf-8") as f:
        return json.load(f)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class Embedder:
    """Wrapper di `fastembed.TextEmbedding`: caricamento al primo uso, thread-safe, con controllo di compatibilità."""

    def __init__(self, model_name: str = DEFAULT_MODEL, cache_dir: Optional[str] = None, check: bool = True, **kwargs: Any):
        self.model_name = model_name
        self._cache_dir = cache_dir
        self._kwargs = kwargs
        self._check = check
        self._model = None
        self._lock = threading.Lock()

    @property
    def model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        from fastembed import TextEmbedding
                    except ImportError as exc:      # pragma: no cover
                        raise ImportError("serve l'extra [embed]: pip install 'rag-core-handler[embed]'") from exc
                    model = TextEmbedding(model_name=self.model_name, cache_dir=self._cache_dir, **self._kwargs)
                    if self._check:
                        self._verify(model)
                    self._model = model
        return self._model

    def _verify(self, model) -> None:
        """Solo per il modello di riferimento: coseno del vettore di prova contro quello salvato."""
        ref = load_reference()
        if ref.get("model") != self.model_name:
            return
        value = cosine([float(x) for x in next(iter(model.query_embed([ref["probe"]])))], ref["vector"])
        if value < ref.get("min_cosine", 0.99):
            try:
                from importlib import metadata
                installed = metadata.version("fastembed")
            except Exception:                       # pragma: no cover
                installed = "?"
            raise IncompatibleEmbeddingError(
                f"fastembed {installed} produce vettori incompatibili con quelli indicizzati (coseno {value:.3f} sulla frase di prova, "
                f"soglia {ref.get('min_cosine', 0.99)}); serve fastembed=={ref.get('fastembed', PINNED_FASTEMBED)}")

    def embed_passages(self, texts: Sequence[str]) -> List[List[float]]:
        return [[float(x) for x in v] for v in self.model.passage_embed(list(texts))]

    def embed_queries(self, texts: Sequence[str]) -> List[List[float]]:
        return [[float(x) for x in v] for v in self.model.query_embed(list(texts))]

    def embed_query(self, text: str) -> List[float]:
        return self.embed_queries([text])[0]

    @property
    def vector_size(self) -> int:
        return len(self.embed_passages(["test"])[0])
