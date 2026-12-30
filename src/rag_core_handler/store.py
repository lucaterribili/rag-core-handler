"""
Accesso a Qdrant (extra `[qdrant]`): crea la collection, toglie i chunk di un documento, scrive i punti, cerca.
Gli scrittori (Django, training engine) e i lettori (Cognitor, servizio di ricerca) usano le stesse operazioni.
"""
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from rag_core_handler.points import KEYWORD_INDEXES

logger = logging.getLogger(__name__)


@dataclass
class Point:
    id: str
    vector: Sequence[float]
    payload: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Hit:
    score: float
    payload: Dict[str, Any]
    id: Any = None
    collection: str = ""      # collection di provenienza (valorizzata da `search` e da `search_all`)


def _models():
    try:
        from qdrant_client import models
    except ImportError as exc:       # pragma: no cover
        raise ImportError("serve l'extra [qdrant]: pip install 'rag-core-handler[qdrant]'") from exc
    return models


def create_client(url: str = "", host: str = "localhost", port: int = 6333, api_key: Optional[str] = None, timeout: float = 5.0):
    """Client Qdrant: `url` se c'è, altrimenti `host` e `port`. `url=":memory:"` crea un'istanza in memoria (per i test)."""
    from qdrant_client import QdrantClient
    if url:
        return QdrantClient(url=url, api_key=api_key, timeout=int(timeout)) if url != ":memory:" else QdrantClient(":memory:")
    return QdrantClient(host=host, port=port, api_key=api_key, timeout=int(timeout))


class QdrantStore:
    def __init__(self, client):
        self.client = client

    def list_collections(self, vector_size: Optional[int] = None) -> List[str]:
        """Nomi delle collection, in ordine alfabetico. Con `vector_size` solo quelle con vettori di quella dimensione
        (le altre non sono interrogabili con lo stesso vettore)."""
        names = sorted(c.name for c in self.client.get_collections().collections)
        if vector_size is None:
            return names
        return [n for n in names if self._vector_size(n) == vector_size]

    def _vector_size(self, name: str) -> Optional[int]:
        vectors = self.client.get_collection(name).config.params.vectors
        return getattr(vectors, "size", None)          # più vettori con nome: non è una collection del RAG

    def collection_exists(self, name: str) -> bool:
        return name in [c.name for c in self.client.get_collections().collections]

    def ensure_collection(self, name: str, vector_size: int, keyword_indexes: Sequence[str] = KEYWORD_INDEXES) -> None:
        """Crea la collection (coseno) con gli indici keyword. Se esiste, crea gli indici che mancano e controlla le dimensioni."""
        models = _models()
        if not self.collection_exists(name):
            self.client.create_collection(
                collection_name=name, vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE))
        else:
            size = self.client.get_collection(name).config.params.vectors.size
            if size != vector_size:
                raise ValueError(f"La collection {name} ha vettori da {size} dimensioni, ma il modello ne produce {vector_size}")
        for field_name in keyword_indexes:      # creare un indice già esistente non cambia nulla
            self.client.create_payload_index(collection_name=name, field_name=field_name, field_schema=models.PayloadSchemaType.KEYWORD)

    def delete_document(self, collection: str, document_id: Any) -> bool:
        """Toglie tutti i chunk di un documento. False (con un avviso) se Qdrant fallisce: l'indicizzazione prosegue."""
        models = _models()
        try:
            self.client.delete(
                collection_name=collection,
                points_selector=models.FilterSelector(filter=models.Filter(
                    must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=str(document_id)))])))
            return True
        except Exception as exc:
            logger.warning("Eliminazione vecchi chunk per doc %s fallita: %s", document_id, exc)
            return False

    def delete_collection(self, name: str) -> None:
        self.client.delete_collection(name)

    def upsert(self, collection: str, points: Sequence[Point]) -> None:
        models = _models()
        self.client.upsert(collection_name=collection,
                           points=[models.PointStruct(id=p.id, vector=list(p.vector), payload=p.payload) for p in points])

    def search(self, collection: str, vector: Sequence[float], limit: int = 10, score_threshold: Optional[float] = None,
               document_ids: Optional[Sequence[str]] = None, filters: Optional[Mapping[str, Any]] = None) -> List[Hit]:
        """Chunk più simili al vettore; `document_ids` limita la ricerca a quei documenti, `filters` ({campo: valore}) ai chunk con quel metadato."""
        models = _models()
        must = []
        if document_ids:
            must.append(models.FieldCondition(key="document_id", match=models.MatchAny(any=list(document_ids))))
        must += [models.FieldCondition(key=k, match=models.MatchValue(value=str(v))) for k, v in (filters or {}).items()]
        query_filter = models.Filter(must=must) if must else None
        result = self.client.query_points(collection_name=collection, query=list(vector), query_filter=query_filter,
                                          limit=limit, score_threshold=score_threshold, with_payload=True)
        return [Hit(score=p.score, payload=p.payload or {}, id=p.id, collection=collection) for p in result.points]

    def search_all(self, vector: Sequence[float], limit: int = 10, score_threshold: Optional[float] = None,
                   collections: Optional[Sequence[str]] = None, document_ids: Optional[Sequence[str]] = None,
                   filters: Optional[Mapping[str, Any]] = None) -> List[Hit]:
        """Cerca in più collection con lo stesso vettore e unisce i risultati per punteggio (i migliori `limit`).

        Senza `collections` cerca in tutte quelle con vettori della dimensione di `vector`; ogni `Hit` dice da quale
        collection viene. Una collection che non risponde si salta (con un avviso) e non blocca le altre."""
        names = list(collections) if collections else self.list_collections(vector_size=len(vector))
        hits: List[Hit] = []
        for name in names:
            try:
                hits += self.search(name, vector, limit=limit, score_threshold=score_threshold, document_ids=document_ids, filters=filters)
            except Exception as exc:
                logger.warning("ricerca nella collection %s non riuscita: %s", name, exc)
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:limit]
