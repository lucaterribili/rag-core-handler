"""
Nomi e identificatori del RAG su Qdrant: nome della collection, id dei punti, payload dei chunk.

Funzioni pure, senza dipendenze: così indicizzatore (Django), assistente (Cognitor) e servizio Java/FastAPI
costruiscono gli stessi nomi, gli stessi id e lo stesso payload. Il formato è quello delle collection già indicizzate.
"""
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional

from rag_core_handler.chunking import RagChunk

# Versione del formato del payload. Le collection indicizzate prima che esistesse il campo non lo hanno: vedi `payload_schema_version`.
SCHEMA_VERSION = 1

# Campi del payload su cui Qdrant deve avere un indice keyword (ricerca per filtro).
KEYWORD_INDEXES = ["domain_id", "domain_name", "document_id", "intent", "entity_types", "entity_values"]


def collection_name(domain_name: Optional[str] = None, name: Optional[str] = None, domain_id: Any = None) -> str:
    """`rag_<dominio>`: si usa `domain_name`, altrimenti `name`, altrimenti l'id; i caratteri diversi da lettere, cifre e `_` diventano `_`."""
    raw = domain_name or name or str(domain_id)
    clean = re.sub(r"[^a-zA-Z0-9_]", "_", raw).strip("_").lower()
    return f"rag_{clean or str(domain_id).replace('-', '_')}"


def point_id(domain_key: Any, document_id: Any, chunk_index: int) -> str:
    """Id deterministico del punto: reindicizzare lo stesso chunk lo sovrascrive invece di duplicarlo."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{domain_key}_{document_id}_{chunk_index}"))


def build_payload(
    *,
    chunk: RagChunk,
    total_chunks: int,
    document_id: Any,
    domain_id: Any,
    domain_name: str,
    title: str,
    url: Optional[str],
    embedding_model: str,
    entities: Optional[Iterable[Dict[str, str]]] = None,
    subject_entities: Optional[Iterable[Dict[str, str]]] = None,
    indexed_at: Optional[str] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Payload di un chunk. `entities` sono tutte le menzioni del chunk; `subject_entities` quelle di cui il chunk parla
    (titolo e sezione): se mancano o sono vuote, `entity_values` ripiega su `entities`. Ogni entità è {"entity", "value"}.
    Senza `entities` si usano quelle del chunk (`chunk.entities`, messe da Cognitor). `intent`, `intent_confidence` e `questions`
    del chunk (None / vuoti se non ci sono) sono sempre nel payload; `extra` aggiunge campi del chiamante (es. cliente, tipo di contenuto).
    """
    entities: List[Dict[str, str]] = list(chunk.entities if entities is None else entities)
    about = list(subject_entities) if subject_entities is not None else []
    payload = {
        "schema_version": SCHEMA_VERSION,
        "document_id": str(document_id),
        "domain_id": str(domain_id),
        "domain_name": domain_name,
        "title": title,
        "heading": chunk.heading,
        "url": url or "",
        "chunk_index": chunk.index,
        "part": chunk.part,
        "total_chunks": total_chunks,
        "text": chunk.text,
        "indexed_at": indexed_at or datetime.now(timezone.utc).isoformat(),
        "embedding_model": embedding_model,
        "entities": entities,
        "entity_types": sorted({e["entity"] for e in entities}),
        "entity_values": sorted({e["value"] for e in (about or entities)}),
        "intent": chunk.intent,
        "intent_confidence": chunk.intent_confidence,
        "questions": chunk.questions,
    }
    if extra:
        payload.update(extra)
    return payload


def payload_schema_version(payload: Dict[str, Any]) -> int:
    """Versione del payload letto da Qdrant. Senza il campo (collection indicizzate prima) è la 0: forme diverse a seconda di chi
    indicizzava; in lettura ci si fida solo dei campi comuni (text, title, heading, url, document_id, entity_values)."""
    return int((payload or {}).get("schema_version", 0))
