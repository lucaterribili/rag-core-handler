"""
Indicizzazione di un documento markdown su Qdrant: chunk -> embedding -> entità -> punti. Servono gli extra `[embed]` e `[qdrant]`;
`[entities]` solo se si passa un estrattore; chi indicizza con altri dati o altro schema usa i pezzi singoli.
"""
from datetime import datetime, timezone
from typing import Any, Optional

from rag_core_handler.chunking import chunk_by_h2
from rag_core_handler.points import build_payload, collection_name as make_collection_name, point_id as make_point_id
from rag_core_handler.store import Point, QdrantStore


def index_document(store: QdrantStore, embedder, extractor=None, *, content: str, document_id: Any, domain_id: Any, domain_name: str,
                   title: str, url: Optional[str] = None, collection: Optional[str] = None, name: Optional[str] = None) -> dict:
    """
    Indicizza il documento (sostituendo i chunk che aveva) e restituisce {"collection", "chunks_indexed"}.
    `embedder` è un `Embedder`; `extractor` un `EntityExtractor`, facoltativo: senza, i chunk non hanno entità (chi ha già un suo NER non installa spaCy). La collection è `rag_<dominio>` (da `domain_name`/`name`/`domain_id`).
    Di ogni chunk si estraggono le entità di cui parla (titolo e sezione, `entity_values`) e tutte quelle che nomina.
    """
    collection = collection or make_collection_name(domain_name, name, domain_id)
    store.ensure_collection(collection, embedder.vector_size)
    store.delete_document(collection, document_id)

    chunks = chunk_by_h2(content or "")
    if not chunks:
        return {"collection": collection, "chunks_indexed": 0}

    vectors = embedder.embed_passages([c.embedding_text(title) for c in chunks])
    if extractor is None:
        about = mentioned = [[] for _ in chunks]
    else:
        about = extractor.extract([f"{title}. {c.heading or ''}" for c in chunks])
        mentioned = extractor.extract([f"{title}. {c.heading or ''}. {c.text}" for c in chunks])
    indexed_at = datetime.now(timezone.utc).isoformat()
    domain_key = str(domain_id)
    points = [
        Point(id=make_point_id(domain_key, document_id, c.index), vector=v,
              payload=build_payload(chunk=c, total_chunks=len(chunks), document_id=document_id, domain_id=domain_key,
                                    domain_name=domain_name, title=title, url=url, embedding_model=embedder.model_name,
                                    entities=ents, subject_entities=subj, indexed_at=indexed_at))
        for c, v, ents, subj in zip(chunks, vectors, mentioned, about)
    ]
    store.upsert(collection, points)
    return {"collection": collection, "chunks_indexed": len(points)}
