import pytest

pytest.importorskip("qdrant_client")

from rag_core_handler import payload_schema_version
from rag_core_handler.indexer import index_document
from rag_core_handler.store import QdrantStore, create_client


class FakeEmbedder:
    model_name = "fake"
    vector_size = 4

    def embed_passages(self, texts):
        return [[float(len(t) % 7), 1.0, 0.0, 0.0] for t in texts]


class FakeExtractor:
    def extract(self, texts):
        return [[{"entity": "CITY", "value": "Roma"}] if "Roma" in t else [] for t in texts]


MD = "## Orari\n\nAperto a Roma dal lunedì.\n\n## Contatti\n\nTelefono 0123."


def _run(store, content=MD):
    return index_document(store, FakeEmbedder(), FakeExtractor(), content=content, document_id="d1", domain_id=5,
                          domain_name="ASL Roma", title="PS", url=None)


def test_index_document_writes_chunks_with_payload():
    store = QdrantStore(create_client(url=":memory:"))
    out = _run(store)
    assert out == {"collection": "rag_asl_roma", "chunks_indexed": 2}
    hits = store.search("rag_asl_roma", [1.0, 1.0, 0.0, 0.0], limit=10)
    assert len(hits) == 2
    by_heading = {h.payload["heading"]: h.payload for h in hits}
    assert by_heading["Orari"]["entity_values"] == ["Roma"] and by_heading["Contatti"]["entity_values"] == []
    assert payload_schema_version(by_heading["Orari"]) == 1 and by_heading["Orari"]["embedding_model"] == "fake"


def test_reindexing_replaces_the_old_chunks():
    store = QdrantStore(create_client(url=":memory:"))
    _run(store)
    out = _run(store, "## Solo\n\nUn chunk.")
    assert out["chunks_indexed"] == 1
    assert len(store.search("rag_asl_roma", [1.0, 1.0, 0.0, 0.0], limit=10)) == 1


def test_empty_document_indexes_nothing():
    store = QdrantStore(create_client(url=":memory:"))
    assert _run(store, "")["chunks_indexed"] == 0


def test_without_extractor_chunks_have_no_entities():
    store = QdrantStore(create_client(url=":memory:"))
    out = index_document(store, FakeEmbedder(), content=MD, document_id="d1", domain_id=5, domain_name="ASL Roma", title="PS")
    assert out["chunks_indexed"] == 2
    assert all(h.payload["entities"] == [] and h.payload["entity_values"] == [] for h in store.search("rag_asl_roma", [1.0, 1.0, 0.0, 0.0], limit=10))
