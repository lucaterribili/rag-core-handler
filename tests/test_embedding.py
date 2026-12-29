import json

import pytest

from rag_core_handler.embedding import DEFAULT_MODEL, Embedder, IncompatibleEmbeddingError, cosine, load_reference

fastembed = pytest.importorskip("fastembed")


def test_reference_file_is_the_expected_one():
    ref = load_reference()
    assert ref["model"] == DEFAULT_MODEL
    assert len(ref["vector"]) == 384 and ref["min_cosine"] == 0.99


def test_cosine_basics():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine([0, 0], [1, 0]) == 0.0


@pytest.fixture(scope="module")
def embedder():
    return Embedder()


def test_conformance_with_reference_vector(embedder):
    """Il test che conta: il vettore della frase di prova coincide con quello di riferimento (fastembed 0.9.1)."""
    ref = load_reference()
    value = cosine(embedder.embed_query(ref["probe"]), ref["vector"])
    assert value >= ref["min_cosine"], f"coseno {value:.4f}"


def test_vector_size_and_batch(embedder):
    assert embedder.vector_size == 384
    out = embedder.embed_passages(["uno", "due", "tre"])
    assert len(out) == 3 and all(len(v) == 384 for v in out)


def test_wrong_reference_raises(embedder, monkeypatch):
    bad = dict(load_reference(), vector=[1.0] + [0.0] * 383)
    monkeypatch.setattr("rag_core_handler.embedding.load_reference", lambda: bad)
    with pytest.raises(IncompatibleEmbeddingError):
        Embedder()._verify(embedder.model)
