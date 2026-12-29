import pytest

from rag_core_handler import dominant_entities, unique_mentions


def m(entity, value):
    return {"entity": entity, "value": value}


def test_per_type_only_the_most_frequent_value_is_kept():
    mentions = [m("CODING_LANGUAGE", "Python")] * 4 + [m("CODING_LANGUAGE", "Java"), m("CITY", "Roma")]
    assert dominant_entities(mentions) == [m("CODING_LANGUAGE", "Python"), m("CITY", "Roma")]


def test_counting_ignores_case_and_keeps_the_most_used_spelling():
    mentions = [m("CODING_LANGUAGE", "python"), m("CODING_LANGUAGE", "Python"), m("CODING_LANGUAGE", "Python")]
    assert dominant_entities(mentions) == [m("CODING_LANGUAGE", "Python")]


def test_tie_goes_to_the_first_mentioned():
    assert dominant_entities([m("CITY", "Roma"), m("CITY", "Milano")]) == [m("CITY", "Roma")]


def test_unique_mentions_keeps_every_value_once():
    mentions = [m("CITY", "Roma"), m("CITY", "roma"), m("CITY", "Milano")]
    assert unique_mentions(mentions) == [m("CITY", "Roma"), m("CITY", "Milano")]


def test_extractor_finds_entities_with_the_published_model():
    pytest.importorskip("spacy")
    from rag_core_handler.entities import EntityExtractor
    out = EntityExtractor().extract(["Il Comune di Bologna ha pubblicato il bando il 12 marzo 2026.", ""])
    assert {"entity": "CITY", "value": "Bologna"} in out[0] or any(e["entity"] == "ORGANIZZATION" for e in out[0])
    assert any(e["entity"] == "DATE" for e in out[0])
    assert out[1] == []
