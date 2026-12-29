from rag_core_handler import chunk_by_h2, markdown_to_text


def test_one_chunk_per_short_h2_section():
    md = "# Titolo\n\nIntro.\n\n## Orari\n\nAperto dal lunedì al venerdì.\n\n## Contatti\n\nTelefono 0123."
    assert [c.heading for c in chunk_by_h2(md)] == [None, "Orari", "Contatti"]


def test_long_section_splits_on_subheadings_and_whole_sentences():
    sentence = "Questa è una frase completa di prova sul servizio offerto. "
    md = "## Servizi\n\n### Uno\n\n" + sentence * 8 + "\n\n### Due\n\n" + sentence * 8
    chunks = chunk_by_h2(md)
    assert all(c.heading.startswith("Servizi > ") for c in chunks)
    assert all(len(c.text) <= 600 and c.text.endswith(".") for c in chunks)


def test_no_chunk_starts_mid_sentence():
    md = "## Lungo\n\n" + " ".join(f"Frase numero {i} del documento di prova." for i in range(60))
    for c in chunk_by_h2(md):
        assert c.text.startswith("Frase"), c.text[:30]


def test_chunk_index_is_position_in_document():
    md = "## A\n\nUno.\n\n## B\n\nDue.\n\n## C\n\nTre."
    assert [c.index for c in chunk_by_h2(md)] == [0, 1, 2]


def test_code_fence_does_not_create_sections():
    md = "## Uso\n\n```\n## non un titolo\n```\n\nFine."
    assert [c.heading for c in chunk_by_h2(md)] == ["Uso"]


def test_markdown_to_text_strips_markup_and_keeps_paragraphs():
    out = markdown_to_text("# T\n\n**Grassetto** e [link](http://x.it).\n\n- voce uno\n- voce due")
    assert out == "T\n\nGrassetto e link.\n\nvoce uno\nvoce due"


def test_markdown_to_text_rejects_non_strings():
    assert markdown_to_text(None) == ""


def test_embedding_text_uses_title_and_heading():
    c = chunk_by_h2("## Orari\n\nAperto.")[0]
    assert c.embedding_text("Pronto Soccorso") == "Pronto Soccorso - Orari\nAperto."
    c2 = chunk_by_h2("Solo testo.")[0]
    assert c2.embedding_text("Titolo") == "Titolo\nSolo testo."
