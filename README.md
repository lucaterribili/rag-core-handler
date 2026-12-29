# rag-core-handler

Nucleo condiviso per un RAG su Qdrant: spezza i documenti markdown in chunk e costruisce nomi di collection, id dei punti e payload sempre uguali, così chi indicizza e chi cerca (Python, altri servizi) restano allineati. Senza dipendenze.

```
pip install rag-core-handler
```

## Cosa c'è

- **Chunking** (`rag_core_handler.chunking`): `markdown_to_text` e `chunk_by_h2`. Un chunk per sezione `##` se sta in 600 caratteri; una sezione più lunga si divide sui sottotitoli `###`-`######` (titolo «H2 > H3»), poi per paragrafi e frasi intere, senza tagliare a metà frase. Il testo dei chunk è piano.
- **Punti Qdrant** (`rag_core_handler.points`): `collection_name` (`rag_<dominio>`), `point_id` (uuid5 deterministico: reindicizzare sovrascrive), `build_payload` (con `schema_version`), `KEYWORD_INDEXES`, `payload_schema_version`.

## Esempio

```python
from rag_core_handler import chunk_by_h2, collection_name, point_id, build_payload

chunks = chunk_by_h2("## Orari\n\nAperto dal lunedì al venerdì.\n\n## Contatti\n\nTelefono 0123.")
col = collection_name(domain_name="Comune di Bologna")          # "rag_comune_di_bologna"
for c in chunks:
    pid = point_id("1", "doc-7", c.index)
    payload = build_payload(chunk=c, total_chunks=len(chunks), document_id="doc-7", domain_id="1",
                            domain_name="Comune di Bologna", title="Pronto Soccorso", url=None,
                            embedding_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    text_to_embed = c.embedding_text("Pronto Soccorso")        # «Titolo - Sezione\ntesto»
```

## Note

- Il limite predefinito di 600 caratteri per chunk è tarato su un modello di embedding che legge circa 128 token (MiniLM multilingue): con un altro modello va rivisto (`max_chars`).
- Un payload letto da Qdrant senza `schema_version` (collection indicizzate prima del campo) è la versione 0: forme diverse a seconda di chi indicizzava, in lettura ci si fida solo dei campi comuni (`payload_schema_version`).
- Embedding, estrazione delle entità e accesso a Qdrant non sono ancora inclusi.

## Sviluppo

```
uv venv && uv pip install -e ".[dev]" && pytest
```

Licenza: MIT.
