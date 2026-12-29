"""
Entità dei chunk. Le funzioni di raggruppamento sono pure; l'estrattore (`EntityExtractor`, extra `[entities]`) usa spaCy
con il modello italiano `lterribili/italian-spacy-ner-lemma`, scaricato da HuggingFace a una revisione fissata.

Un chunk su Python che cita Java di passaggio nomina entrambe (CODING_LANGUAGE), ma parla di Python: per scegliere il
chunk giusto serve solo la più frequente di ogni tipo (`dominant_entities`). Il resto resta in `entities`, come elenco
di tutte le menzioni. Una menzione è {"entity": tipo, "value": testo}.
"""
import threading
from collections import Counter
from typing import Dict, List, Optional, Sequence

DEFAULT_REPO = "lterribili/italian-spacy-ner-lemma"
# Commit del modello su HuggingFace (1.0.0). Cambiarlo cambia le entità estratte: va fatto di proposito.
DEFAULT_REVISION = "a8bef32e0ad67b22318be45a1a3a317053fa980e"

Mention = Dict[str, str]


def unique_mentions(mentions: List[Mention]) -> List[Mention]:
    """Tutte le entità nominate, senza doppioni (stesso tipo e stesso valore, senza badare alle maiuscole)."""
    seen, out = set(), []
    for m in mentions:
        key = (m["entity"], m["value"].lower())
        if key not in seen:
            seen.add(key)
            out.append(m)
    return out


def dominant_entities(mentions: List[Mention]) -> List[Mention]:
    """Per ogni tipo, l'entità più nominata (a parità, la prima comparsa); il valore restituito è la grafia più usata."""
    by_type: Dict[str, Counter] = {}
    surface: Dict[tuple, Counter] = {}
    for m in mentions:
        value = m["value"].strip()
        if not value:
            continue
        by_type.setdefault(m["entity"], Counter())[value.lower()] += 1
        surface.setdefault((m["entity"], value.lower()), Counter())[value] += 1
    result = []
    for entity, counts in by_type.items():
        best = max(counts, key=lambda v: counts[v])          # max tiene il primo inserito a parità
        result.append({"entity": entity, "value": surface[(entity, best)].most_common(1)[0][0]})
    return result


class EntityExtractor:
    """Estrae le menzioni di entità con spaCy. Il modello si carica al primo uso (da `model_path`, se dato, o da HuggingFace)."""

    def __init__(self, model_path: Optional[str] = None, repo_id: str = DEFAULT_REPO, revision: str = DEFAULT_REVISION,
                 exclude: Sequence[str] = ("lemmatizer",), batch_size: int = 32):
        self.model_path, self.repo_id, self.revision = model_path, repo_id, revision
        self.exclude, self.batch_size = list(exclude), batch_size
        self._nlp = None
        self._lock = threading.Lock()

    @property
    def nlp(self):
        if self._nlp is None:
            with self._lock:
                if self._nlp is None:
                    try:
                        import spacy
                    except ImportError as exc:       # pragma: no cover
                        raise ImportError("serve l'extra [entities]: pip install 'rag-core-handler[entities]'") from exc
                    path = self.model_path
                    if not path:
                        from huggingface_hub import snapshot_download
                        path = snapshot_download(self.repo_id, revision=self.revision)
                    self._nlp = spacy.load(path, exclude=self.exclude)
        return self._nlp

    def extract(self, texts: Sequence[str]) -> List[List[Mention]]:
        """Per ogni testo, tutte le menzioni di entità riconosciute, una per occorrenza."""
        return [[{"entity": ent.label_, "value": ent.text.strip()} for ent in doc.ents if ent.text.strip()]
                for doc in self.nlp.pipe(list(texts), batch_size=self.batch_size)]
