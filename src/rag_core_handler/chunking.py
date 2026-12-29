"""
Chunking dei documenti per il RAG: markdown -> testo piano -> chunk per sezione h2.

Un chunk per ogni sezione h2 quando sta in 600 caratteri; una sezione più lunga si divide prima sui sottotitoli h3-h6
(titolo "H2 > H3"), poi per paragrafi e frasi intere, senza tagliare a metà frase.

Sostituisce le due copie da tenere allineate a mano (learning-manage-be e chatbot-training-engine), che avevano lo
stesso codice (verificato il 29/12/2026: differivano solo per i commenti).
"""
import html
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


def markdown_to_text(markdown: str) -> str:
    """Converte markdown in testo piano mantenendo i paragrafi separati da una riga vuota."""
    if not isinstance(markdown, str):
        return ""
    text = markdown.replace("\r\n", "\n")
    text = re.sub(r"```[^\n]*\n(.*?)```", r"\1", text, flags=re.DOTALL)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"^[ \t]{0,3}#{1,6}[ \t]*(.*?)[ \t]*#*[ \t]*$", r"\1", text, flags=re.MULTILINE)
    text = re.sub(r"^[ \t]{0,3}([-*_])([ \t]*\1){2,}[ \t]*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^[ \t]*>+[ \t]?", "", text, flags=re.MULTILINE)
    text = re.sub(r"^[ \t]*[-*+][ \t]+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^[ \t]*\d+[.)][ \t]+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^[ \t]*\|?[ \t]*:?-{2,}:?[ \t]*(\|[ \t]*:?-{2,}:?[ \t]*)*\|?[ \t]*\n?$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^[ \t]*\|(.*)\|[ \t]*$", lambda m: " ".join(c.strip() for c in m.group(1).split("|") if c.strip()), text, flags=re.MULTILINE)
    text = re.sub(r"(\*\*|__)(.+?)\1", r"\2", text)
    text = re.sub(r"(?<![\w*])[*_](?!\s)(.+?)(?<!\s)[*_](?![\w*])", r"\1", text)
    text = re.sub(r"~~(.+?)~~", r"\1", text)
    text = text.replace("`", "")
    text = html.unescape(text)
    paragraphs = [re.sub(r"[ \t]+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    return "\n\n".join(p for p in paragraphs if p)


H1_RE = re.compile(r"^#[ \t]+\S")
H2_RE = re.compile(r"^##[ \t]+(.+?)[ \t]*#*[ \t]*$")
FENCE_RE = re.compile(r"^[ \t]*(```|~~~)")

# Il modello di embedding (MiniLM multilingue) guarda i primi 128 token circa: misurato su testi lunghi, con 450 caratteri
# vede il 98,2% del significato, con 600 il 99,8%. Una sezione più lunga viene suddivisa, così nessun testo resta fuori.
DEFAULT_MAX_CHARS = 600
DEFAULT_OVERLAP = 60


@dataclass
class RagChunk:
    """Un chunk di documento: una sezione h2 (o una sua parte, se troppo lunga)."""
    heading: Optional[str]  # titolo h2; None per il testo prima del primo h2
    text: str               # testo piano
    part: int = 0           # 0-based, > 0 solo per le sezioni suddivise
    index: int = 0          # posizione del chunk nel documento
    # metadati di Cognitor (EnrichChunks)
    intent: Optional[str] = None             # senza prefisso ("opening_hours", non "ask_opening_hours")
    intent_confidence: Optional[float] = None
    entities: List[dict] = field(default_factory=list)  # [{"entity", "value"}]
    # domande generate dal testo di questo chunk (LinkQuestionsToChunks), con l'intento di ciascuna
    questions: List[dict] = field(default_factory=list)  # [{"question", "intent"}]

    def embedding_text(self, title: str) -> str:
        """Testo da embeddare: "Titolo documento - Titolo sezione" seguito dal contenuto."""
        label = title if not self.heading or self.heading == title else f"{title} - {self.heading}"
        return f"{label}\n{self.text}"


def split_sections(markdown: str) -> List[Tuple[Optional[str], str]]:
    """
    Divide il markdown in sezioni (titolo h2, corpo markdown). Il testo prima del primo h2 ha titolo None;
    gli h1 (il titolo del documento) sono scartati; h3 e successivi restano nel corpo della sezione.
    Gli `##` dentro i blocchi di codice non sono titoli.
    """
    sections: List[Tuple[Optional[str], List[str]]] = [(None, [])]
    in_fence = False
    for line in markdown.replace("\r\n", "\n").split("\n"):
        if FENCE_RE.match(line):
            in_fence = not in_fence
        elif not in_fence:
            h2 = H2_RE.match(line)
            if h2:
                sections.append((h2.group(1).strip(), []))
                continue
            if H1_RE.match(line):
                continue
        sections[-1][1].append(line)
    return [(heading, "\n".join(lines)) for heading, lines in sections]


def split_long_text(text: str, max_chars: int = DEFAULT_MAX_CHARS, overlap: int = DEFAULT_OVERLAP) -> List[str]:
    """Divide un testo in parti di ~max_chars con sovrapposizione, tagliando su fine frase o parola."""
    if len(text.strip()) <= max_chars:  # una parte sola: si mantengono gli a capo (liste, paragrafi)
        return [text.strip()] if text.strip() else []

    clean = " ".join(text.split())

    parts, start = [], 0
    while start < len(clean):
        end = min(start + max_chars, len(clean))
        if end < len(clean):
            last_punct = max(clean.rfind(". ", start, end), clean.rfind("; ", start, end))
            if last_punct != -1 and last_punct > start + max_chars // 2:
                end = last_punct + 1
            else:
                last_space = clean.rfind(" ", start, end)
                if last_space != -1 and last_space > start + max_chars // 2:
                    end = last_space
        part = clean[start:end].strip()
        if part:
            parts.append(part)
        if end >= len(clean):
            break
        start = max(end - overlap, start + 1)
        while 0 < start < len(clean) and clean[start - 1] != " ":  # la sovrapposizione parte da inizio parola
            start += 1
    return parts


SUBHEADING_RE = re.compile(r"^#{3,6}[ \t]+(.+?)[ \t]*#*[ \t]*$")
SENTENCE_END_RE = re.compile(r"(?<=[.!?…])[\"'”’)]*\s+(?=[\"'“‘(\[]*[A-ZÀ-Ý0-9])")


def split_subsections(markdown: str) -> List[Tuple[Optional[str], str]]:
    """Divide il corpo di una sezione h2 sui sottotitoli h3-h6: (titolo h3, corpo); il testo prima del primo è senza titolo."""
    subs: List[Tuple[Optional[str], List[str]]] = [(None, [])]
    in_fence = False
    for line in markdown.split("\n"):
        if FENCE_RE.match(line):
            in_fence = not in_fence
        elif not in_fence:
            m = SUBHEADING_RE.match(line)
            if m:
                subs.append((m.group(1).strip(), []))
                continue
        subs[-1][1].append(line)
    return [(h, "\n".join(lines)) for h, lines in subs]


def _units(text: str, max_chars: int) -> List[Tuple[str, int]]:
    """Il testo in unità non spezzabili (frasi, o parti di frase se una frase supera `max_chars`): (testo, paragrafo)."""
    units: List[Tuple[str, int]] = []
    for para_index, paragraph in enumerate(p for p in re.split(r"\n\s*\n", text) if p.strip()):
        paragraph = paragraph.strip()
        sentences = [x.strip() for x in SENTENCE_END_RE.split(paragraph) if x.strip()] if len(paragraph) > max_chars else [paragraph]
        for sentence in sentences:
            if len(sentence) <= max_chars:
                units.append((sentence, para_index))
            else:  # una frase più lunga del massimo: si taglia a parole come ultima risorsa
                units.extend((piece, para_index) for piece in split_long_text(sentence, max_chars, 0))
    return units


def pack_text(text: str, max_chars: int = DEFAULT_MAX_CHARS, overlap: int = DEFAULT_OVERLAP) -> List[str]:
    """
    Divide un testo in parti di al più `max_chars` senza tagliare le frasi: si impacchettano paragrafi e frasi interi.
    Quando una parte continua lo stesso paragrafo di quella prima, riparte dalle ultime frasi di questa (fino a `overlap`
    caratteri), così la parte non comincia a metà discorso. Un testo che sta in `max_chars` resta intero, con gli a capo.
    """
    if len(text.strip()) <= max_chars:
        return [text.strip()] if text.strip() else []

    parts: List[str] = []
    current: List[Tuple[str, int]] = []

    def joined(units: List[Tuple[str, int]]) -> str:
        out = ""
        for i, (u, para) in enumerate(units):
            out += u if i == 0 else (("\n" if para != units[i - 1][1] else " ") + u)
        return out

    for unit in _units(text, max_chars):
        if current and len(joined(current + [unit])) > max_chars:
            parts.append(joined(current))
            carried: List[Tuple[str, int]] = []
            if unit[1] == current[-1][1] and len(current) > 1:   # si continua lo stesso paragrafo
                size = 0
                for u in reversed(current):
                    if u[1] != unit[1] or size + len(u[0]) + 1 > overlap:
                        break
                    carried.insert(0, u)
                    size += len(u[0]) + 1
            current = carried
            while current and len(joined(current + [unit])) > max_chars:
                current.pop(0)
        current.append(unit)
    if current:
        tail = joined(current)
        if parts and tail in parts[-1]:    # la coda è già tutta nella parte prima (solo sovrapposizione)
            return parts
        parts.append(tail)
    return parts


def chunk_by_h2(markdown: str, max_chars: int = DEFAULT_MAX_CHARS, overlap: int = DEFAULT_OVERLAP) -> List[RagChunk]:
    """
    Un chunk per ogni sezione h2 (più uno per il testo che la precede) quando sta in `max_chars`. Una sezione più lunga si
    divide prima sui sottotitoli h3-h6 (titolo del chunk "H2 > H3"), poi per paragrafi e frasi intere (`pack_text`):
    nessuna parte comincia o finisce a metà frase, salvo per una frase più lunga del massimo. Le sezioni vuote sono
    scartate. Il testo dei chunk è piano (markdown rimosso).
    """
    chunks: List[RagChunk] = []
    for heading, body in split_sections(markdown):
        if len(markdown_to_text(body)) <= max_chars:
            groups = [(heading, markdown_to_text(body))]
        else:
            groups = []
            for sub, sub_body in split_subsections(body):
                label = heading if sub is None else (sub if heading is None else f"{heading} > {sub}")
                groups.append((label, markdown_to_text(sub_body)))
        parts_of: dict = {}
        for label, text in groups:
            for piece in pack_text(text, max_chars, overlap):
                part = parts_of.get(label, 0)
                parts_of[label] = part + 1
                chunks.append(RagChunk(heading=label, text=piece, part=part, index=len(chunks)))
    return chunks
