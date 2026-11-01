"""Parse the HTML text of an act from adilet.zan.kz into structured articles.

Observed markup (both languages, 2026 version of the site):

* Structural headings (Part / Section / Chapter / Paragraph) live in ``<h3>``; several
  levels can share one ``<h3>`` separated by ``<br>`` with an ``<a name="zNNN">`` anchor
  before each line.
* Article headings are either ``<p><b><a name="z1"></a>Статья 1. Title</b></p>`` (Labour,
  Tax codes) or ``<h3 id="z855">Статья 2. Title</h3>`` (Civil Code, Constitution). In the
  Constitution articles have no title ("Статья 2"). Kazakh: ``1-бап. Title``.
* Amendment notes are ``<span class="note">`` and footnote paragraphs starting with
  "Сноска." (ru) / "Ескерту." (kz); some footnotes are loose text separated by ``<br>``.
* Editorial notes of the publisher start with "Примечание ИЗПИ!" / "Примечание РЦПИ!".
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

from bs4 import BeautifulSoup, NavigableString, Tag

from kzlaw.corpus import Language
from kzlaw.ingest.models import Article, Hierarchy, LawDocument

LineKind = Literal["heading", "body", "amendment"]

BLOCK_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
INLINE_TAGS = {"a", "b", "strong", "i", "em", "u", "span", "font", "sup", "sub", "small"}

_NUM = r"\d+(?:-\d+)*"
_ROMAN = r"[IVXLCІ]+"

ARTICLE_PATTERNS = [
    re.compile(rf"^Статья\s+({_NUM})\s*\.?\s*(.*)$", re.IGNORECASE),
    re.compile(rf"^({_NUM})\s*-\s*бап\s*\.?\s*(.*)$", re.IGNORECASE),
]

STRUCTURE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("part", re.compile(r"^(ОБЩАЯ|ОСОБЕННАЯ)\s+ЧАСТЬ\b", re.IGNORECASE)),
    ("part", re.compile(r"^(ЖАЛПЫ|ЕРЕКШЕ)\s+БӨЛІК\b", re.IGNORECASE)),
    ("section", re.compile(rf"^Раздел\s+({_NUM}|{_ROMAN})\b", re.IGNORECASE)),
    ("section", re.compile(rf"^({_NUM}|{_ROMAN})\s*-?\s*бөлім\b", re.IGNORECASE)),
    ("chapter", re.compile(rf"^Глава\s+{_NUM}\b", re.IGNORECASE)),
    ("chapter", re.compile(rf"^{_NUM}\s*-\s*тарау\b", re.IGNORECASE)),
    ("paragraph", re.compile(rf"^Параграф\s+{_NUM}\b", re.IGNORECASE)),
    ("paragraph", re.compile(rf"^{_NUM}\s*-\s*параграф\b", re.IGNORECASE)),
]
LEVELS = ["part", "section", "chapter", "paragraph"]

AMENDMENT_RE = re.compile(r"^(Сноска|Ескерту)\s*\.", re.IGNORECASE)
EDITORIAL_RE = re.compile(r"^(Примечание\s+(ИЗПИ|РЦПИ)|\S*(ЗҚАИ|РҚАО)\S*\s+ескертпесі)", re.I)
REPEALED_RE = re.compile(
    r"^(\(?исключен[аоы]?\b|утратил[аио]?\s+силу|алып\s+тасталды|күші\s+жойылды)", re.IGNORECASE
)


@dataclass
class Line:
    kind: LineKind
    text: str
    anchor: str | None = None


def normalize(text: str) -> str:
    text = text.replace("\xa0", " ").replace("​", "")
    return re.sub(r"\s+", " ", text).strip()


def _first_anchor(node: Tag) -> str | None:
    if node.name == "a" and node.get("name"):
        return str(node["name"])
    a = node.find("a", attrs={"name": True})
    return str(a["name"]) if a else None


def _segments(node: Tag) -> Iterator[tuple[str, str | None]]:
    """Split an element's content on <br>, yielding (text, anchor) per segment."""
    parts: list[str] = []
    anchor: str | None = None
    for child in node.children:
        if isinstance(child, Tag) and child.name == "br":
            yield normalize("".join(parts)), anchor
            parts, anchor = [], None
            continue
        if isinstance(child, Tag):
            anchor = anchor or _first_anchor(child)
            if child.find("br"):
                # nested <br> (e.g. <b>Line<br>Line</b>): recurse to keep segments apart
                inner = list(_segments(child))
                for i, (txt, anc) in enumerate(inner):
                    parts.append(txt)
                    anchor = anchor or anc
                    if i < len(inner) - 1:
                        yield normalize("".join(parts)), anchor
                        parts, anchor = [], None
                continue
            parts.append(child.get_text(" "))
        else:
            parts.append(str(child))
    yield normalize("".join(parts)), anchor


def _is_all_bold(p: Tag) -> bool:
    full = normalize(p.get_text(" "))
    if not full:
        return False
    bold = normalize(" ".join(b.get_text(" ") for b in p.find_all(["b", "strong"])))
    return bold == full


def _table_text(table: Tag) -> str:
    rows = []
    for tr in table.find_all("tr"):
        cells = [normalize(td.get_text(" ")) for td in tr.find_all(["td", "th"])]
        cells = [c for c in cells if c]
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def _body_lines(p: Tag) -> Iterator[Line]:
    """A regular paragraph: strip inline amendment notes into separate lines."""
    full = normalize(p.get_text(" "))
    anchor = p.get("id") or _first_anchor(p)
    anchor = str(anchor) if anchor else None
    if AMENDMENT_RE.match(full):
        yield Line("amendment", full, anchor)
        return
    for note in p.find_all("span", class_="note"):
        note_text = normalize(note.get_text(" "))
        note.decompose()
        if len(note_text) > 3:
            yield Line("amendment", note_text, anchor)
    text = normalize(p.get_text(" "))
    if text:
        yield Line("body", text, anchor)


def html_to_lines(html: str) -> list[Line]:
    soup = BeautifulSoup(html, "lxml")
    root = soup.find("article") or soup.body or soup
    lines: list[Line] = []
    loose: list[str] = []

    def flush_loose() -> None:
        text = normalize("".join(loose))
        loose.clear()
        if text:
            kind: LineKind = "amendment" if AMENDMENT_RE.match(text) else "body"
            lines.append(Line(kind, text))

    def walk(node: Tag) -> None:
        for child in node.children:
            if isinstance(child, NavigableString):
                loose.append(str(child))
                continue
            if not isinstance(child, Tag):
                continue
            name = child.name
            if name == "br":
                flush_loose()
            elif name in BLOCK_HEADINGS:
                flush_loose()
                fallback = child.get("id")
                for i, (text, anchor) in enumerate(_segments(child)):
                    if text:
                        anc = anchor or (str(fallback) if i == 0 and fallback else None)
                        lines.append(Line("heading", text, anc))
            elif name == "p":
                flush_loose()
                if _is_all_bold(child):
                    fallback = child.get("id")
                    for text, anchor in _segments(child):
                        if text:
                            lines.append(Line("heading", text, anchor or fallback))
                else:
                    lines.extend(_body_lines(child))
            elif name == "table":
                flush_loose()
                text = _table_text(child)
                if text:
                    lines.append(Line("body", text))
            elif name in INLINE_TAGS and not child.find(["p", "table", *BLOCK_HEADINGS]):
                loose.append(child.get_text(" "))
            else:
                flush_loose()
                walk(child)
        flush_loose()

    walk(root)
    return lines


def match_article(text: str) -> tuple[str, str] | None:
    for pattern in ARTICLE_PATTERNS:
        m = pattern.match(text)
        if m:
            return m.group(1), m.group(2).strip()
    return None


def match_structure(text: str) -> str | None:
    for level, pattern in STRUCTURE_PATTERNS:
        if pattern.match(text):
            return level
    return None


def _is_repealed(article: Article) -> bool:
    if REPEALED_RE.match(article.title):
        return True
    return (
        len(article.paragraphs) == 1
        and len(article.paragraphs[0]) < 400
        and bool(REPEALED_RE.match(article.paragraphs[0]))
    )


def parse_lines(lines: list[Line]) -> tuple[list[str], list[Article]]:
    preamble: list[str] = []
    articles: list[Article] = []
    hierarchy = Hierarchy()
    current: Article | None = None
    last_structure: str | None = None  # level of the heading just seen, for title lines

    for line in lines:
        if line.kind == "heading":
            art = match_article(line.text)
            if art:
                number, title = art
                current = Article(
                    number=number,
                    title=title,
                    heading=line.text,
                    anchor=line.anchor,
                    hierarchy=hierarchy.model_copy(),
                )
                articles.append(current)
                last_structure = None
                continue
            level = match_structure(line.text)
            if level:
                idx = LEVELS.index(level)
                values = hierarchy.model_dump()
                values[level] = line.text
                for lower in LEVELS[idx + 1 :]:
                    values[lower] = None
                hierarchy = Hierarchy(**values)
                current = None
                last_structure = level
                continue
            if last_structure:
                # e.g. "Раздел I" followed by a separate heading with its title
                values = hierarchy.model_dump()
                values[last_structure] = f"{values[last_structure]}. {line.text}"
                hierarchy = Hierarchy(**values)
                last_structure = None
                continue
            # bold line that is neither article nor structure: treat as text
        last_structure = None
        if EDITORIAL_RE.match(line.text):
            continue
        if current is None:
            if line.kind != "amendment":
                preamble.append(line.text)
        elif line.kind == "amendment":
            current.amendments.append(line.text)
        else:
            current.paragraphs.append(line.text)

    for article in articles:
        article.repealed = _is_repealed(article)
    return preamble, articles


def parse_document(raw: dict[str, Any], language: Language) -> LawDocument:
    """Turn the ``document`` object from the adilet API into a LawDocument."""
    lines = html_to_lines(raw["text_content"])
    preamble, articles = parse_lines(lines)
    title_key = "title_ru" if language == "rus" else "title_kz"
    title = (
        raw.get(title_key) or raw.get("title_ru") or raw.get("official_name") or raw["group_number"]
    )
    return LawDocument(
        ngr=raw["group_number"],
        language=language,
        title=normalize(title),
        official_name=normalize(raw.get("official_name") or ""),
        status=raw.get("status") or "",
        adoption_date=raw.get("adoption_date") or None,
        updated_at=raw.get("updated_at") or None,
        preamble=preamble,
        articles=articles,
    )
