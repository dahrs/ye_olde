"""LLM-free ingestion for a source that publishes its own structured,
machine-readable catalog metadata -- an alternative to `acquire.py`'s
LLM-based `propose_metadata()`, used instead of it whenever a URL matches
something registered here. `acquire.acquire_source` tries
`resolve_structured_documents` first; `None` (no match) means "this source
isn't known to skip the LLM for" and it falls through to the ordinary LLM
path unchanged -- "not specified" always means LLM, exactly as asked.

First and so far only real case: Perseus Digital Library's CTS format
(github.com/PerseusDL/canonical-<lang>Lit). Each work directory carries a
`__cts__.xml` file that explicitly, textually tags every file belonging to
that work as an edition (the original-language text), a translation (its
own `xml:lang`), or a commentary (about the work, not the work itself --
always skipped, same reasoning as skipping a biography page in
`survey.py`'s prompt). Each individual document's own TEI header is just
as structured: `<author>` (the original author), `<editor role="translator">`
(a translation's translator) or plain `<editor>` (an edition's editor), and
`<sourceDesc>`'s `<imprint><date>` (that specific print edition/translation's
own publication year) -- no LLM call needed to tell any of this apart, or
to read off a name/year, for any of it.

One exception, scoped deliberately narrowly: a classical edition's own
`<date>` is the modern SCHOLARLY EDITION's publication year (e.g. 1881 for
Greenough's Aeneid edition), not Virgil's actual ~19 BC composition date --
and this corpus's `year` field means the latter (see the existing
`ang-995-...`/`lat-523-...` folders: both already date the original work
itself, not a later editor's printing of it). Perseus doesn't carry that
historical date anywhere in its own metadata, so `_composition_year` asks
the configured LLM for it. Wikidata's own structured "inception" (P571)
claim was tried first in an earlier version of this -- dropped after it
was caught live giving a confidently wrong answer for a well-documented
case (100 BC for the Aeneid, vs. Virgil's actual, extremely well-attested
~19 BC; the LLM got this one right): Wikidata's P571 is crowd-sourced, not
curated by a classicist, so a wrong claim there can't be told apart from a
correct one without an independent check anyway. This lookup is
deliberately only ever used for the edition entry in the work's OWN
original language (never a translation, whose own publication year Perseus
already states directly and reliably).

A translation whose own label/description identifies an AI model (so far:
Perseus's own `anon.beowulf.brunetti-deepseek2026-eng1`, labeled "(AI
draft)") keeps that provenance as its `author` field (e.g. "DeepSeek"),
never silently presented as a period-appropriate human translator's work.
"""

from __future__ import annotations

import html.entities
import itertools
import re
import unicodedata
from dataclasses import dataclass
from typing import Literal
from xml.etree import ElementTree

import httpx
from pydantic import BaseModel

from ..common.llm_client import call_llm_json
from ..common.logging import get_logger
from ..prompt import load_prompt
from .corpus_files import authors_plausibly_match

_log = get_logger(__name__)

_YEAR_SYSTEM_PROMPT = load_prompt("ingest", "lookup_composition_year_system")

_USER_AGENT = "ye_olde-corpus-acquirer/0.1 (+https://github.com/dahrs/ye_olde; structured-source ingestion)"
_HTTP_TIMEOUT_SECONDS = 60.0

Role = Literal["edition", "translation"]


class ResolvedDocument(BaseModel):
    """One document this module has fully resolved, ready for
    `acquire.py` to write under `data/raw/` -- the structured-source
    equivalent of what `acquire.propose_metadata` infers via an LLM for
    the generic path. `role` is kept (not just folded into the filename)
    because it drives `acquire.py`'s merge-with-an-existing-folder
    decision: an edition has at most one legitimate slot per language in
    a work's folder, a translation may legitimately have several (the
    same work translated again in a later era).

    `original_author` is kept separate from `author` -- `author` is
    role-specific (the original author for an edition, but a translator's
    own name for a translation), while `original_author` is always the
    work's true original author (from each document's own TEI header,
    which names it consistently across every file in the cluster, edition
    or translation alike). `acquire.py` matches an existing `data/raw/`
    folder by title + `original_author`, never by `author` -- matching by
    a translator's name would never find the folder a different
    translator's version of the very same work already lives in.
    """

    lang_code: str
    year: int  # may be negative (BC) -- see corpus_files.build_corpus_filename
    title: str
    author: str
    original_author: str
    source: str
    role: Role
    content: str
    origin_url: str


def resolve_structured_documents(url: str, *, model: str | None = None) -> list[ResolvedDocument] | None:
    """`None` for any URL that doesn't match a source registered here --
    the default, meaning "not known to skip the LLM," so `acquire.py`
    falls through to its own LLM-based path unchanged. For a match,
    returns every document belonging to that URL's work (edition +
    translations, commentary dropped) in one call -- a single Perseus
    `__cts__.xml` resolves a whole work's cluster of files at once, rather
    than needing one `sources.yaml` entry per individual file.
    """
    if _is_perseus_cts_url(url):
        return _resolve_perseus_work(url, model=model)
    return None


# ---------------------------------------------------------------------------
# Perseus Digital Library (CTS)
# ---------------------------------------------------------------------------

_CTS_NS = "{http://chs.harvard.edu/xmlns/cts}"
_XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"

_PERSEUS_CTS_URL_RE = re.compile(
    r"^https://raw\.githubusercontent\.com/PerseusDL/canonical-\w+Lit/[^/]+/data/.+/__cts__\.xml$"
)

# Block-level TEI content elements worth extracting text from -- a <div>/<lg>/<body> is a
# structural wrapper only, its own text comes from these descendants instead (and would
# otherwise be double-counted if also extracted at the wrapper level).
_BLOCK_CONTENT_TAGS = {"l", "p", "head", "ab", "item", "speaker"}
# Descendant subtrees to drop entirely while extracting running text -- editorial/critical
# apparatus (footnotes, textual-criticism deletions, image captions), not the work's own content.
_SKIP_DESCENDANT_TAGS = {"note", "milestone", "pb", "cb", "gap", "del", "figure"}

_AI_DRAFT_RE = re.compile(r"\bAI draft\b", re.IGNORECASE)
_AI_NAME_YEAR_RE = re.compile(r"\(([A-Za-z][\w.\- ]*?),\s*(\d{3,4})\)")
_YEAR_RE = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")

# Fallback free-text parsing of a __cts__.xml <ti:description>, used only when a document's own
# TEI header lacks the field entirely -- normally teiHeader's structured tags are used instead.
_EDITED_OR_TRANSLATED_BY_RE = re.compile(r"(?:edited|translated)\s+by\s+(.+)", re.IGNORECASE)
_NAME_UNTIL_PLACE_RE = re.compile(r"^(.*?),\s*[A-Z][\w.]*\s*:")
_ROLE_SUFFIX_RE = re.compile(r"\b(?:editor|translator)s?\b", re.IGNORECASE)
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])\.\s+")


def _is_perseus_cts_url(url: str) -> bool:
    return bool(_PERSEUS_CTS_URL_RE.match(url))


_UNDEFINED_ENTITY_RE = re.compile(rb"&(\w+;)")
# XML's own predefined entities -- never substitute these, even though they also appear in the
# stdlib's HTML5 table (substituting &amp; through this path would double-escape it).
_XML_PREDEFINED_ENTITIES = {b"lt;", b"gt;", b"amp;", b"apos;", b"quot;"}


def _parse_xml(xml_bytes: bytes) -> ElementTree.Element:
    """`ElementTree.fromstring`, tolerant of a real issue seen live in
    several older `canonical-latinLit` source files: a bare HTML named
    entity (`&dagger;`, `&mdash;`, `&lsquo;`, ...) that plain XML doesn't
    define, which otherwise makes `ElementTree.fromstring` raise
    `ParseError` on an otherwise well-formed document. Replaces
    any such entity -- by name, from the stdlib's full HTML5 entity table
    -- with its literal Unicode character before parsing.
    """

    def _replace(m: re.Match[bytes]) -> bytes:
        name = m.group(1)
        if name in _XML_PREDEFINED_ENTITIES:
            return m.group(0)
        char = html.entities.html5.get(name.decode("ascii", errors="replace"))
        return char.encode("utf-8") if char is not None else m.group(0)

    return ElementTree.fromstring(_UNDEFINED_ENTITY_RE.sub(_replace, xml_bytes))


@dataclass(frozen=True)
class _CtsEntry:
    role: str  # "edition" | "translation" | "commentary"
    urn: str
    lang: str
    label: str
    description: str


def _local_tag(elem: ElementTree.Element) -> str:
    return elem.tag.rsplit("}", 1)[-1]


def _tei_ns(root: ElementTree.Element) -> str:
    """Most Perseus TEI documents declare the modern TEI P5 namespace on
    `<TEI>`; a few older ones (seen live: `canonical-latinLit`'s Claudian
    translation, root `<TEI.2>`) are the legacy, unnamespaced TEI P3/P4
    DTD instead. Returns the namespace prefix to search this particular
    document with -- the real TEI P5 namespace for a modern document,
    `""` for a legacy one -- so every `_tei_*`/`_extract_tei_text` lookup
    below works against either without needing to know which one it got.
    """
    return root.tag.rsplit("}", 1)[0] + "}" if root.tag.startswith("{") else ""


def _cts_child_text(el: ElementTree.Element, tag: str) -> str:
    child = el.find(f"{_CTS_NS}{tag}")
    return child.text.strip() if child is not None and child.text else ""


# This project's lang_code is always ISO 639-3's "terminology" (T) code, never the older ISO
# 639-2 "bibliographic" (B) one where the two differ -- see corpus_files.py's module docstring
# for the standing rule. Perseus's own __cts__.xml isn't always consistent about which one it
# tags xml:lang with -- confirmed live: the same Thucydides work's German translations are
# tagged "ger" (B) for two entries and "deu" (T) for two others, despite all four being the same
# (Modern Standard) language. Normalized to the T code on the way in so this corpus never
# silently splits one language across two lang_codes.
_ISO_639_2B_TO_639_3 = {
    "alb": "sqi",
    "arm": "hye",
    "baq": "eus",
    "bur": "mya",
    "chi": "zho",
    "cze": "ces",
    "dut": "nld",
    "fre": "fra",
    "geo": "kat",
    "ger": "deu",
    "gre": "ell",
    "ice": "isl",
    "mac": "mkd",
    "mao": "mri",
    "may": "msa",
    "per": "fas",
    "rum": "ron",
    "slo": "slk",
    "tib": "bod",
    "wel": "cym",
}


def _normalize_lang_code(code: str) -> str:
    return _ISO_639_2B_TO_639_3.get(code, code)


def _parse_cts_work(xml_bytes: bytes) -> tuple[str, str, list[_CtsEntry]]:
    """Returns `(work_lang, title, entries)` from a work-level `__cts__.xml`."""
    root = _parse_xml(xml_bytes)
    work_lang = _normalize_lang_code(root.get(_XML_LANG, ""))
    titles = root.findall(f"{_CTS_NS}title")
    title = next((t.text.strip() for t in titles if t.get(_XML_LANG) == "eng" and t.text), "")
    if not title:
        title = next((t.text.strip() for t in titles if t.text), "")
    if not title:
        raise ValueError("no <ti:title> found in __cts__.xml")

    entries: list[_CtsEntry] = []
    for role in ("edition", "translation", "commentary"):
        for el in root.findall(f"{_CTS_NS}{role}"):
            urn = el.get("urn", "")
            if not urn:
                continue
            entries.append(
                _CtsEntry(
                    role=role,
                    urn=urn,
                    lang=_normalize_lang_code(el.get(_XML_LANG) or work_lang),
                    label=_cts_child_text(el, "label"),
                    description=_cts_child_text(el, "description"),
                )
            )
    return work_lang, title, entries


def _extract_tei_text(xml_bytes: bytes) -> str:
    root = _parse_xml(xml_bytes)
    ns = _tei_ns(root)
    body = root.find(f".//{ns}body")
    if body is None:
        raise ValueError("no <body> found in TEI document")
    lines: list[str] = []
    for elem in body.iter():
        if _local_tag(elem) in _BLOCK_CONTENT_TAGS:
            text = " ".join(_text_excluding_skipped(elem).split())
            if text:
                lines.append(text)
    return "\n".join(lines)


def _text_excluding_skipped(elem: ElementTree.Element) -> str:
    parts = [elem.text or ""]
    for child in elem:
        if _local_tag(child) not in _SKIP_DESCENDANT_TAGS:
            parts.append(_text_excluding_skipped(child))
        if child.tail:
            parts.append(child.tail)
    return "".join(parts)


def _first_book_number(root: ElementTree.Element) -> int | None:
    """The first numbered `book` division in a TEI document, or `None` if it has none."""
    for elem in root.iter():
        if _local_tag(elem).startswith("div") and "book" in (elem.get("type"), elem.get("subtype")):
            number = elem.get("n", "")
            if number.isdigit():
                return int(number)
    return None


def _tei_header_text(root: ElementTree.Element, path: str) -> str | None:
    el = root.find(path)
    return el.text.strip() if el is not None and el.text else None


def _tei_translator(root: ElementTree.Element) -> str | None:
    ns = _tei_ns(root)
    return _tei_header_text(root, f".//{ns}titleStmt/{ns}editor[@role='translator']")


def _tei_plain_editor(root: ElementTree.Element) -> str | None:
    """An editor who isn't a translator -- `role` absent (most documents) or
    explicitly `"editor"` (seen live: Perseus's own Beowulf glossary sets it
    redundantly), as opposed to `role="translator"` (`_tei_translator`'s job).
    """
    ns = _tei_ns(root)
    for el in root.findall(f".//{ns}titleStmt/{ns}editor"):
        if el.get("role") in (None, "editor") and el.text:
            return el.text.strip()
    return None


def _tei_author(root: ElementTree.Element) -> str | None:
    ns = _tei_ns(root)
    return _tei_header_text(root, f".//{ns}titleStmt/{ns}author")


def _tei_publication_year(root: ElementTree.Element) -> int | None:
    ns = _tei_ns(root)
    date_text = _tei_header_text(root, f".//{ns}sourceDesc/{ns}biblStruct/{ns}monogr/{ns}imprint/{ns}date")
    return _extract_year(date_text) if date_text else None


def _extract_year(text: str) -> int | None:
    matches = _YEAR_RE.findall(text)
    return int(matches[-1]) if matches else None


def _extract_role_name(description: str) -> str | None:
    """Fallback-only free-text parsing of a `__cts__.xml <ti:description>`
    for the translator/editor name, for the rare document whose own TEI
    header doesn't state one. Handles both description styles actually
    seen in Perseus's data: "edited/translated by <Name>, <City>: ..." and
    "<Name>, editor/translator. <City>: ...".
    """
    # Trailing whitespace/comma/semicolon only -- not "." -- since a trailing period is often
    # part of a legitimate abbreviation (e.g. "Greenough, J.B."), not a separator to discard.
    m = _EDITED_OR_TRANSLATED_BY_RE.search(description)
    if m:
        place_match = _NAME_UNTIL_PLACE_RE.search(m.group(1))
        name = place_match.group(1) if place_match else m.group(1)
        return name.strip(" ,;") or None

    for sentence in _SENTENCE_BOUNDARY_RE.split(description):
        role_match = _ROLE_SUFFIX_RE.search(sentence)
        if role_match:
            name = sentence[: role_match.start()]
            return name.strip(" ,;") or None
    return None


def _ai_draft_provenance(label: str, description: str) -> tuple[str, int | None] | None:
    """If this entry is explicitly labeled as AI-generated (so far: a
    Perseus `(AI draft)` marker), returns `(model_name, year)` so the AI's
    own identity is recorded as the translator -- never silently presented
    as a period-appropriate human translation.
    """
    combined = f"{label} {description}"
    if not _AI_DRAFT_RE.search(combined):
        return None
    name_year_match = _AI_NAME_YEAR_RE.search(label) or _AI_NAME_YEAR_RE.search(description)
    if name_year_match:
        return name_year_match.group(1).strip(), int(name_year_match.group(2))
    return "AI", _extract_year(combined)


_COMPOSITION_YEAR_ATTEMPTS = 3


def _composition_year(title: str, author: str, *, model: str | None) -> tuple[int, bool] | None:
    """The work's own historical composition year, `(year, is_bc)`, from
    the configured LLM's own classical-chronology knowledge. `None` means
    every attempt declined to give one -- treated as a genuinely disputed
    date (e.g. an oral-tradition epic with no scholarly-agreed century),
    and the caller skips this document rather than writing a fabricated
    one.

    Retries up to `_COMPOSITION_YEAR_ATTEMPTS` times, accepting the first
    confident answer -- caught live, this call is genuinely inconsistent
    on a borderline-but-actually-knowable case (Claudian's minor poems,
    a real author with a well-documented floruit but less individually-
    fixed dating than his major works, flipped between a specific year and
    "no confident answer" across identical back-to-back calls), while a
    truly disputed case (Beowulf) declined consistently across every
    retry. A wrong-but-confident answer isn't something retrying fixes or
    worsens either way (a well-attested case like the Aeneid answered
    identically every time tried); this only rescues the "got unlucky on
    this one call" case.

    An earlier version of this tried Wikidata's structured "inception"
    (P571) claim first, on the reasoning that a structured claim needs no
    LLM guessing. Dropped after it was caught live giving a confidently
    wrong answer for a well-documented case (100 BC for the Aeneid, vs.
    Virgil's actual, extremely well-attested ~19 BC -- the LLM got this one
    right): Wikidata's P571 is crowd-sourced, not curated by a classicist,
    so a wrong claim there can't be told apart from a correct one without
    an independent check anyway, which defeats the point of skipping the
    LLM for this field in the first place.
    """
    prompt = f"Title: {title}\nOriginal author: {author}"
    for attempt in range(1, _COMPOSITION_YEAR_ATTEMPTS + 1):
        result = call_llm_json(prompt, system=_YEAR_SYSTEM_PROMPT, model=model)
        if not isinstance(result, dict):
            raise ValueError(f"expected a JSON object from the composition-year LLM, got {type(result).__name__}")
        year = result.get("year")
        if year is not None:
            return int(year), bool(result.get("bc", False))
        _log.debug("composition-year attempt %d/%d for %r gave no year", attempt, _COMPOSITION_YEAR_ATTEMPTS, title)
    return None


# Measured over all 45 Perseus works that publish several files for one slot: alternate editions of
# the same text share at least 0.73 of the shorter one's phrases, separate parts at most 0.15.
_SAME_TEXT_MIN_OVERLAP = 0.4
_PHRASE_WORDS = 4
# Alternates this close in length are equally complete, so the one Perseus lists last wins.
_LENGTH_TIE_RATIO = 0.98


@dataclass(frozen=True)
class _ResolvedFile:
    document: ResolvedDocument
    first_book: int | None


def _phrases(text: str) -> set[tuple[str, ...]]:
    """Every run of `_PHRASE_WORDS` words, ignoring accents, case and i/j, u/v spelling."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    plain = "".join(c for c in decomposed if not unicodedata.combining(c)).replace("j", "i").replace("v", "u")
    words = re.findall(r"[^\W\d_]+", plain)
    return set(zip(*(words[i:] for i in range(_PHRASE_WORDS)), strict=False))


def _same_slot(a: ResolvedDocument, b: ResolvedDocument) -> bool:
    """Whether `acquire._find_overwrite_target` would write `a` and `b` to the same file."""
    if a.role != b.role or a.lang_code != b.lang_code:
        return False
    return a.role == "edition" or (a.year == b.year and authors_plausibly_match(a.author, b.author))


def _combine_slot(files: list[_ResolvedFile]) -> ResolvedDocument:
    """Reduces several files competing for one slot to the most complete text.

    Perseus publishes both alternate editions of a whole text and separate
    parts of it (Diodorus's Books 1-5, 11-17 and 18-20) as equal siblings,
    with no reliable tag to tell them apart -- one Livy file tags 142 books
    because it includes summaries of the lost ones. Shared phrasing does
    tell them apart, so this picks the set of non-overlapping files with
    the most text: every part of a split work, or one alternate edition.
    """
    if len(files) == 1:
        return files[0].document

    phrases = [_phrases(f.document.content) for f in files]
    overlapping = {
        (i, j)
        for i, j in itertools.combinations(range(len(files)), 2)
        if len(phrases[i] & phrases[j]) >= _SAME_TEXT_MIN_OVERLAP * min(len(phrases[i]), len(phrases[j]))
    }
    candidates = [
        chosen
        for size in range(1, len(files) + 1)
        for chosen in itertools.combinations(range(len(files)), size)
        if overlapping.isdisjoint(itertools.combinations(chosen, 2))
    ]
    lengths = {chosen: sum(len(files[i].document.content) for i in chosen) for chosen in candidates}
    longest = max(lengths.values())
    best = max((c for c in candidates if lengths[c] >= _LENGTH_TIE_RATIO * longest), key=lambda c: c[::-1])

    parts = [files[i] for i in best]
    last = parts[-1].document
    books = [p.first_book for p in parts if p.first_book is not None]
    if len(books) == len(parts):
        parts = [part for _, part in sorted(zip(books, parts, strict=True), key=lambda pair: pair[0])]
    _log.info(
        "%s (%s %s): using %s out of %s",
        last.title,
        last.lang_code,
        last.role,
        [p.document.origin_url.rsplit("/", 1)[-1] for p in parts],
        [f.document.origin_url.rsplit("/", 1)[-1] for f in files],
    )
    return last.model_copy(update={"content": "\n".join(p.document.content for p in parts)})


def _combine_files(files: list[_ResolvedFile]) -> list[ResolvedDocument]:
    slots: list[list[_ResolvedFile]] = []
    for file in files:
        slot = next((s for s in slots if _same_slot(s[0].document, file.document)), None)
        if slot is None:
            slots.append([file])
        else:
            slot.append(file)
    return [_combine_slot(slot) for slot in slots]


def _resolve_perseus_work(cts_url: str, *, model: str | None) -> list[ResolvedDocument]:
    response = httpx.get(cts_url, timeout=_HTTP_TIMEOUT_SECONDS, headers={"User-Agent": _USER_AGENT})
    response.raise_for_status()
    work_lang, title, entries = _parse_cts_work(response.content)
    base_url = cts_url.rsplit("/", 1)[0] + "/"

    files: list[_ResolvedFile] = []
    composition_year: tuple[int, bool] | None | Literal["unset"] = "unset"
    for entry in entries:
        if entry.role == "commentary":
            continue

        doc_filename = entry.urn.split(":")[-1] + ".xml"
        doc_url = base_url + doc_filename
        try:
            doc_response = httpx.get(doc_url, timeout=_HTTP_TIMEOUT_SECONDS, headers={"User-Agent": _USER_AGENT})
            doc_response.raise_for_status()
        except httpx.HTTPError as exc:
            _log.warning("skipping %s (%s %s): could not fetch %s: %s", title, entry.role, entry.urn, doc_url, exc)
            continue

        tei_root = _parse_xml(doc_response.content)
        content = _extract_tei_text(doc_response.content)
        header_author = _tei_author(tei_root)

        ai = _ai_draft_provenance(entry.label, entry.description)
        if ai is not None:
            author, year_val = ai
            is_bc = False
        elif entry.role == "edition" and entry.lang == work_lang:
            # The one case needing the real historical year -- an edition entry whose OWN
            # language matches the work's declared original language. An "edition" entry in a
            # DIFFERENT language (seen live: Beowulf's own glossary is tagged <ti:edition
            # xml:lang="eng">, even though the work's original language is "ang") is a modern
            # reference work with its own real print date already in its metadata, not an
            # ancient text needing historical dating -- falls through to the branch below instead.
            if composition_year == "unset":
                composition_year = _composition_year(title=title, author=header_author or "unknown", model=model)
            if composition_year is None:
                _log.warning("skipping %s edition (%s): the LLM gave no confident composition year", title, entry.urn)
                continue
            year_val, is_bc = composition_year
            author = header_author or "unknown"
        else:  # a translation, or an edition not in the work's own original language (e.g. a glossary)
            author = (
                _tei_translator(tei_root)
                or _tei_plain_editor(tei_root)
                or header_author
                or _extract_role_name(entry.description)
            ) or "unknown"
            year_val = _tei_publication_year(tei_root) or _extract_year(entry.description)
            is_bc = False

        if year_val is None:
            _log.warning("skipping %s (%s %s): no publication year could be determined", title, entry.role, entry.urn)
            continue

        document = ResolvedDocument(
            lang_code=entry.lang,
            year=-year_val if is_bc else year_val,
            title=title,
            author=author,
            original_author=header_author or "unknown",
            source="Perseus Digital Library",
            role=entry.role,  # type: ignore[arg-type]
            content=content,
            origin_url=doc_url,
        )
        files.append(_ResolvedFile(document=document, first_book=_first_book_number(tei_root)))
    return _combine_files(files)


def discover_perseus_cts_urls(repo: str, *, branch: str = "master") -> list[str]:
    """Every work-level `__cts__.xml` URL in a PerseusDL canonical-*Lit repo
    (e.g. `"PerseusDL/canonical-latinLit"`) -- one GitHub API call (its git
    tree, recursive) instead of hand-listing hundreds of `sources.yaml`
    entries one by one. A work-level file sits two directories below
    `data/` (`data/<author>/<work>/__cts__.xml`); the author-level one
    directly under it (`data/<author>/__cts__.xml`, author group metadata,
    not a work) is excluded by requiring that extra path segment.
    """
    response = httpx.get(
        f"https://api.github.com/repos/{repo}/git/trees/{branch}",
        params={"recursive": "1"},
        timeout=_HTTP_TIMEOUT_SECONDS,
        headers={"User-Agent": _USER_AGENT},
    )
    response.raise_for_status()
    tree = response.json()
    if tree.get("truncated"):
        raise ValueError(f"{repo}'s git tree was truncated by the GitHub API -- can't enumerate every work from it")
    urls = []
    for item in tree.get("tree", []):
        path = item["path"]
        if (
            item["type"] == "blob"
            and path.startswith("data/")
            and path.endswith("/__cts__.xml")
            and path.count("/") == 3
        ):
            urls.append(f"https://raw.githubusercontent.com/{repo}/{branch}/{path}")
    return urls


# ---------------------------------------------------------------------------
# Perseus citation sections (spec §14's data plan) -- no LLM anywhere below
# ---------------------------------------------------------------------------

Citation = tuple[str, ...]

# A citable division: TEI P5 `<div type="textpart" n="...">`, or the legacy P3/P4 `<div1>`-`<div7>`.
_LEGACY_DIV_RE = re.compile(r"^div[1-7]$")
# P5 documents wrap the whole text in a `<div type="edition|translation" n="urn:...">`, whose
# `n` is the document's own URN and so never matches between an edition and its translation.
_WRAPPER_DIV_TYPES = {"edition", "translation", "commentary"}
# Headings ("BOOK I", "CHAPTER IV") are usually a translator's or editor's addition with no
# counterpart on the other side, so they're dropped from section text.
_SECTION_SKIP_TAGS = _SKIP_DESCENDANT_TAGS | {"head"}


@dataclass(frozen=True)
class TeiDocument:
    """One edition or translation of a Perseus work, fetched and parsed.

    `author` is the header author for an edition and the translator (or
    plain editor) for a translation. `year` is a translation's publication
    year from its TEI header or CTS description; it is `None` for an
    edition, whose composition year this module only gets from an LLM
    (`_composition_year`), which the section path deliberately avoids.
    """

    role: Role
    urn: str
    lang: str
    url: str
    author: str | None
    year: int | None
    root: ElementTree.Element


@dataclass(frozen=True)
class PerseusWork:
    work_lang: str
    title: str
    original_author: str | None
    documents: list[TeiDocument]


def fetch_perseus_work(cts_url: str, *, translation_langs: set[str] | None = None) -> PerseusWork:
    """Fetches a Perseus work's `__cts__.xml` and every edition and
    translation it lists (commentaries and AI drafts are skipped, a document
    that can't be fetched is logged and skipped), without any LLM call.
    With `translation_langs`, only editions in the work's own language and
    translations into those languages are downloaded; if the work has no
    such translation, nothing but the `__cts__.xml` is.
    """
    response = httpx.get(cts_url, timeout=_HTTP_TIMEOUT_SECONDS, headers={"User-Agent": _USER_AGENT})
    response.raise_for_status()
    work_lang, title, entries = _parse_cts_work(response.content)
    base_url = cts_url.rsplit("/", 1)[0] + "/"
    documents: list[TeiDocument] = []
    original_author: str | None = None
    if translation_langs is not None:
        entries = [e for e in entries if e.lang == work_lang or (e.role != "edition" and e.lang in translation_langs)]
        if not any(e.role == "translation" for e in entries):
            entries = []
    for entry in entries:
        if entry.role == "commentary":
            continue
        if _ai_draft_provenance(entry.label, entry.description) is not None:
            _log.info("skipping AI-draft %s %s of %s", entry.role, entry.urn, title)
            continue
        doc_url = base_url + entry.urn.split(":")[-1] + ".xml"
        try:
            doc_response = httpx.get(doc_url, timeout=_HTTP_TIMEOUT_SECONDS, headers={"User-Agent": _USER_AGENT})
            doc_response.raise_for_status()
        except httpx.HTTPError as exc:
            _log.warning("skipping %s (%s %s): could not fetch %s: %s", title, entry.role, entry.urn, doc_url, exc)
            continue
        root = _parse_xml(doc_response.content)
        header_author = _tei_author(root)
        original_author = original_author or header_author
        if entry.role == "edition" and entry.lang == work_lang:
            author, year = header_author, None
        else:
            author = _tei_translator(root) or _tei_plain_editor(root) or _extract_role_name(entry.description)
            year = _tei_publication_year(root) or _extract_year(entry.description)
        role: Role = "edition" if entry.role == "edition" else "translation"
        documents.append(
            TeiDocument(role=role, urn=entry.urn, lang=entry.lang, url=doc_url, author=author, year=year, root=root)
        )
    return PerseusWork(work_lang=work_lang, title=title, original_author=original_author, documents=documents)


def _citable_n(elem: ElementTree.Element) -> str | None:
    tag = _local_tag(elem)
    if tag != "div" and not _LEGACY_DIV_RE.match(tag):
        return None
    if elem.get("type") in _WRAPPER_DIV_TYPES:
        return None
    n = (elem.get("n") or "").strip()
    if not n or n.startswith("urn:"):
        return None
    return n


def tei_citation_sections(
    root: ElementTree.Element, *, milestone_units: tuple[str, ...] = ("section",)
) -> dict[Citation, str]:
    """A TEI document's text keyed by citation path, in document order:
    `("1", "2", "3")` for book 1, chapter 2, section 3. Text directly in a
    division (not in a citable child) goes to that division's own path; a
    `<milestone unit="..." n="...">` of one of `milestone_units` (compared
    case-insensitively) inside a division starts a deeper key. Verse is
    usually cited by line, which originals and translations don't share,
    but Perseus marks both with the same `card` milestones, so
    `milestone_units=("card",)` pairs verse. Notes, headings and other
    apparatus are dropped. Raises `ValueError` if the document has no
    `<body>`.
    """
    body = root.find(f".//{_tei_ns(root)}body")
    if body is None:
        raise ValueError("no <body> found in TEI document")
    parts: dict[Citation, list[str]] = {}

    def add(key: Citation, text: str | None) -> None:
        if text:
            parts.setdefault(key, []).append(text)

    def walk(elem: ElementTree.Element, path: Citation, milestone: list[str]) -> None:
        def key() -> Citation:
            return (*path, milestone[0]) if milestone else path

        add(key(), elem.text)
        for child in elem:
            n = _citable_n(child)
            tag = _local_tag(child)
            if n is not None:
                walk(child, (*path, n), [])
            elif tag == "milestone":
                if (child.get("unit") or "").lower() in milestone_units and child.get("n"):
                    milestone[:] = [str(child.get("n")).strip()]
            elif tag not in _SECTION_SKIP_TAGS:
                walk(child, path, milestone)
                if tag in _BLOCK_CONTENT_TAGS:
                    add(key(), " ")
            add(key(), child.tail)

    walk(body, (), [])
    sections = {key: " ".join("".join(texts).split()) for key, texts in parts.items()}
    return {key: text for key, text in sections.items() if text}
