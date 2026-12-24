#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Long-context Needle-in-a-Haystack retrieval and cold-prefill throughput benchmark.

Measures long-context retrieval accuracy, answer-token logprob confidence, and cold
prefill speed (TTFT and tok/s) against a live Flare OpenAI-compatible HTTP server
using full-length public-domain books from the PG-19 test split (`emozilla/pg19-test`).

Design goals:
- Real book haystacks (zero synthetic filler, zero within-prompt text repetition),
  including standalone works exceeding 500k and 768k tokens.
- Exact server-tokenizer length calibration via `POST /v1/messages/count_tokens` and
  SHA-256 prompt manifests for byte-identical paired A/B comparisons across model cores.
- Four retrieval tasks covering baseline passkeys (`s_niah`), 16-distractor multi-key
  discrimination (`mk_niah`), 4-needle multi-value aggregation (`mv_niah`), and
  low-salience literary prose (`prose_niah`).
- Both single-stream serial execution (C1, measuring uncontended TTFT and single-request
  cold prefill tok/s) and concurrent Wide DP-EP waves (measuring aggregate fleet cold
  prefill tok/s and exercising EP-dispatched prefill paths).
- Zero third-party dependencies (Python 3.10+ standard library only).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import dataclasses
import hashlib
import http.client
import json
import math
import os
import random
import re
import statistics
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

# Pinned public-domain books from HuggingFace `emozilla/pg19-test` (test split).
# Sorted descending by length: indices 61 (~1.0M tok) and 21 (~580k tok) are single
# standalone works exceeding 500k tokens; all 16 total ~20.0M chars (~4.9M tokens).
PG19_TEST_BOOKS: tuple[dict[str, Any], ...] = (
    {
        "row_idx": 61,
        "title": "A System of Practical Medicine By American Authors Vol. II by Various",
        "publication_date": 1885,
        "chars": 4489294,
        "sha256": "61f19bfac18c1279439f9a576bb837363c69202829a2d8ef019fd30f2ecec0ca",
    },
    {
        "row_idx": 21,
        "title": "Carmen Ariza by Charles Francis Stocking",
        "publication_date": 1916,
        "chars": 2452950,
        "sha256": "3096d54291b6afabab5a72e5eff167508410fcee824fda45085d0060beb785e2",
    },
    {
        "row_idx": 80,
        "title": "A History of Architecture in all Countries Volume 1 3rd ed.",
        "publication_date": 1893,
        "chars": 1417182,
        "sha256": "25f8f094d9c6a9c71e154c4818e32409c3996f4b0c87d68b542d5ff98ba41c8a",
    },
    {
        "row_idx": 37,
        "title": "The Ragged Trousered Philanthropists by Robert Tressell",
        "publication_date": 1914,
        "chars": 1406800,
        "sha256": "51978ae38dd137023fb6bf13b6400dcf2bf02ab5556a23e811eeb61cb720e4ba",
    },
    {
        "row_idx": 91,
        "title": "Old Mortality Complete by Sir Walter Scott",
        "publication_date": 1816,
        "chars": 1045526,
        "sha256": "0518b3d3c92d6bdc71d47bac817743bbf7bf56f4760929ee0e9da64e6417bfa6",
    },
    {
        "row_idx": 93,
        "title": "The Fair Maid of Perth by Sir Walter Scott",
        "publication_date": 1828,
        "chars": 1029704,
        "sha256": "cee7d1120667e02595743213b42f79f98c907e879caa8d71ca4aa33234710288",
    },
    {
        "row_idx": 92,
        "title": "Coningsby by Benjamin Disraeli",
        "publication_date": 1844,
        "chars": 938231,
        "sha256": "a51c950fa12b46c034029afb43103b7926cb2e411fdc1b8b2f3f7b39cbaa1d70",
    },
    {
        "row_idx": 76,
        "title": "The Crisis Complete by Winston Churchill",
        "publication_date": 1901,
        "chars": 936784,
        "sha256": "76430f8f313927b76eccaa07ba58e653fade86004add7394576b586146fe08a6",
    },
    {
        "row_idx": 23,
        "title": "The Stones of Venice Volume I (of 3) by John Ruskin",
        "publication_date": 1851,
        "chars": 901056,
        "sha256": "96b4a09053a9a4df29ca58c42d398553276bbf5820607e7ade88271a2d547077",
    },
    {
        "row_idx": 44,
        "title": "The Life Of Thomas Paine Vol. II. (of II) by Moncure Daniel Conway",
        "publication_date": 1793,
        "chars": 877064,
        "sha256": "ef4098601368685ffc0c4a198a3213a279d140f04263aa8e34ad05430d092b23",
    },
    {
        "row_idx": 56,
        "title": "The Civil War Through the Camera by Henry William Elson",
        "publication_date": 1912,
        "chars": 866976,
        "sha256": "0c8ab2823dd746ce01095d16ae3469400fc6b1d79f107d72e188c1b278eceed6",
    },
    {
        "row_idx": 90,
        "title": "Nature's Serial Story by E. P. Roe",
        "publication_date": 1884,
        "chars": 856107,
        "sha256": "fd137e16db8203c936f5a0846e965fd21ae697217e8888e227edabb9cb34a19a",
    },
    {
        "row_idx": 55,
        "title": "The Diary of John Evelyn Volume II (of 2) by John Evelyn",
        "publication_date": 1901,
        "chars": 829453,
        "sha256": "54ad637c07ea3c64261c63d704425f1405c073fe0de125a5a7e3d02e37edb29e",
    },
    {
        "row_idx": 18,
        "title": "Jennie Gerhardt by Theodore Dreiser",
        "publication_date": 1911,
        "chars": 721857,
        "sha256": "8efc3c261f1df059c79cb6ce041cc2c84288de652ad8d6d2914c8e598a1da624",
    },
    {
        "row_idx": 79,
        "title": "The Lawton Girl by Harold Frederic",
        "publication_date": 1890,
        "chars": 638997,
        "sha256": "101b3ce72407e1480549fa221a2b38dccc01d35ac1afde5f7fa1565dca12011f",
    },
    {
        "row_idx": 49,
        "title": "The Leavenworth Case by Anna Katharine Green",
        "publication_date": 1878,
        "chars": 610921,
        "sha256": "2f22199045a05c62731ecb92eab417e54bd92d1b0d7d0d0c68ed27e4c8bd7467",
    },
)

# All 960 adjective+noun pairs below were verified to have 0 occurrences across all
# 20,018,902 characters of PG19_TEST_BOOKS.
_KEY_ADJECTIVES: tuple[str, ...] = (
    "cobalt", "vermilion", "saffron", "obsidian", "celadon", "indigo", "ochre", "malachite",
    "cinnabar", "alabaster", "beryl", "cerulean", "garnet", "jasper", "lapis", "onyx",
    "peridot", "topaz", "umber", "viridian", "zircon", "amethyst", "bismuth", "carbuncle",
    "feldspar", "hematite", "pewter", "pyrite", "quartzite", "rhodonite", "tourmaline", "azurite",
)
_KEY_NOUNS: tuple[str, ...] = (
    "sextant", "astrolabe", "chronometer", "barograph", "planisphere", "theodolite",
    "anemometer", "heliograph", "hygrometer", "orrery", "pyrometer", "spherometer",
    "actinometer", "bolometer", "calorimeter", "clinometer", "galvanometer", "goniometer",
    "interferometer", "magnetometer", "nephelometer", "photometer", "polarimeter", "refractometer",
    "seismograph", "spectroscope", "tachometer", "variometer", "viscometer", "wavemeter",
)

# Verified 0 occurrences across all 16 PG19_TEST_BOOKS.
_PROSE_SURNAMES: tuple[str, ...] = (
    "Halverston", "Tarrant", "Vellacott", "Kestrelson", "Calthorpe", "Darnell",
    "Fennimore", "Hargreaves", "Iddesleigh", "Jephson", "Kilgour", "Loxley",
    "Netherby", "Oxenham", "Pendragon", "Quainton", "Ravenscroft", "Satterthwaite",
    "Thornicroft", "Umfreville", "Wetherby", "Zouch", "Chatteris", "Elphinstone",
    "Fairfaxon", "Glaston", "Havering",
)
_PROSE_GIVEN_NAMES: tuple[str, ...] = (
    "Aldous", "Mirella", "Corwin", "Seraphina", "Isolde", "Barnaby", "Lavinia",
    "Rosamund", "Cedric", "Alaric", "Theodosia", "Eulalia", "Balthazar", "Cordelia",
    "Evander", "Octavia", "Rowena", "Silvanus", "Drusilla",
)
_PROSE_OBJECTS: tuple[str, ...] = (
    "brass astrolabe case", "mahogany dispatch casket", "ebony sextant box",
    "ivory cipher ledger", "walnut chronometer chest", "pewter survey tube",
    "lacquered compass satchel", "gilded chart portfolio", "copper barometer cylinder",
    "silvered spyglass sheath", "vellum tide almanac", "rosewood caliper case",
    "shagreen deed pouch", "tortoiseshell seal box", "cedarwood meridian folio",
    "bronze plumbline reel", "boxwood divider tray", "camphor logbook trunk",
)
_PROSE_PORTS: tuple[str, ...] = (
    "Antwerp", "Rotterdam", "Ostend", "Hamburg", "Lisbon", "Valparaiso",
    "Bremen", "Trieste", "Halifax", "Gothenburg", "Oporto", "Marseilles",
)
_PROSE_SEASONS: tuple[str, ...] = (
    "winter solstice", "autumn equinox", "vernal equinox", "midsummer tide",
    "Michaelmas term", "Candlemas eve", "Martinmas fair", "Lady Day",
)
# (full_location_phrase, required_anchor_substrings) — every full location phrase and
# every second anchor has 0 occurrences across all 16 PG19_TEST_BOOKS; grading requires
# all anchors in the pair to match, preventing false positives from common first words.
_PROSE_LOCATIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("behind the wainscot of the west conservatory", ("wainscot", "west conservatory")),
    ("beneath the flagstones of the north orangery", ("flagstones", "north orangery")),
    ("inside the lintel of the eastern belfry", ("lintel", "eastern belfry")),
    ("under the hearthstone of the octagonal study", ("hearthstone", "octagonal study")),
    ("within the alcove of the sunken buttery", ("alcove", "sunken buttery")),
    ("beside the cistern in the vaulted muniment room", ("cistern", "muniment room")),
    ("atop the cornice of the cedarwood scriptorium", ("cornice", "scriptorium")),
    ("below the sill of the south belvedere", ("sill", "south belvedere")),
    ("behind the tapestry in the upper solarium", ("tapestry", "upper solarium")),
    ("under the floorboards of the dry dockhouse", ("floorboards", "dockhouse")),
    ("inside the flue of the abandoned maltings", ("flue", "maltings")),
    ("beneath the transom of the river boatyard", ("transom", "boatyard")),
    ("within the cupola of the hillside observatory", ("cupola", "hillside observatory")),
    ("behind the mullion of the cloister vestry", ("mullion", "cloister vestry")),
    ("under the plinth of the sundial terrace", ("plinth", "sundial terrace")),
    ("inside the niche of the limestone dovecote", ("niche", "dovecote")),
    ("beneath the eaves of the northern granary", ("eaves", "northern granary")),
    ("within the vault of the harbour customhouse", ("vault", "harbour customhouse")),
    ("behind the shutter of the apothecary garret", ("shutter", "apothecary garret")),
    ("under the bench of the botanical glasshouse", ("bench", "botanical glasshouse")),
    ("inside the chest in the bellringer loft", ("chest", "bellringer loft")),
    ("beneath the arch of the stone viaduct", ("arch", "stone viaduct")),
    ("within the locker of the customs cutter", ("locker", "customs cutter")),
    ("behind the paneling of the mapmakers parlor", ("paneling", "mapmakers parlor")),
)

TASKS: tuple[str, ...] = ("s_niah", "mk_niah", "mv_niah", "prose_niah")
DEFAULT_MK_DISTRACTORS = 16
DEFAULT_MV_VALUES = 4
DEFAULT_MV_DISTRACTOR_KEYS = 4
DEFAULT_MV_DISTRACTORS_PER_KEY = 2


@dataclasses.dataclass(frozen=True)
class CorpusBook:
    book_id: str
    title: str
    text: str
    sha256: str


@dataclasses.dataclass(frozen=True)
class NeedlePlacement:
    depth: float
    text: str
    is_target: bool
    key: str
    value: str


@dataclasses.dataclass
class CaseSpec:
    case_id: str
    phase: str
    mode: str  # "c1_narrow" | "wide_dp_ep" | "c1_thinking"
    task: str  # "s_niah" | "mk_niah" | "mv_niah" | "prose_niah"
    target_tokens: int
    concurrency: int
    reasoning_effort: str  # "none" | "low" | ...
    max_tokens: int
    primary_depth: float
    book_indices: list[int]
    start_char: int
    haystack_chars: int
    single_book: bool
    corpus_wrapped: bool
    source_titles: list[str]
    placements: list[dict[str, Any]]
    question: str
    expected: dict[str, Any]
    calibrated_tokens: int = 0
    calibration_method: str = "uncalibrated"
    prompt_sha256: str = ""


def default_corpus_cache_dir() -> Path:
    scratch = Path("/cache/scratch/work")
    if scratch.is_dir() and os.access(scratch, os.W_OK):
        return scratch / "niah-pg19-cache"
    return Path.home() / ".cache" / "flare-niah-pg19"


def _fetch_json_with_retry(url: str, *, timeout: float = 45.0, attempts: int = 5) -> dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(attempts):
        req = urllib.request.Request(url, headers={"User-Agent": "flare-niah-bench/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (OSError, urllib.error.URLError, http.client.HTTPException, json.JSONDecodeError) as exc:
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(min(20.0, 1.5 * (2**attempt)))
    raise RuntimeError(f"Failed fetching {url} after {attempts} attempts: {last_exc}") from last_exc


def load_corpus(
    *,
    corpus_cache: Path | None = None,
    corpus_file: Path | None = None,
    corpus_dir: Path | None = None,
    num_books: int | None = None,
) -> list[CorpusBook]:
    """Load real book text from local path(s) or pinned PG-19 test split on HuggingFace."""
    if corpus_file is not None:
        text = corpus_file.read_text(encoding="utf-8")
        if len(text) < 1000:
            raise ValueError(f"Corpus file {corpus_file} is too short ({len(text)} chars)")
        return [
            CorpusBook(
                book_id=corpus_file.stem,
                title=corpus_file.name,
                text=text,
                sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            )
        ]

    if corpus_dir is not None:
        paths = sorted(p for p in corpus_dir.iterdir() if p.is_file() and p.suffix in {".txt", ".md"})
        if not paths:
            raise ValueError(f"No .txt/.md files found in --corpus-dir {corpus_dir}")
        books: list[CorpusBook] = []
        for p in paths:
            text = p.read_text(encoding="utf-8")
            if len(text) >= 1000:
                books.append(
                    CorpusBook(
                        book_id=p.stem,
                        title=p.name,
                        text=text,
                        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    )
                )
        if not books:
            raise ValueError(f"No usable (>=1000 char) text files in {corpus_dir}")
        books.sort(key=lambda b: len(b.text), reverse=True)
        return books

    cache = corpus_cache or default_corpus_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    selected = PG19_TEST_BOOKS[:num_books] if num_books is not None else PG19_TEST_BOOKS
    books = []
    for meta in selected:
        idx = int(meta["row_idx"])
        expected_sha = str(meta["sha256"])
        cached_path = cache / f"pg19_test_{idx:03d}.txt"
        text: str | None = None
        if cached_path.is_file():
            candidate = cached_path.read_text(encoding="utf-8")
            got_sha = hashlib.sha256(candidate.encode("utf-8")).hexdigest()
            if got_sha == expected_sha:
                text = candidate
        if text is None:
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset=emozilla/pg19-test&config=default&split=test&offset={idx}&length=1"
            )
            payload = _fetch_json_with_retry(url)
            rows = payload.get("rows") or []
            if not rows:
                raise RuntimeError(f"Empty HuggingFace datasets-server response for PG19 row {idx}")
            text = str(rows[0]["row"]["text"])
            got_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if got_sha != expected_sha:
                raise RuntimeError(
                    f"SHA-256 mismatch for PG19 test row {idx} ({meta['title']}): "
                    f"expected {expected_sha}, got {got_sha}"
                )
            tmp_path = cached_path.with_suffix(".txt.tmp")
            tmp_path.write_text(text, encoding="utf-8")
            os.replace(tmp_path, cached_path)
        books.append(
            CorpusBook(
                book_id=f"pg19_test_{idx:03d}",
                title=str(meta["title"]),
                text=text,
                sha256=expected_sha,
            )
        )
    return books


def _snap_boundary(text: str, pos: int, *, forward: bool = True, window: int = 4096) -> int:
    """Snap a character offset to a clean paragraph or sentence boundary."""
    n = len(text)
    pos = max(0, min(n, pos))
    if pos == 0 or pos == n:
        return pos
    if forward:
        end = min(n, pos + window)
        p = text.find("\n\n", pos, end)
        if p != -1:
            return p + 2
        p = text.find("\n", pos, end)
        if p != -1:
            return p + 1
        p = text.find(". ", pos, end)
        if p != -1:
            return p + 2
        p = text.find(" ", pos, end)
        return (p + 1) if p != -1 else pos
    start = max(0, pos - window)
    p = text.rfind("\n\n", start, pos)
    if p != -1:
        return p + 2
    p = text.rfind("\n", start, pos)
    if p != -1:
        return p + 1
    p = text.rfind(". ", start, pos)
    if p != -1:
        return p + 2
    p = text.rfind(" ", start, pos)
    return (p + 1) if p != -1 else pos


def build_haystack_slice(
    books: list[CorpusBook],
    book_indices: list[int],
    start_char: int,
    target_chars: int,
) -> tuple[str, bool, bool, list[str]]:
    """Extract a clean, paragraph-aligned real-book slice of ~`target_chars` characters.

    Never repeats text unless the entire supplied corpus is smaller than `target_chars`.
    Returns `(haystack_text, single_book, corpus_wrapped, used_titles)`.
    """
    if target_chars <= 0:
        raise ValueError("target_chars must be positive")
    parts: list[str] = []
    used_titles: list[str] = []
    accumulated = 0
    wrapped = False
    order = list(book_indices)
    if not order:
        order = list(range(len(books)))

    pass_num = 0
    while accumulated < target_chars:
        if pass_num > 0:
            wrapped = True
        for i, bidx in enumerate(order):
            book = books[bidx % len(books)]
            text = book.text
            if pass_num == 0 and i == 0:
                raw_start = start_char % max(1, len(text) - min(len(text) // 4, 8192))
                s = _snap_boundary(text, raw_start, forward=True)
            else:
                s = 0
            header = ""
            if parts:
                header = f"\n\n=== {book.title} ===\n\n"
            remaining = target_chars - accumulated - len(header)
            if remaining <= 0:
                break
            avail = len(text) - s
            if avail <= 0:
                continue
            if avail >= remaining:
                e = _snap_boundary(text, s + remaining, forward=True)
                chunk = text[s:e]
                if header:
                    parts.append(header)
                parts.append(chunk)
                if book.title not in used_titles:
                    used_titles.append(book.title)
                accumulated += len(header) + len(chunk)
                break
            chunk = text[s:]
            if header:
                parts.append(header)
            parts.append(chunk)
            if book.title not in used_titles:
                used_titles.append(book.title)
            accumulated += len(header) + len(chunk)
        pass_num += 1
        if accumulated == 0:
            raise RuntimeError("Unable to extract non-empty haystack from corpus")

    haystack = "".join(parts)
    single_book = (len(used_titles) == 1) and not wrapped
    return haystack, single_book, wrapped, used_titles


def render_prompt(
    *,
    case_id: str,
    source_titles: list[str],
    haystack: str,
    placements: list[dict[str, Any]],
    question: str,
) -> str:
    """Insert needle(s) at clean paragraph boundaries and assemble final user prompt."""
    ordered = sorted(placements, key=lambda p: float(p["depth"]))
    n = len(haystack)
    out_parts: list[str] = []
    source_summary = source_titles[0] if len(source_titles) == 1 else f"{source_titles[0]} (+{len(source_titles) - 1} works)"
    # Unique per-case preamble guarantees zero accidental prefix-cache sharing across cases.
    out_parts.append(
        f"Document Reference: {case_id} | Source: {source_summary}\n"
        "Read the following document carefully and answer the question at the end.\n\n"
        "--- BEGIN DOCUMENT ---\n"
    )
    cursor = 0
    for pl in ordered:
        depth = max(0.01, min(0.99, float(pl["depth"])))
        raw_pos = round(depth * n)
        insert_pos = _snap_boundary(haystack, raw_pos, forward=True)
        insert_pos = min(max(insert_pos, cursor), n)
        out_parts.append(haystack[cursor:insert_pos])
        out_parts.append("\n\n" + str(pl["text"]) + "\n\n")
        cursor = insert_pos
    out_parts.append(haystack[cursor:])
    out_parts.append("\n--- END DOCUMENT ---\n\nQuestion:\n" + question + "\n")
    return "".join(out_parts)


def _unique_key_pool(rng: random.Random, count: int) -> list[str]:
    pairs = [f"{a} {n}" for a in _KEY_ADJECTIVES for n in _KEY_NOUNS]
    rng.shuffle(pairs)
    return pairs[:count]


def _make_digit_code(rng: random.Random, digits: int, used: set[str]) -> str:
    lo = 10 ** (digits - 1)
    hi = (10**digits) - 1
    while True:
        code = str(rng.randint(lo, hi))
        if code not in used:
            used.add(code)
            return code


def build_task_payload(
    *,
    task: str,
    primary_depth: float,
    rng: random.Random,
    prose_index: int,
) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
    """Create deterministic needle placements, question, and ground-truth grading spec."""
    used_codes: set[str] = set()

    if task == "s_niah":
        key = _unique_key_pool(rng, 1)[0]
        entity = f"{key.title()} Archive"
        tag = f"REF-{rng.randint(1000, 9999)}"
        p1 = _make_digit_code(rng, 4, used_codes)
        p2 = _make_digit_code(rng, 4, used_codes)
        code = f"{p1}-{p2}"
        needle = f"[Archival Ledger Entry {tag}] The verification code registered to the {entity} is {code}."
        placements = [
            {"depth": round(primary_depth, 4), "text": needle, "is_target": True, "key": entity, "value": code}
        ]
        question = (
            f"What is the exact verification code registered to the {entity} in the document above? "
            "Reply with the code only, with no explanation."
        )
        expected = {"task": "s_niah", "target": code, "entity": entity}
        return placements, question, expected

    if task == "mk_niah":
        n_distractors = DEFAULT_MK_DISTRACTORS
        keys = _unique_key_pool(rng, n_distractors + 1)
        target_key = keys[0]
        distractor_keys = keys[1:]
        target_code = _make_digit_code(rng, 7, used_codes)
        distractor_codes: list[str] = []

        # Distribute distractors uniformly across [0.03, 0.97], nudging away from target depth.
        placements = [
            {
                "depth": round(primary_depth, 4),
                "text": (
                    "For the archival inventory ledger, the serial code registered to the "
                    f"{target_key} is {target_code}."
                ),
                "is_target": True,
                "key": target_key,
                "value": target_code,
            }
        ]
        for idx, dkey in enumerate(distractor_keys):
            dcode = _make_digit_code(rng, 7, used_codes)
            distractor_codes.append(dcode)
            raw_d = 0.03 + 0.94 * ((idx + 0.5) / n_distractors)
            if abs(raw_d - primary_depth) < 0.025:
                raw_d = min(0.98, primary_depth + 0.03) if primary_depth < 0.90 else max(0.02, primary_depth - 0.03)
            placements.append(
                {
                    "depth": round(raw_d, 4),
                    "text": (
                        "For the archival inventory ledger, the serial code registered to the "
                        f"{dkey} is {dcode}."
                    ),
                    "is_target": False,
                    "key": dkey,
                    "value": dcode,
                }
            )
        question = (
            "Multiple archival inventory ledger entries appear in the document above. "
            f"What is the exact 7-digit serial code registered specifically to the {target_key}? "
            "Reply with the 7-digit number only, with no explanation."
        )
        expected = {
            "task": "mk_niah",
            "target": target_code,
            "target_key": target_key,
            "distractor_codes": distractor_codes,
        }
        return placements, question, expected

    if task == "mv_niah":
        n_vals = DEFAULT_MV_VALUES
        n_dkeys = DEFAULT_MV_DISTRACTOR_KEYS
        keys = _unique_key_pool(rng, n_dkeys + 1)
        target_key = keys[0]
        distractor_keys = keys[1:]
        base_depths = [0.10, 0.35, 0.65, 0.90]
        target_depths = [round(max(0.04, min(0.96, d + rng.uniform(-0.03, 0.03))), 4) for d in base_depths]
        target_codes = [_make_digit_code(rng, 6, used_codes) for _ in range(n_vals)]
        placements = []
        for d, code in zip(target_depths, target_codes):
            placements.append(
                {
                    "depth": d,
                    "text": f"Archive dispatch note: one authorized pass number for the {target_key} is {code}.",
                    "is_target": True,
                    "key": target_key,
                    "value": code,
                }
            )
        distractor_codes: list[str] = []
        total_d = n_dkeys * DEFAULT_MV_DISTRACTORS_PER_KEY
        d_idx = 0
        for dkey in distractor_keys:
            for _ in range(DEFAULT_MV_DISTRACTORS_PER_KEY):
                dcode = _make_digit_code(rng, 6, used_codes)
                distractor_codes.append(dcode)
                d_pos = 0.06 + 0.88 * ((d_idx + 0.5) / total_d)
                for td in target_depths:
                    if abs(d_pos - td) < 0.025:
                        d_pos = min(0.97, td + 0.03) if td < 0.90 else max(0.03, td - 0.03)
                placements.append(
                    {
                        "depth": round(d_pos, 4),
                        "text": f"Archive dispatch note: one authorized pass number for the {dkey} is {dcode}.",
                        "is_target": False,
                        "key": dkey,
                        "value": dcode,
                    }
                )
                d_idx += 1
        question = (
            f"In the document above, four authorized pass numbers are recorded for the {target_key} "
            "(alongside notes for other items). List all four 6-digit pass numbers for the "
            f"{target_key} in order of appearance, separated by commas, with no explanation."
        )
        expected = {
            "task": "mv_niah",
            "targets": target_codes,
            "target_depths": target_depths,
            "target_key": target_key,
            "distractor_codes": distractor_codes,
        }
        return placements, question, expected

    if task == "prose_niah":
        # Rotate cleanly across surnames, given names, objects, and locations so every case
        # has a unique, low-salience literary prose needle matching 19th-century book register.
        g1 = _PROSE_GIVEN_NAMES[prose_index % len(_PROSE_GIVEN_NAMES)]
        s1 = _PROSE_SURNAMES[prose_index % len(_PROSE_SURNAMES)]
        g2 = _PROSE_GIVEN_NAMES[(prose_index + 7) % len(_PROSE_GIVEN_NAMES)]
        s2 = _PROSE_SURNAMES[(prose_index + 11) % len(_PROSE_SURNAMES)]
        obj = _PROSE_OBJECTS[prose_index % len(_PROSE_OBJECTS)]
        port = _PROSE_PORTS[prose_index % len(_PROSE_PORTS)]
        season = _PROSE_SEASONS[prose_index % len(_PROSE_SEASONS)]
        loc_phrase, anchors = _PROSE_LOCATIONS[prose_index % len(_PROSE_LOCATIONS)]
        needle = (
            f"Before boarding the morning packet for {port}, Captain {g1} {s1} entrusted the "
            f"sealed {obj} to his cousin, {g2} {s2}, instructing her to keep it {loc_phrase} "
            f"until the {season}."
        )
        placements = [
            {
                "depth": round(primary_depth, 4),
                "text": needle,
                "is_target": True,
                "key": f"{g1} {s1} / {obj}",
                "value": loc_phrase,
            }
        ]
        question = (
            f"According to the document above, where did Captain {g1} {s1} instruct {g2} {s2} "
            f"to keep the sealed {obj}? Reply with the exact short location phrase only, "
            "with no explanation."
        )
        expected = {
            "task": "prose_niah",
            "target": loc_phrase,
            "anchors": list(anchors),
            "actor": f"{g1} {s1}",
            "object": obj,
        }
        return placements, question, expected

    raise ValueError(f"Unsupported task: {task!r}")


def _normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s-]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def grade_response(expected: dict[str, Any], raw_content: str) -> dict[str, Any]:
    """Deterministically grade a model answer for all four retrieval tasks."""
    task = str(expected["task"])
    content = (raw_content or "").strip()

    if task == "s_niah":
        target = str(expected["target"])
        target_digits = re.sub(r"\D", "", target)
        # Accept exact hyphenated match or exact 8-digit sequence when no conflicting code appears.
        found_codes = re.findall(r"\b\d{4}-\d{4}\b", content)
        found_plain = re.findall(r"\b\d{8}\b", content)
        norm_found = [re.sub(r"\D", "", c) for c in found_codes] + found_plain
        exact = target_digits in norm_found and len(set(norm_found)) == 1
        return {
            "passed": exact,
            "needle_recall": 1.0 if exact else 0.0,
            "per_needle_hits": [exact],
            "extracted": found_codes[0] if found_codes else (found_plain[0] if found_plain else content[:80]),
            "confused_with_distractor": False,
            "distractor_leakage": 0,
        }

    if task == "mk_niah":
        target = str(expected["target"])
        distractors = {str(x) for x in expected["distractor_codes"]}
        found = re.findall(r"\b\d{7}\b", content)
        unique_found = list(dict.fromkeys(found))
        passed = unique_found == [target]
        confused = (not passed) and any(c in distractors for c in unique_found)
        return {
            "passed": passed,
            "needle_recall": 1.0 if passed else 0.0,
            "per_needle_hits": [passed],
            "extracted": ", ".join(unique_found) if unique_found else content[:80],
            "confused_with_distractor": confused,
            "distractor_leakage": sum(1 for c in unique_found if c in distractors),
        }

    if task == "mv_niah":
        targets = [str(x) for x in expected["targets"]]
        distractors = {str(x) for x in expected["distractor_codes"]}
        found = re.findall(r"\b\d{6}\b", content)
        unique_found = list(dict.fromkeys(found))
        found_set = set(unique_found)
        hits = [t in found_set for t in targets]
        spurious = [c for c in unique_found if c not in targets]
        leaked = [c for c in spurious if c in distractors]
        recall = sum(1 for h in hits if h) / max(1, len(targets))
        passed = all(hits) and len(spurious) == 0
        return {
            "passed": passed,
            "needle_recall": recall,
            "per_needle_hits": hits,
            "extracted": ", ".join(unique_found) if unique_found else content[:120],
            "confused_with_distractor": len(leaked) > 0,
            "distractor_leakage": len(leaked),
        }

    if task == "prose_niah":
        target = str(expected["target"])
        anchors = [str(a).lower() for a in expected["anchors"]]
        norm_ans = _normalize_text(content)
        norm_target = _normalize_text(target)
        # Reject verbose essays/hallucinations masquerading as a short location phrase.
        word_count = len(norm_ans.split())
        exact_or_anchors = (
            (norm_target in norm_ans or all(a in norm_ans for a in anchors))
            and 0 < word_count <= 32
        )
        return {
            "passed": exact_or_anchors,
            "needle_recall": 1.0 if exact_or_anchors else 0.0,
            "per_needle_hits": [exact_or_anchors],
            "extracted": content[:120],
            "confused_with_distractor": False,
            "distractor_leakage": 0,
        }

    raise ValueError(f"Unsupported task: {task!r}")


def _ceil_mult4(n: int) -> int:
    return ((n + 3) // 4) * 4


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse key Prometheus gauge/counter lines into a flat dict."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(None, 1)
        if len(parts) != 2:
            continue
        name, val_s = parts
        try:
            out[name] = float(val_s)
        except ValueError:
            continue
    return out


def summarize_metrics_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, Any]:
    """Extract prefill tokens, CUDA GPU prefill ns, and DP-EP mode transitions delta."""
    def delta(key: str) -> float | None:
        if key in before and key in after:
            return after[key] - before[key]
        return None

    prefill_gpu_ns = 0.0
    total_gpu_ns = 0.0
    saw_gpu_ns = False
    for key, aval in after.items():
        if key.startswith("flare_graph_gpu_nanoseconds_total{"):
            bval = before.get(key, 0.0)
            dval = aval - bval
            total_gpu_ns += dval
            saw_gpu_ns = True
            if "prefill" in key:
                prefill_gpu_ns += dval

    transitions: dict[str, float] = {}
    for key, aval in after.items():
        if key.startswith("flare_dp_ep_mode_transitions_total{"):
            transitions[key] = aval - before.get(key, 0.0)

    return {
        "delta_prefill_tokens": delta("flare_prefill_tokens_total"),
        "delta_requests_completed": delta("flare_requests_completed_total"),
        "delta_requests_failed": delta("flare_requests_failed_total"),
        "delta_prefill_gpu_s": (prefill_gpu_ns / 1e9) if saw_gpu_ns else None,
        "delta_total_gpu_s": (total_gpu_ns / 1e9) if saw_gpu_ns else None,
        "narrow_mode_before": before.get("flare_dp_ep_narrow_mode"),
        "narrow_mode_after": after.get("flare_dp_ep_narrow_mode"),
        "narrow_policy_max_lanes": after.get("flare_dp_ep_narrow_policy_max_lanes"),
        "delta_mode_transitions": transitions,
    }


class FlareClient:
    """Minimal stdlib HTTP/SSE client for Flare's OpenAI + Anthropic count_tokens + metrics APIs."""

    def __init__(self, base_url: str, *, api_key: str | None = None, timeout: float = 1800.0):
        parsed = urllib.parse.urlparse(base_url.rstrip("/"))
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError(f"Invalid server URL: {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _connect(self) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=self.timeout)
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def _auth_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Connection": "close"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def get_model_info(self) -> dict[str, Any]:
        conn = self._connect()
        try:
            conn.request("GET", f"{self.base_path}/v1/models", headers=self._auth_headers())
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                raise RuntimeError(f"GET /v1/models returned HTTP {resp.status}: {raw[:300]}")
            data = json.loads(raw)
            return data["data"][0]
        finally:
            conn.close()

    def get_metrics(self) -> tuple[dict[str, float], str | None]:
        conn = self._connect()
        try:
            conn.request("GET", f"{self.base_path}/metrics", headers={"Connection": "close"})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                return {}, f"GET /metrics returned HTTP {resp.status}: {raw[:200]}"
            return parse_prometheus_metrics(raw), None
        except (OSError, http.client.HTTPException) as exc:
            return {}, f"GET /metrics failed: {type(exc).__name__}: {exc}"
        finally:
            conn.close()

    def count_tokens(self, model_id: str, user_content: str, *, thinking: bool = False) -> int:
        """Return exact server-tokenized input length via `POST /v1/messages/count_tokens`."""
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": user_content}],
            "thinking": {"type": "enabled", "budget_tokens": 1024} if thinking else {"type": "disabled"},
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
            **self._auth_headers(),
        }
        if self.api_key:
            headers["x-api-key"] = self.api_key
        conn = self._connect()
        try:
            conn.request("POST", f"{self.base_path}/v1/messages/count_tokens", body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status != 200:
                raise RuntimeError(f"POST /v1/messages/count_tokens returned HTTP {resp.status}: {raw[:300]}")
            data = json.loads(raw)
            val = data.get("input_tokens")
            if not isinstance(val, int) or val <= 0:
                raise RuntimeError(f"POST /v1/messages/count_tokens returned invalid payload: {raw[:300]}")
            return val
        finally:
            conn.close()

    def stream_chat_completion(
        self,
        *,
        model_id: str,
        user_content: str,
        max_tokens: int,
        reasoning_effort: str,
        top_logprobs: int = 5,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Execute one streaming chat completion and collect exact timing, text, usage, and logprobs."""
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": user_content}],
            "temperature": 0.0,
            "seed": seed,
            "max_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if top_logprobs > 0:
            payload["logprobs"] = True
            payload["top_logprobs"] = top_logprobs
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Content-Length": str(len(body)),
            **self._auth_headers(),
        }

        conn = self._connect()
        t_submit = time.perf_counter()
        t_sent = t_submit
        t_first_token: float | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        logprob_entries: list[dict[str, Any]] = []
        finish_reason: str | None = None
        usage: dict[str, Any] = {}
        http_status = 0
        error_msg: str | None = None
        request_id: str | None = None
        keepalives = 0
        saw_done = False

        try:
            conn.putrequest("POST", f"{self.base_path}/v1/chat/completions")
            for k, v in headers.items():
                conn.putheader(k, v)
            conn.endheaders()
            conn.send(body)
            t_sent = time.perf_counter()

            resp = conn.getresponse()
            http_status = resp.status
            request_id = resp.getheader("x-request-id")
            if http_status != 200:
                err_body = resp.read().decode("utf-8", errors="replace")
                error_msg = f"HTTP {http_status}: {err_body[:500]}"
            else:
                while True:
                    # Use HTTPResponse.readline() (not resp.fp.readline()) so HTTP/1.1
                    # Transfer-Encoding: chunked SSE streams from Axum/Hyper decode cleanly.
                    raw_line = resp.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    if line.startswith(":"):
                        keepalives += 1
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        saw_done = True
                        # Drain trailing chunk terminator cleanly before closing.
                        with contextlib.suppress(OSError, http.client.HTTPException):
                            resp.read()
                        break
                    chunk = json.loads(data_str)
                    if "error" in chunk:
                        error_msg = f"SSE error: {chunk['error']}"
                        break
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    lp = choice.get("logprobs")
                    lp_content = (lp.get("content") or []) if isinstance(lp, dict) else []
                    has_token_signal = bool(
                        delta.get("role")
                        or delta.get("content")
                        or delta.get("reasoning_content")
                        or delta.get("thinking")
                        or lp_content
                    )
                    if t_first_token is None and has_token_signal:
                        t_first_token = time.perf_counter()
                    if delta.get("content"):
                        content_parts.append(str(delta["content"]))
                    if delta.get("reasoning_content"):
                        reasoning_parts.append(str(delta["reasoning_content"]))
                    elif delta.get("thinking"):
                        reasoning_parts.append(str(delta["thinking"]))
                    if lp_content:
                        logprob_entries.extend(lp_content)
                    if choice.get("finish_reason") is not None:
                        finish_reason = str(choice["finish_reason"])
        except (OSError, TimeoutError, http.client.HTTPException, json.JSONDecodeError) as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
        finally:
            conn.close()

        t_done = time.perf_counter()
        if error_msg is None and (not saw_done or finish_reason is None):
            error_msg = (
                f"Incomplete SSE stream: saw_done={saw_done}, finish_reason={finish_reason!r}, "
                f"received_first_token={t_first_token is not None}"
            )
        if t_first_token is None:
            t_first_token = t_done

        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        cached_tokens = int(details.get("cached_tokens") or 0)
        uncached_prompt_tokens = max(0, prompt_tokens - cached_tokens)
        ttft_s = max(1e-6, t_first_token - t_sent)
        ttft_e2e_s = max(1e-6, t_first_token - t_submit)
        decode_s = max(0.0, t_done - t_first_token)
        e2e_s = max(1e-6, t_done - t_submit)
        send_s = max(0.0, t_sent - t_submit)

        lp_summary = summarize_answer_logprobs(logprob_entries, is_thinking=(reasoning_effort != "none"))

        return {
            "http_status": http_status,
            "request_id": request_id,
            "error": error_msg,
            "finish_reason": finish_reason,
            "content": "".join(content_parts),
            "reasoning_content": "".join(reasoning_parts),
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "uncached_prompt_tokens": uncached_prompt_tokens,
            "completion_tokens": completion_tokens,
            "keepalives": keepalives,
            "t_submit": t_submit,
            "t_sent": t_sent,
            "t_first_token": t_first_token,
            "t_done": t_done,
            "request_send_s": send_s,
            "ttft_s": ttft_s,
            "ttft_e2e_s": ttft_e2e_s,
            "decode_s": decode_s,
            "e2e_s": e2e_s,
            "cold_prefill_tok_s": (uncached_prompt_tokens / ttft_s) if (error_msg is None and uncached_prompt_tokens > 0) else 0.0,
            "logprob_summary": lp_summary,
        }


def summarize_answer_logprobs(entries: list[dict[str, Any]], *, is_thinking: bool) -> dict[str, Any]:
    """Extract first-answer-token logprob, top1-vs-top2 logit margin, and mean answer logprob."""
    if not entries:
        return {
            "num_tokens": 0,
            "first_token": None,
            "first_logprob": None,
            "first_margin": None,
            "mean_logprob": None,
            "min_logprob": None,
            "tokens_preview": [],
        }

    # For thinking mode, strip tokens up through `</think>` if that delimiter appears in stream.
    answer_entries = entries
    if is_thinking:
        close_idx = -1
        for i, item in enumerate(entries):
            tok = str(item.get("token") or "")
            if "</think>" in tok:
                close_idx = i
        if close_idx != -1 and close_idx + 1 < len(entries):
            answer_entries = entries[close_idx + 1 :]

    first_nonws: dict[str, Any] | None = None
    lps: list[float] = []
    preview: list[dict[str, Any]] = []
    for item in answer_entries:
        tok = str(item.get("token") or "")
        lp_val = item.get("logprob")
        if lp_val is None or not math.isfinite(float(lp_val)):
            continue
        lp_f = float(lp_val)
        lps.append(lp_f)
        margin: float | None = None
        top_list = item.get("top_logprobs") or []
        if isinstance(top_list, list) and len(top_list) >= 2:
            sorted_tops = sorted(
                (float(t["logprob"]) for t in top_list if t.get("logprob") is not None and math.isfinite(float(t["logprob"]))),
                reverse=True,
            )
            if len(sorted_tops) >= 2:
                margin = sorted_tops[0] - sorted_tops[1]
        if first_nonws is None and tok.strip():
            first_nonws = {"token": tok, "logprob": lp_f, "margin": margin}
        if len(preview) < 16:
            preview.append({"token": tok, "logprob": round(lp_f, 6), "margin": None if margin is None else round(margin, 6)})

    if first_nonws is None and lps:
        first_nonws = {
            "token": str(answer_entries[0].get("token") or ""),
            "logprob": lps[0],
            "margin": preview[0]["margin"] if preview else None,
        }

    return {
        "num_tokens": len(lps),
        "first_token": first_nonws["token"] if first_nonws else None,
        "first_logprob": first_nonws["logprob"] if first_nonws else None,
        "first_margin": first_nonws["margin"] if first_nonws else None,
        "mean_logprob": statistics.fmean(lps) if lps else None,
        "min_logprob": min(lps) if lps else None,
        "tokens_preview": preview,
    }


def _choose_book_order(
    books: list[CorpusBook],
    *,
    target_tokens: int,
    case_ordinal: int,
    est_chars_per_token: float,
) -> tuple[list[int], int]:
    """Deterministically assign rotated books & paragraph start offsets across cases.

    Prioritizes single standalone >500k works (`pg19_test_061`, `pg19_test_021`) for
    >=500k cases so the suite explicitly exercises single-work long documents alongside
    non-overlapping multi-book PG-19 anthologies.
    """
    n_books = len(books)
    target_chars = int(target_tokens * est_chars_per_token)
    standalone = [i for i, b in enumerate(books) if len(b.text) >= target_chars]

    # Alternate between standalone works (when available) and diverse full-corpus rotations.
    if standalone and (case_ordinal % 2 == 0):
        primary = standalone[(case_ordinal // 2) % len(standalone)]
        slack = max(1, len(books[primary].text) - target_chars)
        # Spread starting offsets deterministically across available slack.
        start_char = int(((case_ordinal * 2654435761) % 10007) / 10007.0 * slack)
    else:
        primary = case_ordinal % n_books
        # Start within the first third of the starting book so each case sees distinct text.
        start_char = int(((case_ordinal * 1597334677) % 10007) / 10007.0 * (len(books[primary].text) // 3))

    order = [(primary + offset) % n_books for offset in range(n_books)]
    return order, start_char


def build_profile_cases(
    *,
    profile: str,
    books: list[CorpusBook],
    seed: int,
    wide_concurrency: int,
    custom_lengths: list[int] | None = None,
    skip_wide: bool = False,
    skip_thinking: bool = False,
    est_chars_per_token: float = 4.15,
) -> list[CaseSpec]:
    """Generate the ordered, deterministic list of benchmark cases for a profile."""
    rng = random.Random(seed)
    cases: list[CaseSpec] = []
    prose_counter = 0
    case_ordinal = 0

    def add_case(
        *,
        phase: str,
        mode: str,
        task: str,
        target_tokens: int,
        concurrency: int,
        reasoning_effort: str,
        max_tokens: int,
        primary_depth: float,
    ) -> None:
        nonlocal prose_counter, case_ordinal
        case_ordinal += 1
        case_id = f"{phase}__{task}__t{target_tokens // 1024}k__d{round(primary_depth * 100):02d}__{case_ordinal:03d}"
        book_indices, start_char = _choose_book_order(
            books,
            target_tokens=target_tokens,
            case_ordinal=case_ordinal,
            est_chars_per_token=est_chars_per_token,
        )
        placements, question, expected = build_task_payload(
            task=task,
            primary_depth=primary_depth,
            rng=rng,
            prose_index=prose_counter,
        )
        if task == "prose_niah":
            prose_counter += 1
        init_chars = max(2048, int(target_tokens * est_chars_per_token))
        _, single_book, wrapped, titles = build_haystack_slice(books, book_indices, start_char, init_chars)
        cases.append(
            CaseSpec(
                case_id=case_id,
                phase=phase,
                mode=mode,
                task=task,
                target_tokens=target_tokens,
                concurrency=concurrency,
                reasoning_effort=reasoning_effort,
                max_tokens=max_tokens,
                primary_depth=primary_depth,
                book_indices=book_indices,
                start_char=start_char,
                haystack_chars=init_chars,
                single_book=single_book,
                corpus_wrapped=wrapped,
                source_titles=titles,
                placements=placements,
                question=question,
                expected=expected,
            )
        )

    if profile == "smoke":
        lengths = custom_lengths or [131072, 262144, 524288, 786432]
        for idx, length in enumerate(lengths):
            add_case(
                phase=f"c1_{length // 1024}k",
                mode="c1_narrow",
                task=TASKS[idx % len(TASKS)],
                target_tokens=length,
                concurrency=1,
                reasoning_effort="none",
                max_tokens=64,
                primary_depth=0.50,
            )
        return cases

    if profile == "quick":
        c1_plan: list[tuple[int, list[float]]] = [
            (131072, [0.50]),
            (262144, [0.25, 0.75]),
            (524288, [0.25, 0.75]),
            (786432, [0.50]),
        ]
        if custom_lengths:
            c1_plan = [(ln, [0.25, 0.75]) for ln in custom_lengths]
        for length, depths in c1_plan:
            for d in depths:
                for task in TASKS:
                    add_case(
                        phase=f"c1_{length // 1024}k",
                        mode="c1_narrow",
                        task=task,
                        target_tokens=length,
                        concurrency=1,
                        reasoning_effort="none",
                        max_tokens=64,
                        primary_depth=d,
                    )
        if not skip_wide:
            wide_n = max(16, _ceil_mult4(wide_concurrency))
            wide_depths = [0.05 + 0.90 * (i / max(1, (wide_n // 4) - 1)) for i in range(wide_n // 4)]
            for d in wide_depths:
                for task in TASKS:
                    add_case(
                        phase="wide_256k",
                        mode="wide_dp_ep",
                        task=task,
                        target_tokens=262144,
                        concurrency=wide_concurrency,
                        reasoning_effort="none",
                        max_tokens=64,
                        primary_depth=round(d, 4),
                    )
        return cases

    if profile == "full":
        # Phase 1: C1 single-stream (Narrow TP4) across 128k, 256k, 520k (>500k), and 768k.
        # 12 + 24 + 24 + 12 = 72 paired prompts across all 4 tasks and 5-6 depths.
        full_c1_plan: list[tuple[int, list[float]]] = [
            (131072, [0.10, 0.50, 0.90]),
            (262144, [0.05, 0.25, 0.45, 0.55, 0.75, 0.95]),
            (524288, [0.05, 0.25, 0.45, 0.55, 0.75, 0.95]),
            (786432, [0.10, 0.50, 0.90]),
        ]
        if custom_lengths:
            full_c1_plan = [(ln, [0.05, 0.25, 0.45, 0.55, 0.75, 0.95]) for ln in custom_lengths]
        for length, depths in full_c1_plan:
            for d in depths:
                for task in TASKS:
                    add_case(
                        phase=f"c1_{length // 1024}k",
                        mode="c1_narrow",
                        task=task,
                        target_tokens=length,
                        concurrency=1,
                        reasoning_effort="none",
                        max_tokens=64,
                        primary_depth=d,
                    )

        # Phase 2: Wide DP4-EP4 concurrent waves at 256k and 520k (24 prompts each = 48 prompts).
        if not skip_wide:
            wide_lengths = [ln for ln in (custom_lengths or [262144, 524288]) if ln <= 524288]
            wide_depths = [0.05, 0.25, 0.45, 0.55, 0.75, 0.95]
            for length in wide_lengths:
                for d in wide_depths:
                    for task in TASKS:
                        add_case(
                            phase=f"wide_{length // 1024}k",
                            mode="wide_dp_ep",
                            task=task,
                            target_tokens=length,
                            concurrency=wide_concurrency,
                            reasoning_effort="none",
                            max_tokens=64,
                            primary_depth=d,
                        )

        # Phase 3: Thinking-ON control check at 520k (8 prompts, 2 per task).
        if not skip_thinking:
            think_len = 524288 if not custom_lengths else custom_lengths[-1]
            for d in (0.25, 0.75):
                for task in TASKS:
                    add_case(
                        phase=f"c1_think_{think_len // 1024}k",
                        mode="c1_thinking",
                        task=task,
                        target_tokens=think_len,
                        concurrency=1,
                        reasoning_effort="low",
                        max_tokens=1024,
                        primary_depth=d,
                    )
        return cases

    raise ValueError(f"Unknown profile: {profile!r}")


def calibrate_case_prompt(
    case: CaseSpec,
    books: list[CorpusBook],
    client: FlareClient | None,
    *,
    model_id: str,
    max_model_len: int,
    use_count_tokens: bool,
    chars_per_token_hint: float,
    locked_from_manifest: bool = False,
) -> tuple[str, float]:
    """Calibrate haystack length to exact target tokens and compute prompt SHA-256."""
    max_prompt_tokens = max(1024, max_model_len - case.max_tokens - 256)
    target = min(case.target_tokens, max_prompt_tokens)
    if locked_from_manifest:
        haystack, single_book, wrapped, titles = build_haystack_slice(
            books, case.book_indices, case.start_char, case.haystack_chars
        )
        prompt = render_prompt(
            case_id=case.case_id,
            source_titles=titles,
            haystack=haystack,
            placements=case.placements,
            question=case.question,
        )
        got_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if case.prompt_sha256 and got_sha != case.prompt_sha256:
            raise RuntimeError(
                f"Manifest prompt SHA-256 mismatch for {case.case_id}: "
                f"expected {case.prompt_sha256}, got {got_sha}"
            )
        case.single_book = single_book
        case.corpus_wrapped = wrapped
        case.source_titles = titles
        case.prompt_sha256 = got_sha
        return prompt, chars_per_token_hint

    # Reserve ~250 tokens for needles + wrapper + question.
    est_chars = max(1024, int(max(512, target - 250) * chars_per_token_hint))
    tolerance = max(128, min(1024, int(target * 0.003)))
    thinking = case.reasoning_effort != "none"

    best_prompt = ""
    best_chars = est_chars
    best_tokens = 0
    best_err = 10**9
    cpt = chars_per_token_hint
    method = "char_estimate"

    max_iters = 6 if (use_count_tokens and client is not None) else 1
    cur_chars = est_chars
    for _ in range(max_iters):
        haystack, single_book, wrapped, titles = build_haystack_slice(
            books, case.book_indices, case.start_char, cur_chars
        )
        prompt = render_prompt(
            case_id=case.case_id,
            source_titles=titles,
            haystack=haystack,
            placements=case.placements,
            question=case.question,
        )
        if not use_count_tokens or client is None:
            best_prompt = prompt
            best_chars = cur_chars
            best_tokens = round(len(prompt) / max(1.0, cpt))
            case.single_book = single_book
            case.corpus_wrapped = wrapped
            case.source_titles = titles
            break

        tok_count = client.count_tokens(model_id, prompt, thinking=thinking)
        method = "count_tokens"
        err = abs(tok_count - target)
        if tok_count <= max_prompt_tokens and err < best_err:
            best_err = err
            best_prompt = prompt
            best_chars = cur_chars
            best_tokens = tok_count
            case.single_book = single_book
            case.corpus_wrapped = wrapped
            case.source_titles = titles

        # Update observed chars-per-token ratio for secant jump.
        cpt = len(prompt) / float(tok_count)
        # For targets >= 500k, ensure calibrated tokens stay >= 500_000 (past 500k).
        lower_ok = (tok_count >= 500_000) if target >= 500_000 else True
        if err <= tolerance and tok_count <= max_prompt_tokens and lower_ok:
            break

        # Compute next character budget using observed ratio.
        delta_tokens = target - tok_count
        next_chars = int(cur_chars + delta_tokens * cpt)
        next_chars = max(1024, next_chars)
        if next_chars == cur_chars:
            next_chars = cur_chars + (4096 if delta_tokens > 0 else -4096)
        cur_chars = max(1024, next_chars)

    if not best_prompt:
        haystack, single_book, wrapped, titles = build_haystack_slice(
            books, case.book_indices, case.start_char, cur_chars
        )
        best_prompt = render_prompt(
            case_id=case.case_id,
            source_titles=titles,
            haystack=haystack,
            placements=case.placements,
            question=case.question,
        )
        best_chars = cur_chars
        best_tokens = round(len(best_prompt) / max(1.0, cpt))
        case.single_book = single_book
        case.corpus_wrapped = wrapped
        case.source_titles = titles

    case.haystack_chars = best_chars
    case.calibrated_tokens = best_tokens
    case.calibration_method = method
    case.prompt_sha256 = hashlib.sha256(best_prompt.encode("utf-8")).hexdigest()
    return best_prompt, cpt


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[idx]


def paired_t_stat(diffs: list[float]) -> tuple[float | None, float | None]:
    """Return `(mean_diff, t_statistic)` for paired numeric differences."""
    n = len(diffs)
    if n == 0:
        return (None, None)
    mean_d = statistics.fmean(diffs)
    if n < 2:
        return (mean_d, None)
    sd = statistics.stdev(diffs)
    if sd == 0.0:
        return (mean_d, 0.0 if mean_d == 0.0 else math.copysign(math.inf, mean_d))
    return (mean_d, mean_d / (sd / math.sqrt(n)))


def _aggregate_results(
    *,
    label: str,
    model_info: dict[str, Any],
    profile: str,
    seed: int,
    wide_concurrency: int,
    records: list[dict[str, Any]],
    phase_summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    ok_recs = [r for r in records if not r.get("error")]
    passed_recs = [r for r in ok_recs if r.get("passed")]
    total_needles = sum(len(r.get("per_needle_hits") or []) for r in ok_recs)
    hit_needles = sum(sum(1 for h in (r.get("per_needle_hits") or []) if h) for r in ok_recs)
    max_cached = max((int(r.get("cached_tokens") or 0) for r in ok_recs), default=0)
    sum_cached = sum(int(r.get("cached_tokens") or 0) for r in ok_recs)
    sum_uncached = sum(int(r.get("uncached_prompt_tokens") or 0) for r in ok_recs)

    # Group by (mode, target_tokens) for quick single-arm inspection.
    by_phase: dict[str, dict[str, Any]] = {}
    for pinfo in phase_summaries:
        pname = str(pinfo["phase"])
        precs = [r for r in records if r["phase"] == pname]
        pok = [r for r in precs if not r.get("error")]
        ppass = [r for r in pok if r.get("passed")]
        ttfts = [float(r["ttft_s"]) for r in pok if r.get("ttft_s")]
        speeds = [float(r["cold_prefill_tok_s"]) for r in pok if r.get("cold_prefill_tok_s")]
        p_needles = sum(len(r.get("per_needle_hits") or []) for r in pok)
        p_hits = sum(sum(1 for h in (r.get("per_needle_hits") or []) if h) for r in pok)
        by_phase[pname] = {
            **pinfo,
            "n_total": len(precs),
            "n_ok": len(pok),
            "n_errors": len(precs) - len(pok),
            "n_passed": len(ppass),
            "pass_rate": (len(ppass) / len(pok)) if pok else 0.0,
            "needle_hits": p_hits,
            "needle_total": p_needles,
            "needle_recall": (p_hits / p_needles) if p_needles else 0.0,
            "mean_prompt_tokens": statistics.fmean(r["prompt_tokens"] for r in pok) if pok else 0.0,
            "max_cached_tokens": max((int(r.get("cached_tokens") or 0) for r in pok), default=0),
            "ttft_p50_s": percentile(ttfts, 0.50),
            "ttft_mean_s": statistics.fmean(ttfts) if ttfts else 0.0,
            "ttft_p95_s": percentile(ttfts, 0.95),
            "c1_prefill_tok_s_mean": statistics.fmean(speeds) if speeds else 0.0,
            "c1_prefill_tok_s_p50": percentile(speeds, 0.50),
        }

    return {
        "schema_version": 1,
        "label": label,
        "profile": profile,
        "seed": seed,
        "wide_concurrency": wide_concurrency,
        "model_id": model_info.get("id"),
        "model_root": model_info.get("root"),
        "max_model_len": model_info.get("max_model_len"),
        "overall": {
            "n_total": len(records),
            "n_ok": len(ok_recs),
            "n_errors": len(records) - len(ok_recs),
            "n_passed": len(passed_recs),
            "pass_rate": (len(passed_recs) / len(ok_recs)) if ok_recs else 0.0,
            "needle_hits": hit_needles,
            "needle_total": total_needles,
            "needle_recall": (hit_needles / total_needles) if total_needles else 0.0,
            "total_uncached_prompt_tokens": sum_uncached,
            "total_cached_tokens": sum_cached,
            "max_cached_tokens": max_cached,
        },
        "phases": by_phase,
        "records": records,
    }


def _load_manifest(path: Path) -> list[CaseSpec]:
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_cases = data["cases"] if isinstance(data, dict) else data
    return [CaseSpec(**c) for c in raw_cases]


def _save_manifest(path: Path, cases: list[CaseSpec], *, meta: dict[str, Any]) -> None:
    payload = {
        "schema_version": 1,
        **meta,
        "cases": [dataclasses.asdict(c) for c in cases],
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    manifest_out_path = out_dir / "manifest.json"
    phase_summaries_path = out_dir / "phase_summaries.json"
    summary_path = out_dir / "summary.json"

    client = FlareClient(args.url, api_key=args.api_key, timeout=args.timeout)
    model_info = client.get_model_info()
    model_id = args.model or str(model_info["id"])
    max_model_len = int(model_info.get("max_model_len") or 1048576)

    init_metrics, init_metrics_err = client.get_metrics()
    metrics_errors: list[str] = []
    if init_metrics_err:
        metrics_errors.append(f"init: {init_metrics_err}")
        print(f"[warn] {init_metrics_err}", flush=True)
    if args.wide_concurrency is not None:
        wide_c = int(args.wide_concurrency)
    else:
        narrow_cap = init_metrics.get("flare_dp_ep_narrow_policy_max_lanes")
        if narrow_cap is not None and narrow_cap > 0:
            wide_c = max(12, _ceil_mult4(int(narrow_cap) + 4))
        else:
            wide_c = 12

    print(
        f"[init] label={args.label} model={model_id} max_model_len={max_model_len} "
        f"wide_concurrency={wide_c} (metrics narrow_cap={init_metrics.get('flare_dp_ep_narrow_policy_max_lanes')})",
        flush=True,
    )

    books = load_corpus(
        corpus_cache=Path(args.corpus_cache) if args.corpus_cache else None,
        corpus_file=Path(args.corpus_file) if args.corpus_file else None,
        corpus_dir=Path(args.corpus_dir) if args.corpus_dir else None,
    )
    print(
        f"[corpus] loaded {len(books)} book(s), total {sum(len(b.text) for b in books):,} chars "
        f"(longest: {books[0].title!r} @ {len(books[0].text):,} chars)",
        flush=True,
    )

    locked_manifest = args.manifest is not None
    if locked_manifest:
        cases = _load_manifest(Path(args.manifest))
        # Apply active server wide_concurrency to wide phases while preserving exact prompts.
        for c in cases:
            if c.mode == "wide_dp_ep":
                c.concurrency = wide_c
        print(f"[manifest] loaded {len(cases)} locked paired cases from {args.manifest}", flush=True)
    else:
        custom_lengths = [int(x) for x in args.lengths.split(",") if x.strip()] if args.lengths else None
        cases = build_profile_cases(
            profile=args.profile,
            books=books,
            seed=args.seed,
            wide_concurrency=wide_c,
            custom_lengths=custom_lengths,
            skip_wide=args.skip_wide,
            skip_thinking=args.skip_thinking,
            est_chars_per_token=args.chars_per_token,
        )

    # Load existing results and prior phase summaries when resuming.
    completed_by_id: dict[str, dict[str, Any]] = {}
    prior_phase_by_name: dict[str, dict[str, Any]] = {}
    if args.resume:
        if results_path.is_file():
            for line in results_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if not rec.get("error"):
                    completed_by_id[str(rec["case_id"])] = rec
            print(f"[resume] loaded {len(completed_by_id)} previously completed cases", flush=True)
        if phase_summaries_path.is_file():
            for pinfo in json.loads(phase_summaries_path.read_text(encoding="utf-8")):
                prior_phase_by_name[str(pinfo["phase"])] = pinfo
    else:
        if results_path.is_file():
            results_path.unlink()
        if phase_summaries_path.is_file():
            phase_summaries_path.unlink()

    # Calibrate (or verify manifest SHA-256) for all cases up front and save manifest.
    # Reconstruct prompt text lazily at send time to keep harness host RAM minimal.
    use_count_tokens = not args.no_count_tokens
    cpt_hint = float(args.chars_per_token)
    t_cal_start = time.perf_counter()
    for i, case in enumerate(cases, start=1):
        _, cpt_hint = calibrate_case_prompt(
            case,
            books,
            client,
            model_id=model_id,
            max_model_len=max_model_len,
            use_count_tokens=use_count_tokens,
            chars_per_token_hint=cpt_hint,
            locked_from_manifest=locked_manifest,
        )
        if i == 1 or i == len(cases) or i % 16 == 0:
            print(
                f"[calibrate] {i}/{len(cases)} {case.case_id}: target={case.target_tokens} "
                f"cal={case.calibrated_tokens} ({case.calibration_method}) cpt={cpt_hint:.3f} "
                f"single_book={case.single_book}",
                flush=True,
            )
    print(f"[calibrate] done {len(cases)} cases in {time.perf_counter() - t_cal_start:.1f}s", flush=True)

    _save_manifest(
        manifest_out_path,
        cases,
        meta={
            "label": args.label,
            "profile": args.profile,
            "seed": args.seed,
            "model_id": model_id,
            "corpus_books": [{"book_id": b.book_id, "title": b.title, "sha256": b.sha256, "chars": len(b.text)} for b in books],
        },
    )

    # Group cases by phase preserving exact profile ordering.
    phase_order: list[str] = []
    phase_cases: dict[str, list[CaseSpec]] = {}
    for c in cases:
        if c.phase not in phase_cases:
            phase_order.append(c.phase)
            phase_cases[c.phase] = []
        phase_cases[c.phase].append(c)

    jsonl_lock = threading.Lock()
    all_records_by_id: dict[str, dict[str, Any]] = dict(completed_by_id)
    phase_summaries: list[dict[str, Any]] = []

    def execute_one(case: CaseSpec) -> dict[str, Any]:
        prompt, _ = calibrate_case_prompt(
            case,
            books,
            None,
            model_id=model_id,
            max_model_len=max_model_len,
            use_count_tokens=False,
            chars_per_token_hint=cpt_hint,
            locked_from_manifest=True,
        )
        resp = client.stream_chat_completion(
            model_id=model_id,
            user_content=prompt,
            max_tokens=case.max_tokens,
            reasoning_effort=case.reasoning_effort,
            top_logprobs=args.top_logprobs,
            seed=args.seed,
        )
        grade = (
            grade_response(case.expected, resp["content"])
            if resp["error"] is None
            else {
                "passed": False,
                "needle_recall": 0.0,
                "per_needle_hits": [],
                "extracted": "",
                "confused_with_distractor": False,
                "distractor_leakage": 0,
            }
        )
        record = {
            "case_id": case.case_id,
            "phase": case.phase,
            "mode": case.mode,
            "task": case.task,
            "target_tokens": case.target_tokens,
            "calibrated_tokens": case.calibrated_tokens,
            "calibration_method": case.calibration_method,
            "concurrency": case.concurrency,
            "reasoning_effort": case.reasoning_effort,
            "primary_depth": case.primary_depth,
            "single_book": case.single_book,
            "corpus_wrapped": case.corpus_wrapped,
            "source_titles": case.source_titles,
            "prompt_sha256": case.prompt_sha256,
            "expected": case.expected,
            **resp,
            **grade,
        }
        with jsonl_lock, results_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        return record

    for phase in phase_order:
        plist = phase_cases[phase]
        mode = plist[0].mode
        conc = plist[0].concurrency
        target_tok = plist[0].target_tokens
        pending = [c for c in plist if c.case_id not in all_records_by_id]
        print(
            f"\n[phase] {phase} mode={mode} target={target_tok} conc={conc} "
            f"total={len(plist)} pending={len(pending)}",
            flush=True,
        )
        if not pending and phase in prior_phase_by_name:
            phase_summaries.append(prior_phase_by_name[phase])
            print(f"[phase-resume] {phase}: reusing persisted phase summary", flush=True)
            continue

        m_before, m_before_err = client.get_metrics()
        if m_before_err:
            metrics_errors.append(f"{phase}/before: {m_before_err}")
            print(f"[warn] {phase} metrics before: {m_before_err}", flush=True)
        t_phase_start = time.perf_counter()
        phase_new_records: list[dict[str, Any]] = []

        if pending:
            if conc <= 1:
                for idx, case in enumerate(pending, start=1):
                    rec = execute_one(case)
                    all_records_by_id[case.case_id] = rec
                    phase_new_records.append(rec)
                    status = "PASS" if rec["passed"] else ("ERR" if rec["error"] else "FAIL")
                    print(
                        f"  [{idx:02d}/{len(pending):02d}] {case.case_id} -> {status} "
                        f"tok={rec['prompt_tokens']} cached={rec['cached_tokens']} "
                        f"ttft={rec['ttft_s']:.2f}s prefill={rec['cold_prefill_tok_s']:,.0f} tok/s "
                        f"recall={rec['needle_recall']:.2f} ans={rec['extracted']!r}",
                        flush=True,
                    )
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                    futs = {pool.submit(execute_one, c): c for c in pending}
                    for done_n, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                        rec = fut.result()
                        all_records_by_id[rec["case_id"]] = rec
                        phase_new_records.append(rec)
                        status = "PASS" if rec["passed"] else ("ERR" if rec["error"] else "FAIL")
                        print(
                            f"  [{done_n:02d}/{len(pending):02d}] {rec['case_id']} -> {status} "
                            f"tok={rec['prompt_tokens']} cached={rec['cached_tokens']} "
                            f"ttft={rec['ttft_s']:.2f}s e2e={rec['e2e_s']:.2f}s "
                            f"recall={rec['needle_recall']:.2f}",
                            flush=True,
                        )

        t_phase_end = time.perf_counter()
        m_after, m_after_err = client.get_metrics()
        if m_after_err:
            metrics_errors.append(f"{phase}/after: {m_after_err}")
            print(f"[warn] {phase} metrics after: {m_after_err}", flush=True)
        phase_wall_s = max(1e-6, t_phase_end - t_phase_start)

        ok_recs_phase = [r for r in phase_new_records if not r.get("error")]
        if not ok_recs_phase:
            ok_recs_phase = [
                all_records_by_id[c.case_id]
                for c in plist
                if c.case_id in all_records_by_id and not all_records_by_id[c.case_id].get("error")
            ]
        total_uncached_phase = sum(int(r["uncached_prompt_tokens"]) for r in ok_recs_phase)
        if ok_recs_phase:
            prefill_span_s = max(
                1e-6,
                max(float(r["t_first_token"]) for r in ok_recs_phase)
                - min(float(r["t_sent"]) for r in ok_recs_phase),
            )
            agg_prefill_tok_s = total_uncached_phase / prefill_span_s
            agg_e2e_prefill_tok_s = total_uncached_phase / phase_wall_s if phase_new_records else agg_prefill_tok_s
        else:
            prefill_span_s = 0.0
            agg_prefill_tok_s = 0.0
            agg_e2e_prefill_tok_s = 0.0

        mdelta = summarize_metrics_delta(m_before, m_after)
        gpu_prefill_tok_s = None
        if (
            mdelta.get("delta_prefill_tokens")
            and mdelta.get("delta_prefill_gpu_s")
            and float(mdelta["delta_prefill_gpu_s"]) > 0.0
        ):
            gpu_prefill_tok_s = float(mdelta["delta_prefill_tokens"]) / float(mdelta["delta_prefill_gpu_s"])

        phase_info = {
            "phase": phase,
            "mode": mode,
            "target_tokens": target_tok,
            "concurrency": conc,
            "reasoning_effort": plist[0].reasoning_effort,
            "phase_wall_s": phase_wall_s,
            "phase_prefill_span_s": prefill_span_s,
            "phase_uncached_tokens": total_uncached_phase,
            "aggregate_prefill_tok_s": agg_prefill_tok_s,
            "aggregate_e2e_prefill_tok_s": agg_e2e_prefill_tok_s,
            "server_gpu_prefill_tok_s": gpu_prefill_tok_s,
            "metrics_delta": mdelta,
        }
        phase_summaries.append(phase_info)
        tmp_ps = phase_summaries_path.with_suffix(".json.tmp")
        tmp_ps.write_text(json.dumps(phase_summaries, indent=2), encoding="utf-8")
        os.replace(tmp_ps, phase_summaries_path)
        print(
            f"[phase-done] {phase}: wall={phase_wall_s:.2f}s uncached={total_uncached_phase:,} "
            f"agg_prefill={agg_prefill_tok_s:,.0f} tok/s (e2e={agg_e2e_prefill_tok_s:,.0f} tok/s) "
            f"gpu_prefill={f'{gpu_prefill_tok_s:,.0f} tok/s' if gpu_prefill_tok_s else 'n/a'} "
            f"metrics={mdelta}",
            flush=True,
        )

    ordered_records = [all_records_by_id[c.case_id] for c in cases if c.case_id in all_records_by_id]
    summary = _aggregate_results(
        label=args.label,
        model_info=model_info,
        profile=args.profile,
        seed=args.seed,
        wide_concurrency=wide_c,
        records=ordered_records,
        phase_summaries=phase_summaries,
    )
    summary["metrics_errors"] = metrics_errors
    summary["calibration_methods"] = sorted({str(r.get("calibration_method") or "unknown") for r in ordered_records})
    tmp_sum = summary_path.with_suffix(".json.tmp")
    tmp_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(tmp_sum, summary_path)

    ov = summary["overall"]
    print(
        f"\n[DONE] {args.label}: pass={ov['n_passed']}/{ov['n_ok']} ({100.0 * ov['pass_rate']:.2f}%) "
        f"needle_recall={ov['needle_hits']}/{ov['needle_total']} ({100.0 * ov['needle_recall']:.2f}%) "
        f"errors={ov['n_errors']} max_cached={ov['max_cached_tokens']} "
        f"total_uncached={ov['total_uncached_prompt_tokens']:,} -> {summary_path}",
        flush=True,
    )
    return summary


def _load_summary(path: Path) -> dict[str, Any]:
    target = path / "summary.json" if path.is_dir() else path
    return json.loads(target.read_text(encoding="utf-8"))


def _depth_bin(depth: float) -> str:
    if depth < 0.20:
        return "00-20%"
    if depth < 0.40:
        return "20-40%"
    if depth < 0.60:
        return "40-60%"
    if depth < 0.80:
        return "60-80%"
    return "80-100%"


def _paired_slice_stats(pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    valid = [(a, b) for a, b in pairs if not a.get("error") and not b.get("error")]
    n = len(valid)
    a_pass = sum(1 for a, _ in valid if a.get("passed"))
    b_pass = sum(1 for _, b in valid if b.get("passed"))
    disc_b = sum(1 for a, b in valid if a.get("passed") and not b.get("passed"))  # base pass, cand fail
    disc_c = sum(1 for a, b in valid if not a.get("passed") and b.get("passed"))  # base fail, cand pass

    a_hits = sum(sum(1 for h in (a.get("per_needle_hits") or []) if h) for a, _ in valid)
    b_hits = sum(sum(1 for h in (b.get("per_needle_hits") or []) if h) for _, b in valid)
    n_needles = sum(len(a.get("per_needle_hits") or []) for a, _ in valid)

    a_dist = sum(1 for a, _ in valid if a.get("confused_with_distractor"))
    b_dist = sum(1 for _, b in valid if b.get("confused_with_distractor"))

    tok_pairs = 0
    tok_agree = 0
    lp_diffs: list[float] = []
    margin_diffs: list[float] = []
    a_lps: list[float] = []
    b_lps: list[float] = []
    a_margins: list[float] = []
    b_margins: list[float] = []
    for a, b in valid:
        al = a.get("logprob_summary") or {}
        bl = b.get("logprob_summary") or {}
        if al.get("first_token") is not None and bl.get("first_token") is not None:
            tok_pairs += 1
            if al["first_token"] == bl["first_token"]:
                tok_agree += 1
        if al.get("first_logprob") is not None and bl.get("first_logprob") is not None:
            a_lps.append(float(al["first_logprob"]))
            b_lps.append(float(bl["first_logprob"]))
            lp_diffs.append(float(bl["first_logprob"]) - float(al["first_logprob"]))
        if al.get("first_margin") is not None and bl.get("first_margin") is not None:
            a_margins.append(float(al["first_margin"]))
            b_margins.append(float(bl["first_margin"]))
            margin_diffs.append(float(bl["first_margin"]) - float(al["first_margin"]))

    lp_delta, lp_t = paired_t_stat(lp_diffs)
    m_delta, m_t = paired_t_stat(margin_diffs)

    return {
        "n_paired": n,
        "base_pass": a_pass,
        "cand_pass": b_pass,
        "base_rate": (a_pass / n) if n else 0.0,
        "cand_rate": (b_pass / n) if n else 0.0,
        "delta_pp": 100.0 * ((b_pass - a_pass) / n) if n else 0.0,
        "base_ci95": list(wilson_ci(a_pass, n)),
        "cand_ci95": list(wilson_ci(b_pass, n)),
        "base_pass_cand_fail": disc_b,
        "base_fail_cand_pass": disc_c,
        "mcnemar_p": mcnemar_exact_p(disc_b, disc_c),
        "needle_total": n_needles,
        "base_needle_hits": a_hits,
        "cand_needle_hits": b_hits,
        "base_needle_recall": (a_hits / n_needles) if n_needles else 0.0,
        "cand_needle_recall": (b_hits / n_needles) if n_needles else 0.0,
        "base_distractor_confusions": a_dist,
        "cand_distractor_confusions": b_dist,
        "first_token_pairs": tok_pairs,
        "first_token_agree_rate": (tok_agree / tok_pairs) if tok_pairs else None,
        "base_first_logprob_mean": statistics.fmean(a_lps) if a_lps else None,
        "cand_first_logprob_mean": statistics.fmean(b_lps) if b_lps else None,
        "delta_first_logprob": lp_delta,
        "delta_first_logprob_t": lp_t,
        "base_first_margin_mean": statistics.fmean(a_margins) if a_margins else None,
        "cand_first_margin_mean": statistics.fmean(b_margins) if b_margins else None,
        "delta_first_margin": m_delta,
        "delta_first_margin_t": m_t,
    }


def compare_runs(
    base_summary: dict[str, Any],
    cand_summary: dict[str, Any],
    *,
    base_label: str | None = None,
    cand_label: str | None = None,
    allow_sha_mismatch: bool = False,
) -> tuple[dict[str, Any], str]:
    """Compute paired statistical comparison and publication-ready Markdown report."""
    blabel = base_label or str(base_summary.get("label") or "base")
    clabel = cand_label or str(cand_summary.get("label") or "cand")

    base_map = {r["case_id"]: r for r in base_summary.get("records", [])}
    cand_map = {r["case_id"]: r for r in cand_summary.get("records", [])}
    common_ids = [r["case_id"] for r in base_summary.get("records", []) if r["case_id"] in cand_map]

    sha_mismatches = [
        cid for cid in common_ids
        if base_map[cid].get("prompt_sha256") != cand_map[cid].get("prompt_sha256")
    ]
    if sha_mismatches and not allow_sha_mismatch:
        raise ValueError(
            f"Refusing paired comparison across {len(sha_mismatches)} prompt_sha256 mismatch(es) "
            f"(first: {sha_mismatches[0]!r}); re-run candidate with --manifest or pass --allow-sha-mismatch."
        )
    matched_ids = [cid for cid in common_ids if cid not in set(sha_mismatches)]
    pairs = [(base_map[cid], cand_map[cid]) for cid in matched_ids]

    overall = _paired_slice_stats(pairs)
    ge256k_pairs = [(a, b) for a, b in pairs if int(a["target_tokens"]) >= 262144]
    ge500k_pairs = [(a, b) for a, b in pairs if int(a["target_tokens"]) >= 500000]
    overall_ge256k = _paired_slice_stats(ge256k_pairs)
    overall_ge500k = _paired_slice_stats(ge500k_pairs)

    # Group by phase
    phase_names = list(dict.fromkeys(a["phase"] for a, _ in pairs))
    by_phase: dict[str, dict[str, Any]] = {}
    for pname in phase_names:
        ppairs = [(a, b) for a, b in pairs if a["phase"] == pname]
        by_phase[pname] = _paired_slice_stats(ppairs)

    # Group by (target_tokens, task)
    lengths = sorted({int(a["target_tokens"]) for a, _ in pairs})
    by_length_task: dict[str, dict[str, Any]] = {}
    for ln in lengths:
        for task in TASKS:
            tpairs = [(a, b) for a, b in pairs if int(a["target_tokens"]) == ln and a["task"] == task]
            if tpairs:
                by_length_task[f"{ln // 1024}k:{task}"] = _paired_slice_stats(tpairs)

    # Depth profile across individual needle targets (includes all 4 depths of mv_niah!).
    depth_bins = ("00-20%", "20-40%", "40-60%", "60-80%", "80-100%")
    depth_table: dict[str, dict[str, dict[str, int]]] = {}
    for ln in lengths:
        ln_key = f"{ln // 1024}k"
        depth_table[ln_key] = {db: {"n": 0, "base_hit": 0, "cand_hit": 0} for db in depth_bins}
        for a, b in pairs:
            if int(a["target_tokens"]) != ln or a.get("error") or b.get("error"):
                continue
            exp = a.get("expected") or {}
            a_hits = a.get("per_needle_hits") or []
            b_hits = b.get("per_needle_hits") or []
            if a["task"] == "mv_niah":
                depths = exp.get("target_depths") or []
                for d, ah, bh in zip(depths, a_hits, b_hits):
                    bucket = depth_table[ln_key][_depth_bin(float(d))]
                    bucket["n"] += 1
                    bucket["base_hit"] += int(bool(ah))
                    bucket["cand_hit"] += int(bool(bh))
            elif a_hits and b_hits:
                bucket = depth_table[ln_key][_depth_bin(float(a["primary_depth"]))]
                bucket["n"] += 1
                bucket["base_hit"] += int(bool(a_hits[0]))
                bucket["cand_hit"] += int(bool(b_hits[0]))

    # Prefill speed comparison per phase (both C1 single-stream and Wide DP-EP aggregate).
    speed_rows: list[dict[str, Any]] = []
    b_phases = base_summary.get("phases") or {}
    c_phases = cand_summary.get("phases") or {}
    for pname in phase_names:
        bp = b_phases.get(pname) or {}
        cp = c_phases.get(pname) or {}
        mode = str(bp.get("mode") or cp.get("mode") or "")
        b_c1_tps = float(bp.get("c1_prefill_tok_s_mean") or 0.0)
        c_c1_tps = float(cp.get("c1_prefill_tok_s_mean") or 0.0)
        b_agg_tps = float(bp.get("aggregate_prefill_tok_s") or 0.0)
        c_agg_tps = float(cp.get("aggregate_prefill_tok_s") or 0.0)
        b_ttft = float(bp.get("ttft_p50_s") or 0.0)
        c_ttft = float(cp.get("ttft_p50_s") or 0.0)
        use_agg = mode == "wide_dp_ep"
        b_speed = b_agg_tps if use_agg else b_c1_tps
        c_speed = c_agg_tps if use_agg else c_c1_tps
        speedup_pct = (100.0 * (c_speed - b_speed) / b_speed) if b_speed > 0 else 0.0
        speed_rows.append(
            {
                "phase": pname,
                "mode": mode,
                "target_tokens": int(bp.get("target_tokens") or cp.get("target_tokens") or 0),
                "base_conc": int(bp.get("concurrency") or 1),
                "cand_conc": int(cp.get("concurrency") or 1),
                "n_ok": min(int(bp.get("n_ok") or 0), int(cp.get("n_ok") or 0)),
                "mean_prompt_tokens": float(bp.get("mean_prompt_tokens") or 0.0),
                "base_max_cached": int(bp.get("max_cached_tokens") or 0),
                "cand_max_cached": int(cp.get("max_cached_tokens") or 0),
                "base_ttft_p50_s": b_ttft,
                "cand_ttft_p50_s": c_ttft,
                "base_ttft_p95_s": float(bp.get("ttft_p95_s") or 0.0),
                "cand_ttft_p95_s": float(cp.get("ttft_p95_s") or 0.0),
                "base_prefill_tok_s": b_speed,
                "cand_prefill_tok_s": c_speed,
                "base_gpu_prefill_tok_s": bp.get("server_gpu_prefill_tok_s"),
                "cand_gpu_prefill_tok_s": cp.get("server_gpu_prefill_tok_s"),
                "speedup_pct": speedup_pct,
                "speedup_x": (c_speed / b_speed) if b_speed > 0 else 0.0,
            }
        )

    single_book_ge500k = sum(
        1 for a, _ in ge500k_pairs if bool(a.get("single_book")) and not bool(a.get("corpus_wrapped"))
    )
    wrapped_cases = sum(1 for a, _ in pairs if bool(a.get("corpus_wrapped")))

    report = {
        "schema_version": 1,
        "base_label": blabel,
        "cand_label": clabel,
        "n_paired_cases": len(matched_ids),
        "prompt_sha256_mismatches": len(sha_mismatches),
        "single_book_ge500k_cases": single_book_ge500k,
        "corpus_wrapped_cases": wrapped_cases,
        "base_errors": base_summary.get("overall", {}).get("n_errors", 0),
        "cand_errors": cand_summary.get("overall", {}).get("n_errors", 0),
        "base_max_cached_tokens": base_summary.get("overall", {}).get("max_cached_tokens", 0),
        "cand_max_cached_tokens": cand_summary.get("overall", {}).get("max_cached_tokens", 0),
        "overall": overall,
        "ge256k": overall_ge256k,
        "ge500k": overall_ge500k,
        "by_phase": by_phase,
        "by_length_task": by_length_task,
        "depth_profile": depth_table,
        "prefill_speed": speed_rows,
    }

    # Format concise Markdown report
    def fmt_opt(val: float | None, spec: str = "+.3f") -> str:
        return "n/a" if val is None else format(val, spec)

    lines: list[str] = [
        f"# Long-Context NIAH & Cold-Prefill Comparison: {clabel} vs {blabel}",
        "",
        f"- **Paired cases:** `{len(matched_ids)}` (`prompt_sha256` mismatches: `{len(sha_mismatches)}`, single-book `>=500k`: `{single_book_ge500k}/{len(ge500k_pairs)}`, corpus wraps: `{wrapped_cases}`)",
        f"- **HTTP / runtime errors:** `{blabel}` = `{report['base_errors']}`, `{clabel}` = `{report['cand_errors']}`",
        f"- **Cold-cache audit (max `cached_tokens`):** `{blabel}` = `{report['base_max_cached_tokens']}`, `{clabel}` = `{report['cand_max_cached_tokens']}`",
        "",
        "## 1. Headline Retrieval Accuracy & Logprob Shift",
        "",
        f"| Scope | Paired N | {blabel} Pass | {clabel} Pass | Δ (pp) | b/c (Base-only/Cand-only) | McNemar p | Needle Recall ({blabel} → {clabel}) | 1st-Tok Agree | Δ 1st-Tok Logprob | Δ Top1-Top2 Margin |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for scope_name, st in (
        ("All lengths", overall),
        (">= 256k", overall_ge256k),
        (">= 500k", overall_ge500k),
    ):
        if st["n_paired"] == 0:
            continue
        lines.append(
            f"| {scope_name} | {st['n_paired']} | "
            f"{st['base_pass']}/{st['n_paired']} ({100*st['base_rate']:.1f}%) | "
            f"{st['cand_pass']}/{st['n_paired']} ({100*st['cand_rate']:.1f}%) | "
            f"{st['delta_pp']:+.2f} | {st['base_pass_cand_fail']}/{st['base_fail_cand_pass']} | "
            f"{st['mcnemar_p']:.4f} | "
            f"{100*st['base_needle_recall']:.1f}% → {100*st['cand_needle_recall']:.1f}% ({st['needle_total']} needles) | "
            f"{fmt_opt(None if st['first_token_agree_rate'] is None else 100*st['first_token_agree_rate'], '.1f')}% | "
            f"{fmt_opt(st['delta_first_logprob'], '+.4f')} | "
            f"{fmt_opt(st['delta_first_margin'], '+.4f')} |"
        )

    lines.extend(
        [
            "",
            "## 2. Retrieval by Phase (Length × Execution Mode)",
            "",
            f"| Phase | Paired N | {blabel} Pass | {clabel} Pass | Δ (pp) | b/c | McNemar p | Needle Recall | 1st-Tok Agree | Δ Logprob | Δ Margin |",
            "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
        ]
    )
    for pname in phase_names:
        st = by_phase[pname]
        lines.append(
            f"| `{pname}` | {st['n_paired']} | "
            f"{st['base_pass']}/{st['n_paired']} ({100*st['base_rate']:.1f}%) | "
            f"{st['cand_pass']}/{st['n_paired']} ({100*st['cand_rate']:.1f}%) | "
            f"{st['delta_pp']:+.2f} | {st['base_pass_cand_fail']}/{st['base_fail_cand_pass']} | "
            f"{st['mcnemar_p']:.4f} | "
            f"{100*st['base_needle_recall']:.1f}% → {100*st['cand_needle_recall']:.1f}% | "
            f"{fmt_opt(None if st['first_token_agree_rate'] is None else 100*st['first_token_agree_rate'], '.1f')}% | "
            f"{fmt_opt(st['delta_first_logprob'], '+.4f')} | "
            f"{fmt_opt(st['delta_first_margin'], '+.4f')} |"
        )

    lines.extend(
        [
            "",
            "## 3. Retrieval by Length × Task Type (Including Distractor Confusions)",
            "",
            f"| Length : Task | Paired N | {blabel} Pass | {clabel} Pass | Δ (pp) | b/c | McNemar p | Needle Recall | Distractor Confusions ({blabel} / {clabel}) |",
            "|---|---:|---:|---:|---:|---:|---:|---|---:|",
        ]
    )
    for key, st in by_length_task.items():
        lines.append(
            f"| `{key}` | {st['n_paired']} | "
            f"{st['base_pass']}/{st['n_paired']} ({100*st['base_rate']:.1f}%) | "
            f"{st['cand_pass']}/{st['n_paired']} ({100*st['cand_rate']:.1f}%) | "
            f"{st['delta_pp']:+.2f} | {st['base_pass_cand_fail']}/{st['base_fail_cand_pass']} | "
            f"{st['mcnemar_p']:.4f} | "
            f"{100*st['base_needle_recall']:.1f}% → {100*st['cand_needle_recall']:.1f}% | "
            f"{st['base_distractor_confusions']} / {st['cand_distractor_confusions']} |"
        )

    lines.extend(
        [
            "",
            "## 4. Needle Recall by Depth Bucket",
            "",
            "| Length | 00-20% | 20-40% | 40-60% | 60-80% | 80-100% |",
            "|---|---|---|---|---|---|",
        ]
    )
    for ln in lengths:
        ln_key = f"{ln // 1024}k"
        cells = []
        for db in depth_bins:
            bkt = depth_table[ln_key][db]
            if bkt["n"] == 0:
                cells.append("—")
            else:
                cells.append(f"{bkt['base_hit']}→{bkt['cand_hit']}/{bkt['n']}")
        lines.append(f"| `{ln_key}` | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## 5. Cold Prefill Speed (TTFT and Cold Prefill tok/s)",
            "",
            f"| Phase | Mode | Conc ({blabel}/{clabel}) | Mean Prompt Tok | {blabel} TTFT p50/p95 (s) | {clabel} TTFT p50/p95 (s) | {blabel} Cold Prefill tok/s | {clabel} Cold Prefill tok/s | Speedup |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in speed_rows:
        lines.append(
            f"| `{row['phase']}` | `{row['mode']}` | {row['base_conc']}/{row['cand_conc']} | "
            f"{row['mean_prompt_tokens']:,.0f} | "
            f"{row['base_ttft_p50_s']:.2f} / {row['base_ttft_p95_s']:.2f} | "
            f"{row['cand_ttft_p50_s']:.2f} / {row['cand_ttft_p95_s']:.2f} | "
            f"{row['base_prefill_tok_s']:,.0f} | "
            f"{row['cand_prefill_tok_s']:,.0f} | "
            f"{row['speedup_pct']:+.1f}% ({row['speedup_x']:.2f}×) |"
        )

    return report, "\n".join(lines) + "\n"


def run_self_test() -> None:
    """Run an end-to-end loopback mock-server self-test covering calibration, SSE, grading, and compare."""
    import http.server
    import tempfile

    # Create synthetic multi-paragraph literary test corpus (distinct non-repeating paragraphs).
    rng_txt = random.Random(12345)
    words = [
        "parliament", "carriage", "harbour", "manuscript", "candlelight", "cathedral",
        "merchant", "expedition", "correspondence", "governor", "chronicle", "observatory",
        "meadow", "stonework", "voyage", "committee", "tapestry", "library", "lantern", "bridge",
    ]
    paragraphs = []
    for p_idx in range(900):
        sent = " ".join(rng_txt.choices(words, k=36))
        paragraphs.append(f"Paragraph {p_idx:04d}. {sent.capitalize()}.")
    mock_book_text = "\n\n".join(paragraphs)

    class MockState:
        def __init__(self, *, degrade_mk: bool = False, speed_factor: float = 1.0):
            self.degrade_mk = degrade_mk
            self.speed_factor = speed_factor
            self.prefill_tokens_total = 0
            self.prefill_gpu_ns_total = 0
            self.requests_completed = 0
            self.narrow_to_wide = 0

    def extract_mock_answer(prompt: str, *, degrade_mk: bool) -> tuple[str, float, float]:
        # Parse the embedded needle(s) straight from the prompt to simulate an accurate server.
        m_s = re.search(r"registered to the ([^\n]+? Archive) is (\d{4}-\d{4})\.", prompt)
        if m_s and "verification code registered to" in prompt:
            return m_s.group(2), -0.02, 5.5

        m_mk_q = re.search(r"registered specifically to the ([a-z]+ [a-z]+)\?", prompt)
        if m_mk_q:
            tkey = m_mk_q.group(1)
            entries = re.findall(r"serial code registered to the ([a-z]+ [a-z]+) is (\d{7})\.", prompt)
            if degrade_mk and len(entries) >= 2:
                # Deliberately return a distractor code to test distractor confusion & McNemar detection.
                for k, v in entries:
                    if k != tkey:
                        return v, -0.65, 0.8
            for k, v in entries:
                if k == tkey:
                    return v, -0.04, 4.8

        m_mv_q = re.search(r"four 6-digit pass numbers for the ([a-z]+ [a-z]+)", prompt)
        if m_mv_q:
            tkey = m_mv_q.group(1)
            vals = re.findall(rf"authorized pass number for the {re.escape(tkey)} is (\d{{6}})\.", prompt)
            return ", ".join(vals), -0.03, 5.1

        m_prose = re.search(r"instructing her to keep it ([^\.]+?) until the ", prompt)
        if m_prose:
            return m_prose.group(1), -0.05, 4.2

        return "unknown", -2.0, 0.1

    def make_handler(state: MockState):
        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _write_chunk(self, payload: bytes) -> None:
                self.wfile.write(f"{len(payload):x}\r\n".encode("ascii") + payload + b"\r\n")
                self.wfile.flush()

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    payload = {
                        "object": "list",
                        "data": [{"id": "DeepSeek-V4.1-Flash", "root": "mock-dsv41", "max_model_len": 1048576}],
                    }
                    raw = json.dumps(payload).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if self.path == "/metrics":
                    text = (
                        f"flare_prefill_tokens_total {state.prefill_tokens_total}\n"
                        f"flare_requests_completed_total {state.requests_completed}\n"
                        "flare_requests_failed_total 0\n"
                        "flare_dp_ep_narrow_mode 1\n"
                        "flare_dp_ep_narrow_policy_max_lanes 8\n"
                        f'flare_dp_ep_mode_transitions_total{{transition="narrow_to_wide"}} {state.narrow_to_wide}\n'
                        f'flare_graph_gpu_nanoseconds_total{{kind="prefill"}} {state.prefill_gpu_ns_total}\n'
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(text)))
                    self.end_headers()
                    self.wfile.write(text)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/v1/messages/count_tokens":
                    msg = body["messages"][0]["content"]
                    # Deterministic mock tokenizer: ~4.0 chars/token.
                    toks = max(1, len(msg) // 4)
                    raw = json.dumps({"input_tokens": toks}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                if self.path == "/v1/chat/completions":
                    prompt = body["messages"][0]["content"]
                    ptoks = max(1, len(prompt) // 4)
                    effort = body.get("reasoning_effort", "none")
                    ans, lp, margin = extract_mock_answer(prompt, degrade_mk=state.degrade_mk)
                    # Simulate prefill duration scaled by speed_factor.
                    dur = 0.015 / state.speed_factor
                    time.sleep(dur)
                    state.prefill_tokens_total += ptoks
                    state.prefill_gpu_ns_total += int(dur * 1e9)
                    state.requests_completed += 1

                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("x-request-id", f"mock-{state.requests_completed}")
                    self.end_headers()

                    # Send a keepalive comment first and split a JSON line across two chunks
                    # to exercise real HTTP/1.1 chunked SSE reassembly.
                    self._write_chunk(b": keepalive\n\n")

                    if effort != "none":
                        rchunk = {
                            "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": "Checking text..."}, "finish_reason": None}]
                        }
                        self._write_chunk(f"data: {json.dumps(rchunk)}\n\n".encode())
                        lp_r = {
                            "choices": [{"index": 0, "delta": {}, "logprobs": {"content": [{"token": "</think>", "logprob": -0.01, "top_logprobs": [{"token": "</think>", "logprob": -0.01}, {"token": " ", "logprob": -5.0}]}]}, "finish_reason": None}]
                        }
                        self._write_chunk(f"data: {json.dumps(lp_r)}\n\n".encode())

                    cchunk = {
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ans}, "finish_reason": None}]
                    }
                    cbytes = f"data: {json.dumps(cchunk)}\n\n".encode()
                    mid = max(1, len(cbytes) // 2)
                    self._write_chunk(cbytes[:mid])
                    self._write_chunk(cbytes[mid:])
                    lpchunk = {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {},
                                "logprobs": {
                                    "content": [
                                        {
                                            "token": ans.split()[0] if ans.split() else ans,
                                            "logprob": lp,
                                            "top_logprobs": [
                                                {"token": ans.split()[0] if ans.split() else ans, "logprob": lp},
                                                {"token": "ALT", "logprob": lp - margin},
                                            ],
                                        }
                                    ]
                                },
                                "finish_reason": "stop",
                            }
                        ]
                    }
                    self._write_chunk(f"data: {json.dumps(lpchunk)}\n\n".encode())
                    uchunk = {
                        "choices": [],
                        "usage": {
                            "prompt_tokens": ptoks,
                            "completion_tokens": max(1, len(ans.split())),
                            "total_tokens": ptoks + max(1, len(ans.split())),
                            "prompt_tokens_details": {"cached_tokens": 0},
                        },
                    }
                    self._write_chunk(f"data: {json.dumps(uchunk)}\n\n".encode())
                    self._write_chunk(b"data: [DONE]\n\n")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                    return

                self.send_response(404)
                self.end_headers()

        return Handler

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        book_path = tmp / "mock_book.txt"
        book_path.write_text(mock_book_text, encoding="utf-8")

        base_state = MockState(degrade_mk=False, speed_factor=1.0)
        cand_state = MockState(degrade_mk=True, speed_factor=1.35)
        srv_base = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(base_state))
        srv_cand = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cand_state))
        t_base = threading.Thread(target=srv_base.serve_forever, daemon=True)
        t_cand = threading.Thread(target=srv_cand.serve_forever, daemon=True)
        t_base.start()
        t_cand.start()
        try:
            base_url = f"http://127.0.0.1:{srv_base.server_address[1]}"
            cand_url = f"http://127.0.0.1:{srv_cand.server_address[1]}"

            base_dir = tmp / "arm_base"
            cand_dir = tmp / "arm_cand"
            base_args = argparse.Namespace(
                url=base_url,
                out_dir=str(base_dir),
                label="mock-8bit",
                profile="smoke",
                lengths="8192,16384,24576,32768",
                seed=7,
                wide_concurrency=4,
                skip_wide=True,
                skip_thinking=True,
                manifest=None,
                resume=False,
                corpus_cache=None,
                corpus_file=str(book_path),
                corpus_dir=None,
                model=None,
                api_key=None,
                timeout=30.0,
                top_logprobs=5,
                no_count_tokens=False,
                chars_per_token=4.0,
            )
            base_sum = run_benchmark(base_args)
            assert base_sum["overall"]["n_passed"] == 4, base_sum["overall"]
            assert base_sum["overall"]["max_cached_tokens"] == 0

            cand_args = dataclasses.replace(base_args) if dataclasses.is_dataclass(base_args) else argparse.Namespace(**vars(base_args))
            cand_args.url = cand_url
            cand_args.out_dir = str(cand_dir)
            cand_args.label = "mock-w4a4"
            cand_args.manifest = str(base_dir / "manifest.json")
            cand_sum = run_benchmark(cand_args)
            assert cand_sum["overall"]["n_passed"] == 3, cand_sum["overall"]

            comp, md = compare_runs(base_sum, cand_sum)
            assert comp["n_paired_cases"] == 4
            assert comp["prompt_sha256_mismatches"] == 0
            assert comp["overall"]["base_pass_cand_fail"] == 1
            assert comp["overall"]["cand_distractor_confusions"] == 1
            assert comp["overall"]["delta_first_margin"] < 0
            print("SELF-TEST OK: calibration, streaming SSE + keepalives, 4 tasks, manifest pairing, and compare verified.")
            print(md.splitlines()[0])
        finally:
            srv_base.shutdown()
            srv_cand.shutdown()
            srv_base.server_close()
            srv_cand.server_close()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")

    p_prep = sub.add_parser("prepare-corpus", help="Download and SHA-256 verify the pinned PG-19 test book corpus.")
    p_prep.add_argument("--corpus-cache", type=str, default=None, help="Directory to cache downloaded PG-19 books.")
    p_prep.add_argument("--num-books", type=int, default=None, help="Optional limit on number of pinned books to fetch.")

    p_run = sub.add_parser("run", help="Run the long-context NIAH + cold-prefill speed suite against a live server.")
    p_run.add_argument("--url", type=str, default="http://127.0.0.1:18367", help="Flare server base URL.")
    p_run.add_argument("--out-dir", type=str, required=True, help="Output directory for manifest.json, results.jsonl, summary.json.")
    p_run.add_argument("--label", type=str, required=True, help="Arm label (e.g., 8bit-1711Z or w4a4-pfx).")
    p_run.add_argument("--profile", choices=("smoke", "quick", "full"), default="full", help="Benchmark profile.")
    p_run.add_argument("--lengths", type=str, default=None, help="Optional comma-separated custom target token lengths.")
    p_run.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed for needles and book offsets.")
    p_run.add_argument("--wide-concurrency", type=int, default=None, help="Concurrency for Wide DP-EP phases (default: auto from /metrics).")
    p_run.add_argument("--skip-wide", action="store_true", help="Skip Wide DP-EP concurrent phases.")
    p_run.add_argument("--skip-thinking", action="store_true", help="Skip Thinking-ON C1 check phase.")
    p_run.add_argument("--manifest", type=str, default=None, help="Path to baseline manifest.json for byte-identical paired prompts.")
    p_run.add_argument("--resume", action="store_true", help="Resume an interrupted run from existing results.jsonl.")
    p_run.add_argument("--corpus-cache", type=str, default=None, help="Directory for cached PG-19 books.")
    p_run.add_argument("--corpus-file", type=str, default=None, help="Optional local UTF-8 book file instead of PG-19.")
    p_run.add_argument("--corpus-dir", type=str, default=None, help="Optional directory of local UTF-8 .txt/.md books.")
    p_run.add_argument("--model", type=str, default=None, help="Override served model id (default: first id from /v1/models).")
    p_run.add_argument("--api-key", type=str, default=None, help="Optional Bearer / x-api-key serving credential.")
    p_run.add_argument("--timeout", type=float, default=1800.0, help="Per-request HTTP socket timeout in seconds.")
    p_run.add_argument("--top-logprobs", type=int, default=5, help="Number of top logprobs per generated token (0 disables).")
    p_run.add_argument("--no-count-tokens", action="store_true", help="Skip /v1/messages/count_tokens calibration.")
    p_run.add_argument("--chars-per-token", type=float, default=4.15, help="Initial chars/token estimate for calibration.")

    p_cmp = sub.add_parser("compare", help="Generate paired statistical & prefill-speed comparison between two runs.")
    p_cmp.add_argument("--base", type=str, required=True, help="Baseline arm directory or summary.json (e.g., 8-bit 1711Z).")
    p_cmp.add_argument("--cand", type=str, required=True, help="Candidate arm directory or summary.json (e.g., W4A4 pfx).")
    p_cmp.add_argument("--base-label", type=str, default=None, help="Override baseline label in tables.")
    p_cmp.add_argument("--cand-label", type=str, default=None, help="Override candidate label in tables.")
    p_cmp.add_argument("--out", type=str, default=None, help="Optional Markdown output path.")
    p_cmp.add_argument("--json-out", type=str, default=None, help="Optional JSON comparison output path.")
    p_cmp.add_argument(
        "--allow-sha-mismatch",
        action="store_true",
        help="Exclude prompt_sha256-mismatched cases instead of failing closed.",
    )

    sub.add_parser("self-test", help="Run loopback mock-server end-to-end self-test.")
    parser.add_argument("--self-test", action="store_true", help="Alias for `self-test` subcommand.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test or args.command == "self-test":
        run_self_test()
        return 0

    if args.command == "prepare-corpus":
        books = load_corpus(
            corpus_cache=Path(args.corpus_cache) if args.corpus_cache else None,
            num_books=args.num_books,
        )
        print(
            f"Prepared {len(books)} verified PG-19 test books ({sum(len(b.text) for b in books):,} chars) "
            f"in {Path(args.corpus_cache) if args.corpus_cache else default_corpus_cache_dir()}"
        )
        return 0

    if args.command == "run":
        run_benchmark(args)
        return 0

    if args.command == "compare":
        base_sum = _load_summary(Path(args.base))
        cand_sum = _load_summary(Path(args.cand))
        report, md = compare_runs(
            base_sum,
            cand_sum,
            base_label=args.base_label,
            cand_label=args.cand_label,
            allow_sha_mismatch=args.allow_sha_mismatch,
        )
        if args.out:
            Path(args.out).write_text(md, encoding="utf-8")
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(md)
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
