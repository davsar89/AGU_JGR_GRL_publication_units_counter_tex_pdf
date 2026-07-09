#!/usr/bin/env python3
"""Estimate AGU publication units (PU) from LaTeX or PDF manuscripts.

AGU uses::

    PU = counted words / 500 + figures + tables

The LaTeX path understands the 2019 and 2025 AGU templates.  The PDF path
requires PyMuPDF and uses page geometry so that published-article sidebars,
running heads, figure artwork, table cells, and references are not treated as
manuscript prose.
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass, field
import io
import math
import os
import re
from typing import Iterable


WORDS_PER_PU = 500

JOURNALS = {
    "grl": ("Geophysical Research Letters", "hard", 12),
    "jgr": ("JGR research article", "threshold", 25),
    "commentary": ("AGU Commentary", "hard", 6),
    "frontier": ("GRL Frontier article", "hard", 19),
}

EXCLUDED_SECTION_TITLES = {
    "plain language summary",
    "open research",
    "open research section",
    "open research statement",
    "data availability",
    "data availability statement",
    "availability statement",
    "supporting information",
    "supporting information statement",
}

PLS_ENVIRONMENTS = ("plainlanguagesummary", "plain_language_summary")
EXCLUDED_ENVIRONMENTS = ("keypoints", "keywords", "supportinginformation")

CITE_ROOTS = [
    "citeyearpar", "citeyear", "citeauthor", "citealp", "citealt",
    "citeA", "citep", "citet", "cite", "Citep", "Citet",
    "parencite", "textcite", "autocite", "citenum",
]

MATH_PLACEHOLDER = "matheqword"
DISPLAY_MATH_ENVS = (
    "equation", "align", "eqnarray", "gather", "multline",
    "displaymath", "flalign", "alignat",
)
ROW_MATH_ENVS = {"align", "eqnarray", "gather", "flalign", "alignat"}


@dataclass
class CountResult:
    words: int
    figures: int
    tables: int
    source_kind: str
    word_min: int | None = None
    word_max: int | None = None
    confidence: str = "high"
    warnings: list[str] = field(default_factory=list)
    details: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.word_min is None:
            self.word_min = self.words
        if self.word_max is None:
            self.word_max = self.words
        self.words = max(0, int(self.words))
        self.word_min = max(0, int(self.word_min))
        self.word_max = max(self.word_min, int(self.word_max))

    @property
    def total_pu(self) -> float:
        return self.words / WORDS_PER_PU + self.figures + self.tables

    @property
    def min_pu(self) -> float:
        return self.word_min / WORDS_PER_PU + self.figures + self.tables

    @property
    def max_pu(self) -> float:
        return self.word_max / WORDS_PER_PU + self.figures + self.tables


# ---------------------------------------------------------------------------
# Generic text / brace helpers
# ---------------------------------------------------------------------------


def count_tokens(text: str) -> int:
    """Count whitespace-delimited tokens containing a Unicode letter/digit."""
    return sum(
        1 for token in re.split(r"\s+", text)
        if token and any(ch.isalnum() for ch in token)
    )


def _match_brace(text: str, i: int) -> int:
    """Return the index after the brace matching ``text[i] == '{'``."""
    depth = 0
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return len(text)


def _find_bracket(text: str, i: int) -> int:
    """Return the index after a balanced optional argument."""
    depth = 0
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == "[":
            depth += 1
        elif text[i] == "]":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return len(text)


def strip_comments(text: str) -> str:
    """Strip TeX comments, respecting escaped percent signs."""
    out: list[str] = []
    for line in text.splitlines(keepends=True):
        cut = None
        for i, char in enumerate(line):
            if char != "%":
                continue
            slashes = 0
            j = i - 1
            while j >= 0 and line[j] == "\\":
                slashes += 1
                j -= 1
            if slashes % 2 == 0:
                cut = i
                break
        if cut is None:
            out.append(line)
        else:
            ending = "\n" if line.endswith("\n") else ""
            out.append(line[:cut] + ending)
    return "".join(out)


def read_tex(path: str, _seen: set[str] | None = None) -> str:
    """Read TeX and recursively expand active ``input/include`` commands."""
    if _seen is None:
        _seen = set()
    path = os.path.abspath(path)
    canonical = os.path.realpath(path)
    if canonical in _seen:
        return ""
    _seen.add(canonical)
    with open(path, encoding="utf-8", errors="replace") as handle:
        text = strip_comments(handle.read())
    base = os.path.dirname(path)

    def repl(match: re.Match[str]) -> str:
        name = match.group(1).strip()
        if not os.path.splitext(name)[1]:
            name += ".tex"
        candidate = name if os.path.isabs(name) else os.path.join(base, name)
        if not os.path.isfile(candidate):
            return ""
        return "\n" + read_tex(candidate, _seen) + "\n"

    return re.sub(r"\\(?:input|include)\s*\{([^}]*)\}", repl, text)


def _document_body(text: str) -> str:
    match = re.search(
        r"\\begin\{document\}(.*)\\end\{document\}", text, re.DOTALL
    )
    return match.group(1) if match else text


def strip_command_with_arg(
    text: str, commands: Iterable[str], nargs: int = 1
) -> str:
    """Remove a command, optional argument, and up to ``nargs`` brace args."""
    for command in commands:
        pattern = re.compile(r"\\" + re.escape(command) + r"\b")
        out: list[str] = []
        pos = 0
        for match in pattern.finditer(text):
            if match.start() < pos:
                continue
            out.append(text[pos:match.start()])
            j = match.end()
            while j < len(text) and text[j] in " \t":
                j += 1
            if j < len(text) and text[j] == "[":
                j = _find_bracket(text, j)
            for _ in range(nargs):
                while j < len(text) and text[j] in " \t\r\n":
                    j += 1
                if j < len(text) and text[j] == "{":
                    j = _match_brace(text, j)
                else:
                    break
            pos = j
        out.append(text[pos:])
        text = "".join(out)
    return text


def keep_arg_of_command(text: str, commands: Iterable[str]) -> str:
    """Replace ``command{visible text}`` with its visible argument."""
    for command in commands:
        pattern = re.compile(r"\\" + re.escape(command) + r"\b\s*")
        changed = True
        while changed:
            changed = False
            out: list[str] = []
            pos = 0
            for match in pattern.finditer(text):
                if match.start() < pos:
                    continue
                j = match.end()
                if j < len(text) and text[j] == "{":
                    end = _match_brace(text, j)
                    out.append(text[pos:match.start()])
                    out.append(" " + text[j + 1:end - 1] + " ")
                    pos = end
                    changed = True
            out.append(text[pos:])
            text = "".join(out)
    return text


def remove_environment(text: str, environment: str) -> str:
    pattern = re.compile(
        r"\\begin\{" + re.escape(environment) + r"\*?\}.*?"
        r"\\end\{" + re.escape(environment) + r"\*?\}",
        re.DOTALL | re.IGNORECASE,
    )
    return pattern.sub(" ", text)


def _plain_section_title(title: str) -> str:
    title = re.sub(r"\\[A-Za-z@]+\*?", " ", title)
    title = title.replace("{", " ").replace("}", " ").replace("~", " ")
    return " ".join(title.lower().split())


def remove_named_sections(text: str, titles: Iterable[str]) -> str:
    """Remove named sections without swallowing acknowledgments/appendices."""
    wanted = {_plain_section_title(title) for title in titles}
    ranges: list[tuple[int, int]] = []
    section_re = re.compile(r"\\section\*?\s*\{")
    terminator_re = re.compile(
        r"\\section\*?\s*\{|"
        r"\\acknowledg(?:e)?ments\b|"
        r"\\appendix\b|"
        r"\\bibliography\b|"
        r"\\printbibliography\b|"
        r"\\end\{document\}",
        re.IGNORECASE,
    )
    for match in section_re.finditer(text):
        brace = text.find("{", match.start(), match.end() + 1)
        if brace == -1:
            continue
        end_title = _match_brace(text, brace)
        title = _plain_section_title(text[brace + 1:end_title - 1])
        if title not in wanted:
            continue
        stop_match = terminator_re.search(text, end_title)
        stop = stop_match.start() if stop_match else len(text)
        ranges.append((match.start(), stop))
    for start, stop in reversed(ranges):
        text = text[:start] + " " + text[stop:]
    return text


def strip_excluded_structures(text: str, include_pls: bool = False) -> str:
    for environment in EXCLUDED_ENVIRONMENTS:
        text = remove_environment(text, environment)
    if not include_pls:
        for environment in PLS_ENVIRONMENTS:
            text = remove_environment(text, environment)
    titles = set(EXCLUDED_SECTION_TITLES)
    if include_pls:
        titles.discard("plain language summary")
    return remove_named_sections(text, titles)


# ---------------------------------------------------------------------------
# LaTeX floats, mathematics, and citations
# ---------------------------------------------------------------------------


def extract_caption(environment_body: str) -> str:
    captions: list[str] = []
    for match in re.finditer(r"\\caption\b\s*", environment_body):
        j = match.end()
        if j < len(environment_body) and environment_body[j] == "[":
            j = _find_bracket(environment_body, j)
        while j < len(environment_body) and environment_body[j].isspace():
            j += 1
        if j < len(environment_body) and environment_body[j] == "{":
            end = _match_brace(environment_body, j)
            captions.append(environment_body[j + 1:end - 1])
    return " ".join(captions)


FLOAT_ENVS = (
    "figure", "table", "sidewaysfigure", "sidewaystable",
    "wrapfigure", "longtable",
)


def _float_source(text: str, include_pls: bool = False) -> str:
    text = _document_body(strip_comments(text))
    text = strip_excluded_structures(text, include_pls=include_pls)
    text = remove_environment(text, "thebibliography")
    text = remove_environment(text, "references")
    return text


def count_floats(text: str, include_pls: bool = False) -> tuple[int, int]:
    text = _float_source(text, include_pls=include_pls)
    figures = len(re.findall(r"\\begin\{figure\*?\}", text))
    figures += len(re.findall(
        r"\\begin\{(?:sidewaysfigure|wrapfigure)\*?\}", text
    ))
    tables = len(re.findall(r"\\begin\{table\*?\}", text))
    tables += len(re.findall(
        r"\\begin\{(?:sidewaystable|longtable)\*?\}", text
    ))
    return figures, tables


def replace_floats_with_captions(text: str) -> str:
    for environment in FLOAT_ENVS:
        pattern = re.compile(
            r"\\begin\{" + environment + r"\*?\}(.*?)"
            r"\\end\{" + environment + r"\*?\}",
            re.DOTALL,
        )
        text = pattern.sub(
            lambda match: " " + extract_caption(match.group(1)) + " ", text
        )
    return text


def _extract_cite_commands(text: str) -> str:
    roots = sorted(CITE_ROOTS, key=len, reverse=True)
    pattern = re.compile(
        r"\\(?:" + "|".join(roots) + r")\*?(?![A-Za-z@])"
    )
    commands: list[str] = []
    for match in pattern.finditer(text):
        start, j = match.start(), match.end()
        for _ in range(2):
            k = j
            while k < len(text) and text[k] in " \t":
                k += 1
            if k < len(text) and text[k] == "[":
                j = _find_bracket(text, k)
            else:
                break
        while j < len(text) and text[j].isspace():
            j += 1
        if j < len(text) and text[j] == "{":
            j = _match_brace(text, j)
        commands.append(text[start:j])
    return " ".join(commands)


def _math_rows(body: str) -> int:
    rows = re.split(r"(?<!\\)\\\\(?:\[[^]]*\])?", body)
    return max(1, sum(bool(re.search(r"[A-Za-z0-9]", row)) for row in rows))


def replace_math(text: str, words_per_eq: int = 1) -> tuple[str, int, int]:
    """Replace math spans with placeholders and return display/inline counts."""
    counts = {"display": 0, "inline": 0}

    for environment in DISPLAY_MATH_ENVS:
        pattern = re.compile(
            r"\\begin\{" + environment + r"\*?\}(.*?)"
            r"\\end\{" + environment + r"\*?\}",
            re.DOTALL,
        )

        def replace_environment(match: re.Match[str], env: str = environment) -> str:
            amount = _math_rows(match.group(1)) if env in ROW_MATH_ENVS else 1
            counts["display"] += amount
            token = (" " + MATH_PLACEHOLDER) * (amount * words_per_eq)
            return " " + _extract_cite_commands(match.group(0)) + token + " "

        text = pattern.sub(replace_environment, text)

    def replace_display(match: re.Match[str]) -> str:
        counts["display"] += 1
        token = (" " + MATH_PLACEHOLDER) * words_per_eq
        return " " + _extract_cite_commands(match.group(0)) + token + " "

    def replace_inline(match: re.Match[str]) -> str:
        counts["inline"] += 1
        token = (" " + MATH_PLACEHOLDER) * words_per_eq
        return " " + _extract_cite_commands(match.group(0)) + token + " "

    text = re.sub(r"\\\[.*?\\\]", replace_display, text, flags=re.DOTALL)
    text = re.sub(r"\\\(.*?\\\)", replace_inline, text, flags=re.DOTALL)

    out: list[str] = []
    i = 0
    while i < len(text):
        if text[i] == "\\" and i + 1 < len(text):
            out.append(text[i:i + 2])
            i += 2
            continue
        if text[i] != "$":
            out.append(text[i])
            i += 1
            continue
        display = i + 1 < len(text) and text[i + 1] == "$"
        delimiter = "$$" if display else "$"
        start = i + len(delimiter)
        j = start
        while j < len(text):
            if text[j] == "\\":
                j += 2
                continue
            if text.startswith(delimiter, j):
                break
            j += 1
        span = text[start:j]
        i = min(len(text), j + len(delimiter))
        key = "display" if display else "inline"
        counts[key] += 1
        token = (" " + MATH_PLACEHOLDER) * words_per_eq
        out.append(" " + _extract_cite_commands(span) + token + " ")
    return "".join(out), counts["display"], counts["inline"]


def extract_bibitem_labels(text: str) -> dict[str, str]:
    labels: dict[str, str] = {}
    pattern = re.compile(r"\\bibitem\s*")
    text = strip_comments(text)
    for match in pattern.finditer(text):
        j = match.end()
        label = ""
        if j < len(text) and text[j] == "[":
            end = _find_bracket(text, j)
            label = text[j + 1:end - 1]
            j = end
        while j < len(text) and text[j].isspace():
            j += 1
        if j < len(text) and text[j] == "{":
            end = _match_brace(text, j)
            key = text[j + 1:end - 1].strip()
            if key and label:
                labels[key] = label
    return labels


def _label_word_count(label: str) -> int:
    citeauthoryear = re.search(r"\\citeauthoryear\s*", label)
    if citeauthoryear:
        arguments: list[str] = []
        j = citeauthoryear.end()
        while len(arguments) < 3:
            while j < len(label) and label[j].isspace():
                j += 1
            if j >= len(label) or label[j] != "{":
                break
            end = _match_brace(label, j)
            arguments.append(label[j + 1:end - 1])
            j = end
        if len(arguments) >= 2:
            label = arguments[0] + " " + arguments[-1]
    label = label.replace("~", " ")
    label = re.sub(r"\\[A-Za-z@]+\*?", " ", label)
    label = re.sub(r"[{}()]", " ", label)
    return max(1, count_tokens(label))


def process_citations(
    text: str,
    words_per_cite: int | None,
    labels: dict[str, str] | None = None,
) -> tuple[str, int, int, int, int]:
    """Replace citations and return key/resolution counts and uncertainty."""
    labels = labels or {}
    roots = sorted(CITE_ROOTS, key=len, reverse=True)
    pattern = re.compile(
        r"\\(?:" + "|".join(roots) + r")\*?(?![A-Za-z@])"
    )
    out: list[str] = []
    pos = 0
    total_keys = resolved = 0
    low_delta = high_delta = 0
    for match in pattern.finditer(text):
        if match.start() < pos:
            continue
        out.append(text[pos:match.start()])
        j = match.end()
        notes: list[str] = []
        for _ in range(2):
            k = j
            while k < len(text) and text[k] in " \t":
                k += 1
            if k < len(text) and text[k] == "[":
                end = _find_bracket(text, k)
                notes.append(text[k + 1:end - 1])
                j = end
            else:
                break
        while j < len(text) and text[j].isspace():
            j += 1
        keys: list[str] = []
        if j < len(text) and text[j] == "{":
            end = _match_brace(text, j)
            keys = [key.strip() for key in text[j + 1:end - 1].split(",")]
            keys = [key for key in keys if key]
            j = end
        total_keys += len(keys)
        point = 0
        for key in keys:
            if words_per_cite is not None:
                amount = words_per_cite
            elif key in labels:
                amount = _label_word_count(labels[key])
                resolved += 1
            else:
                amount = 2
                high_delta += 2
            point += amount
        out.append(" " + " ".join(notes) + " " + ("citetoken " * point))
        pos = j
    out.append(text[pos:])
    return "".join(out), total_keys, resolved, low_delta, high_delta


def _remove_references(text: str) -> str:
    text = remove_environment(text, "thebibliography")
    text = remove_environment(text, "references")
    text = strip_command_with_arg(text, ("bibliography", "bibliographystyle"))
    text = strip_command_with_arg(text, ("printbibliography",), nargs=0)
    return text


def analyze_latex(
    text: str,
    include_pls: bool = False,
    words_per_cite: int | None = None,
    words_per_eq: int = 1,
    labels: dict[str, str] | None = None,
    verbose: bool = False,
) -> CountResult:
    if words_per_eq < 0:
        raise ValueError("words_per_eq must be non-negative")
    if words_per_cite is not None and words_per_cite < 0:
        raise ValueError("words_per_cite must be non-negative")

    raw = strip_comments(text)
    figures, tables = count_floats(raw, include_pls=include_pls)
    body = _document_body(raw)
    body = strip_excluded_structures(body, include_pls=include_pls)
    body = _remove_references(body)

    body = strip_command_with_arg(body, ("affiliation",), nargs=2)
    body = strip_command_with_arg(body, ("correspondingauthor",), nargs=2)
    body = strip_command_with_arg(body, ("keypoints",), nargs=3)
    body = strip_command_with_arg(body, (
        "title", "authors", "author", "authoraddr", "thanks", "keywords",
        "date", "journalname", "runningtitle", "runningauthor",
        "authorrunninghead", "titlerunninghead", "note", "annote", "remove",
    ))
    # ``affil`` is normally nested inside an already removed author command.
    body = strip_command_with_arg(body, ("affil",), nargs=1)

    body = replace_floats_with_captions(body)
    body, display_eq, inline_eq = replace_math(body, words_per_eq)
    body, cite_keys, resolved, low_delta, high_delta = process_citations(
        body, words_per_cite, labels=labels
    )

    body = strip_command_with_arg(body, (
        "ref", "eqref", "autoref", "nameref", "pageref", "cref", "Cref",
        "label", "includegraphics", "url", "nolinkurl", "usepackage",
        "documentclass", "setcounter", "vspace", "hspace", "input", "include",
        "newcommand", "renewcommand", "lstset",
    ))
    # href: remove the URL but leave the second, visible argument.
    body = strip_command_with_arg(body, ("href",), nargs=1)
    body = keep_arg_of_command(body, (
        "section", "subsection", "subsubsection", "paragraph", "textbf",
        "textit", "textrm", "textsc", "textsf", "texttt", "emph", "text",
        "mbox", "footnote", "caption", "underline", "textsuperscript",
        "textsubscript", "so", "uline", "add",
    ))
    body = re.sub(r"\\begin\{[^}]*\}", " ", body)
    body = re.sub(r"\\end\{[^}]*\}", " ", body)
    body = re.sub(r"\\item(?:\[[^]]*\])?", " ", body)
    body = re.sub(r"\\acknowledg(?:e)?ments\b", " ", body, flags=re.I)
    body = re.sub(r"\\[A-Za-z@]+\*?", " ", body)
    body = re.sub(r"\\[^A-Za-z]", " ", body)
    body = body.replace("{", " ").replace("}", " ").replace("~", " ")
    body = body.replace("&", " ")

    words = count_tokens(body)
    warnings: list[str] = []
    unresolved = cite_keys - resolved if words_per_cite is None else 0
    if unresolved:
        warnings.append(
            f"{unresolved} citation key(s) could not be resolved from a .bbl; "
            "the upper word bound allows four words per key"
        )
    if re.search(r"\\(?:if|newif|else|fi)\b", raw):
        warnings.append("TeX conditionals were found and are not expanded")

    if verbose:
        tokens = [token for token in re.split(r"\s+", body) if token]
        print("---- cleaned text preview (first 700 chars) ----")
        print(" ".join(tokens)[:700])
        print(
            f"---- citations: {cite_keys} keys ({resolved} resolved); "
            f"equations: {display_eq} display + {inline_eq} inline ----"
        )

    return CountResult(
        words=words,
        word_min=words + low_delta,
        word_max=words + high_delta,
        figures=figures,
        tables=tables,
        source_kind="LaTeX",
        confidence="high" if not warnings else "medium",
        warnings=warnings,
        details=[
            f"{display_eq + inline_eq} equations "
            f"({display_eq} display + {inline_eq} inline) counted at "
            f"{words_per_eq} word(s) each",
            f"{cite_keys} citation key(s); {resolved} resolved from bibliography labels",
            "included: abstract, text, citations, acknowledgments, captions, appendices",
            "excluded: metadata, key points, PLS, table cells, Open Research, "
            "references, supporting information",
        ],
    )


def analyze_latex_file(
    path: str,
    include_pls: bool = False,
    words_per_cite: int | None = None,
    words_per_eq: int = 1,
    verbose: bool = False,
) -> CountResult:
    raw = read_tex(path)
    label_text = raw
    bbl = os.path.splitext(path)[0] + ".bbl"
    if os.path.isfile(bbl):
        with open(bbl, encoding="utf-8", errors="replace") as handle:
            label_text += "\n" + handle.read()
    labels = extract_bibitem_labels(label_text)
    return analyze_latex(
        raw,
        include_pls=include_pls,
        words_per_cite=words_per_cite,
        words_per_eq=words_per_eq,
        labels=labels,
        verbose=verbose,
    )


def latex_word_count(
    text: str,
    include_pls: bool = False,
    words_per_cite: int = 2,
    words_per_eq: int = 1,
    verbose: bool = False,
) -> tuple[int, int, int, int]:
    """Compatibility wrapper for callers of the original helper."""
    result = analyze_latex(
        text,
        include_pls=include_pls,
        words_per_cite=words_per_cite,
        words_per_eq=words_per_eq,
        labels=extract_bibitem_labels(text),
        verbose=verbose,
    )
    # Recompute diagnostics without changing the public tuple shape.
    math_text, display_eq, inline_eq = replace_math(
        replace_floats_with_captions(
            strip_excluded_structures(_document_body(strip_comments(text)), include_pls)
        ),
        words_per_eq,
    )
    _, cite_keys, _, _, _ = process_citations(
        math_text, words_per_cite, extract_bibitem_labels(text)
    )
    return result.words, cite_keys, display_eq, inline_eq


# ---------------------------------------------------------------------------
# Coordinate-aware PDF processing
# ---------------------------------------------------------------------------


@dataclass
class PDFBlock:
    page: int
    index: int
    bbox: tuple[float, float, float, float]
    text: str
    raw: dict

    @property
    def x0(self) -> float:
        return self.bbox[0]

    @property
    def y0(self) -> float:
        return self.bbox[1]

    @property
    def x1(self) -> float:
        return self.bbox[2]

    @property
    def y1(self) -> float:
        return self.bbox[3]

    @property
    def key(self) -> tuple[int, int]:
        return self.page, self.index


CAPTION_RE = re.compile(
    r"^\s*(Figure|Fig\.?|Table)\s+([A-Za-z]*\d+[A-Za-z]?)\s*[.:]",
    re.IGNORECASE,
)
ACK_RE = re.compile(r"^\s*Acknowledg(?:e)?ments?\b", re.IGNORECASE)
REF_RE = re.compile(
    r"^\s*(References|Bibliography)\b(?:\s*$|\s*\n)", re.IGNORECASE
)
APPENDIX_RE = re.compile(r"^\s*Appendix\b", re.IGNORECASE)
PDF_EXCLUDED_HEADING_RE = re.compile(
    r"^\s*(Plain Language Summary|Open Research(?: Statement| Section)?|"
    r"Data Availability(?: Statement)?|Supporting Information)\s*:?.*$",
    re.IGNORECASE | re.DOTALL,
)
PDF_MAJOR_HEADING_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s+[A-Z]|Introduction\b|Appendix\b|"
    r"Acknowledg(?:e)?ments?\b|References\b)",
    re.IGNORECASE,
)


def _pdf_block_text(raw: dict) -> str:
    lines: list[str] = []
    for line in raw.get("lines", []):
        lines.append("".join(span.get("text", "") for span in line.get("spans", [])))
    text = "\n".join(lines)
    # Some publisher PDFs encode visual line-end hyphens in a way MuPDF's
    # dehyphenation flag cannot recognize.
    return re.sub(r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])", "", text).strip()


def _rect_overlap_ratio(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    x0 = max(first[0], second[0])
    y0 = max(first[1], second[1])
    x1 = min(first[2], second[2])
    y1 = min(first[3], second[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    intersection = (x1 - x0) * (y1 - y0)
    area = max(1.0, (first[2] - first[0]) * (first[3] - first[1]))
    return intersection / area


def _is_display_formula(block: PDFBlock, main_x: float, page_width: float) -> bool:
    if block.x0 < main_x + 45 or block.x1 - block.x0 > page_width * 0.48:
        return False
    text = block.text
    if CAPTION_RE.match(text) or len(text) > 180:
        return False
    fonts: list[str] = []
    for line in block.raw.get("lines", []):
        fonts.extend(span.get("font", "").lower() for span in line.get("spans", []))
    has_math = any("math" in font for font in fonts) or bool(
        re.search(r"[=×≈≲≥≤𝛾𝜔𝜒𝛥𝜆𝜈]", text)
    )
    long_words = re.findall(r"\b[A-Za-z]{4,}\b", text)
    return has_math and len(long_words) <= 3


def _caption_groups(
    blocks_by_page: list[list[PDFBlock]],
    main_x: float,
    page_widths: list[float],
) -> tuple[set[tuple[int, int]], set[str], set[str]]:
    included: set[tuple[int, int]] = set()
    figures: set[str] = set()
    tables: set[str] = set()
    for page_blocks, width in zip(blocks_by_page, page_widths):
        starts: list[tuple[PDFBlock, re.Match[str]]] = []
        for block in page_blocks:
            match = CAPTION_RE.match(block.text)
            if match:
                starts.append((block, match))
        starts.sort(key=lambda item: item[0].y0)
        for position, (start, match) in enumerate(starts):
            identifier = match.group(2).upper()
            if identifier.startswith("S"):
                continue
            if match.group(1).lower().startswith(("figure", "fig")):
                figures.add(identifier)
            else:
                tables.add(identifier)
            included.add(start.key)
            next_y = starts[position + 1][0].y0 if position + 1 < len(starts) else math.inf
            limit = min(start.y0 + 155, next_y - 2)
            # Wiley's two-column figure pages place captions 7+ in the left
            # column and prose in the right column. Include only the caption
            # continuation column, never all text in the vertical band.
            if start.x0 < main_x - 5:
                for candidate in page_blocks:
                    if candidate.key == start.key:
                        continue
                    if not (start.y0 - 2 <= candidate.y0 <= limit):
                        continue
                    if candidate.x0 < main_x - 5 and candidate.x1 < width * 0.58:
                        included.add(candidate.key)
    return included, figures, tables


def analyze_pdf(
    path: str,
    include_pls: bool = False,
    verbose: bool = False,
) -> CountResult:
    try:
        import pymupdf
    except ImportError as exc:  # pragma: no cover - exercised with import mocking
        raise RuntimeError(
            "PDF analysis requires PyMuPDF. Install it with "
            "`python -m pip install -r requirements.txt`."
        ) from exc

    try:
        document = pymupdf.open(path)
    except Exception as exc:
        raise RuntimeError(f"Could not open PDF: {exc}") from exc
    flags = pymupdf.TEXTFLAGS_DICT | pymupdf.TEXT_DEHYPHENATE
    blocks_by_page: list[list[PDFBlock]] = []
    page_widths: list[float] = []
    page_heights: list[float] = []
    image_rects: list[list[tuple[float, float, float, float]]] = []
    table_rects: list[list[tuple[float, float, float, float]]] = []

    for page_number, page in enumerate(document):
        page_widths.append(float(page.rect.width))
        page_heights.append(float(page.rect.height))
        raw_blocks = page.get_text("dict", flags=flags, sort=True).get("blocks", [])
        page_blocks: list[PDFBlock] = []
        for index, raw in enumerate(raw_blocks):
            if raw.get("type") != 0:
                continue
            text = _pdf_block_text(raw)
            if not text:
                continue
            page_blocks.append(PDFBlock(
                page=page_number,
                index=index,
                bbox=tuple(float(value) for value in raw["bbox"]),
                text=text,
                raw=raw,
            ))
        blocks_by_page.append(page_blocks)
        image_rects.append([
            tuple(float(value) for value in info["bbox"])
            for info in page.get_image_info(xrefs=True)
        ])
        detected_tables: list[tuple[float, float, float, float]] = []
        page_has_table_caption = any(
            re.match(r"^\s*Table\s+[A-Za-z]*\d+", block.text, re.I)
            for block in page_blocks
        )
        if page_has_table_caption:
            try:
                # PyMuPDF may print an optional-layout-package suggestion even
                # though its built-in table finder is available and sufficient.
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    finder = page.find_tables()
                detected_tables = [
                    tuple(float(value) for value in table.bbox)
                    for table in finder.tables
                ]
            except Exception:
                pass
        table_rects.append(detected_tables)

    document.close()

    if not blocks_by_page:
        raise RuntimeError("PDF contains no pages")

    all_text = "\n".join(block.text for page in blocks_by_page for block in page)
    manuscript_agu = bool(
        re.search(r"manuscript submitted to|confidential manuscript", all_text, re.I)
    )
    published_header_pages = sum(
        any(
            block.y1 < page_heights[page_number] * 0.12
            and re.search(
                r"Journal of Geophysical Research|Geophysical Research Letters",
                block.text,
                re.I,
            )
            and re.search(r"10\.1029/", block.text, re.I)
            for block in page_blocks
        )
        for page_number, page_blocks in enumerate(blocks_by_page)
    )
    published_agu = published_header_pages >= 2 and not manuscript_agu
    first_page = blocks_by_page[0] if blocks_by_page else []
    abstract_blocks = [
        block
        for block in first_page
        if re.match(r"^\s*Abstract\b", block.text, re.I)
    ]
    if abstract_blocks:
        abstract_start = min(abstract_blocks, key=lambda block: block.y0)
        main_x = abstract_start.x0
        first_body_y = abstract_start.y0
    else:
        main_x = page_widths[0] * (0.26 if published_agu else 0.08)
        first_body_y = 0.10 * page_heights[0]

    caption_keys, figure_ids, table_ids = _caption_groups(
        blocks_by_page, main_x, page_widths
    )

    # Locate reference and appendix transitions in the main text column.
    reference_location: tuple[int, float] | None = None
    appendix_locations: list[tuple[int, float]] = []
    for page_blocks in blocks_by_page:
        for block in page_blocks:
            if block.x0 < main_x - 5:
                continue
            if reference_location is None and REF_RE.match(block.text):
                reference_location = (block.page, block.y0)
            if APPENDIX_RE.match(block.text):
                appendix_locations.append((block.page, block.y0))

    appendix_after_references = None
    if reference_location:
        later = [location for location in appendix_locations if location > reference_location]
        appendix_after_references = min(later) if later else None

    selected: set[tuple[int, int]] = set(caption_keys)
    ambiguous_words = 0
    excluded_state = False
    reference_state = False
    formula_candidates: list[PDFBlock] = []

    for page_number, page_blocks in enumerate(blocks_by_page):
        width = page_widths[page_number]
        height = page_heights[page_number]
        for block in sorted(page_blocks, key=lambda item: (item.y0, item.x0)):
            if block.key in caption_keys:
                continue
            if block.y1 < height * 0.095 or block.y0 > height * 0.94:
                continue
            if block.x0 > width * 0.94:
                continue
            if any(
                _rect_overlap_ratio(block.bbox, rect) > 0.55
                for rect in image_rects[page_number]
            ):
                continue
            if any(
                _rect_overlap_ratio(block.bbox, rect) > 0.40
                for rect in table_rects[page_number]
            ):
                continue

            is_ack = bool(ACK_RE.match(block.text))
            in_main_column = block.x0 >= main_x - 5
            if is_ack:
                selected.add(block.key)
                continue

            if published_agu and not in_main_column:
                # First-page publication metadata and sidebars are excluded.
                continue
            if page_number == 0 and block.y0 < first_body_y - 2:
                continue

            if in_main_column:
                if PDF_EXCLUDED_HEADING_RE.match(block.text) and not (
                    include_pls and re.match(r"^\s*Plain Language Summary", block.text, re.I)
                ):
                    excluded_state = True
                    continue
                if REF_RE.match(block.text):
                    reference_state = True
                    excluded_state = False
                    continue
                if APPENDIX_RE.match(block.text):
                    reference_state = False
                    excluded_state = False
                elif excluded_state and PDF_MAJOR_HEADING_RE.match(block.text):
                    excluded_state = False

                location = (block.page, block.y0)
                if reference_location and location >= reference_location:
                    if not appendix_after_references or location < appendix_after_references:
                        reference_state = True
                if appendix_after_references and location >= appendix_after_references:
                    reference_state = False

                if excluded_state or reference_state:
                    continue
                selected.add(block.key)
                if _is_display_formula(block, main_x, width):
                    formula_candidates.append(block)
            elif not published_agu:
                # Unknown layouts retain central text but expose it as ambiguous.
                selected.add(block.key)
                ambiguous_words += count_tokens(block.text)

    # Include continuation blocks in a separate acknowledgment column.
    for page_blocks in blocks_by_page:
        ack_starts = [block for block in page_blocks if ACK_RE.match(block.text)]
        for start in ack_starts:
            for block in page_blocks:
                if block.y0 >= start.y0 and block.x1 < main_x - 5:
                    selected.add(block.key)

    # Collapse isolated, symbol-heavy displayed formula fragments by vertical
    # cluster. A candidate overlapping ordinary prose is left as normal text.
    formula_keys: set[tuple[int, int]] = set()
    formula_groups = 0
    for page_number in range(len(blocks_by_page)):
        candidates = [block for block in formula_candidates if block.page == page_number]
        candidates.sort(key=lambda block: block.y0)
        groups: list[list[PDFBlock]] = []
        for candidate in candidates:
            if groups and candidate.y0 <= max(item.y1 for item in groups[-1]) + 10:
                groups[-1].append(candidate)
            else:
                groups.append([candidate])
        for group in groups:
            top = min(item.y0 for item in group)
            bottom = max(item.y1 for item in group)
            overlaps_prose = any(
                block.key in selected
                and block not in group
                and block.x0 >= main_x - 5
                and min(bottom, block.y1) > max(top, block.y0) + 1
                and not _is_display_formula(block, main_x, page_widths[page_number])
                for block in blocks_by_page[page_number]
            )
            if not overlaps_prose:
                formula_keys.update(item.key for item in group)
                formula_groups += 1

    words = 0
    selected_blocks: list[PDFBlock] = []
    for page_blocks in blocks_by_page:
        for block in page_blocks:
            if block.key not in selected:
                continue
            selected_blocks.append(block)
            if block.key not in formula_keys:
                words += count_tokens(block.text)
    words += formula_groups

    # Even coordinate-aware PDFs retain small uncertainty from font encoding,
    # equation fragmentation, and caption block boundaries.
    if published_agu:
        tolerance_rate = 0.005
    elif manuscript_agu:
        tolerance_rate = 0.08
    else:
        tolerance_rate = 0.15
    extraction_tolerance = max(25, round(words * tolerance_rate))
    uncertainty = max(extraction_tolerance, ambiguous_words)
    if published_agu and abstract_blocks and reference_location is not None:
        confidence = "high"
    elif manuscript_agu:
        confidence = "medium"
    else:
        confidence = "low"
    warnings: list[str] = []
    if confidence == "low":
        warnings.append(
            "The PDF layout was not recognized as a published AGU article; "
            "manual counts or LaTeX source are recommended"
        )
    elif confidence == "medium":
        warnings.append(
            "Draft-manuscript PDF extraction has wider uncertainty than LaTeX source"
        )
    if not figure_ids and re.search(r"\bFigure\s+\d+", all_text):
        warnings.append("Figure mentions were found but numbered captions were not isolated")

    if verbose:
        layout_name = (
            "published AGU" if published_agu
            else "AGU draft manuscript" if manuscript_agu
            else "unrecognized"
        )
        print(f"[pdf] layout: {layout_name}")
        print(f"[pdf] main column begins near x={main_x:.1f}")
        print(f"[pdf] selected blocks: {len(selected_blocks)}")
        print(f"[pdf] display formula groups: {formula_groups}")
        print(f"[pdf] figure ids: {sorted(figure_ids)}")
        print(f"[pdf] table ids : {sorted(table_ids)}")

    return CountResult(
        words=words,
        word_min=max(0, words - uncertainty),
        word_max=words + uncertainty,
        figures=len(figure_ids),
        tables=len(table_ids),
        source_kind="PDF (coordinate-aware)",
        confidence=confidence,
        warnings=warnings,
        details=[
            "PyMuPDF block coordinates used to separate article text from publication layout",
            f"{formula_groups} displayed equation region(s) collapsed to one word each",
            "PDF uncertainty reflects ambiguous encoding, equations, and caption boundaries",
            "For threshold-critical submissions, LaTeX or --words is authoritative",
        ],
    )


def extract_pdf_text(path: str) -> str:
    """Compatibility helper returning plain PyMuPDF text."""
    try:
        import pymupdf
    except ImportError as exc:
        raise RuntimeError(
            "PDF analysis requires PyMuPDF. Install it with "
            "`python -m pip install -r requirements.txt`."
        ) from exc
    try:
        with pymupdf.open(path) as document:
            return "\n".join(page.get_text() for page in document)
    except Exception as exc:
        raise RuntimeError(f"Could not open PDF: {exc}") from exc


def pdf_word_count_and_floats(
    text: str, include_pls: bool = False, verbose: bool = False
) -> tuple[int, int, int]:
    """Legacy text-only helper retained for API compatibility.

    It is deliberately not used by the CLI because text without coordinates
    cannot enforce AGU's inclusions and exclusions reliably.
    """
    lines = text.splitlines()
    figure_ids = {
        match.group(1)
        for line in lines
        for match in re.finditer(r"\b(?:Figure|Fig\.?)\s+(\d+)", line)
    }
    table_ids = {
        match.group(1)
        for line in lines
        for match in re.finditer(r"\bTable\s+(\d+)", line)
    }
    words = count_tokens(text)
    if verbose:
        print("[pdf] legacy text-only count; no policy exclusions were possible")
    return words, len(figure_ids), len(table_ids)


# ---------------------------------------------------------------------------
# Reporting and CLI
# ---------------------------------------------------------------------------


def _status_for(result: CountResult, journal: str) -> tuple[str, str]:
    name, kind, limit = JOURNALS[journal]
    if journal == "commentary" and result.figures + result.tables > 2:
        return name, "OVER display-element limit (maximum two)"
    if result.max_pu <= limit:
        if kind == "threshold":
            return name, f"AT OR BELOW {limit}-PU threshold"
        return name, "WITHIN limit"
    if result.min_pu > limit:
        if kind == "threshold":
            return name, f"ABOVE {limit}-PU threshold"
        return name, "OVER limit"
    return name, "UNCERTAIN - estimated range crosses the journal threshold"


def report_result(result: CountResult, journal: str) -> float:
    name, status = _status_for(result, journal)
    _, kind, limit = JOURNALS[journal]
    print()
    print("=" * 66)
    print(f"  AGU publication-unit estimate  ({result.source_kind})")
    print("=" * 66)
    print(f"  Words (point estimate) : {result.words:>10,}")
    if result.word_min != result.word_max:
        print(f"  Word range             : {result.word_min:>10,} - {result.word_max:,}")
    print(f"  Text PU                : {result.words / WORDS_PER_PU:>10.3f}")
    print(f"  Figures                : {result.figures:>10}  -> {result.figures:.3f} PU")
    print(f"  Tables                 : {result.tables:>10}  -> {result.tables:.3f} PU")
    print("  " + "-" * 44)
    print(f"  TOTAL                  : {result.total_pu:>10.3f} PU")
    if result.min_pu != result.max_pu:
        print(f"  TOTAL RANGE            : {result.min_pu:>10.3f} - {result.max_pu:.3f} PU")
    print()
    print(f"  Confidence: {result.confidence.upper()}")
    print(f"  Target: {name}")
    descriptor = "threshold" if kind == "threshold" else "hard cap"
    print(f"  {descriptor.capitalize()} = {limit} PU  ->  {status}")
    if kind == "threshold":
        print("  Publication fees are not inferred; Open Access and journal policy matter.")
    if journal == "commentary" and result.figures + result.tables > 2:
        print("  Additional constraint: Commentary permits at most two display elements.")
    print("=" * 66)
    if result.details:
        print("Details:")
        for detail in result.details:
            print(f"  - {detail}")
    if result.warnings:
        print("Warnings:")
        for warning in result.warnings:
            print(f"  - {warning}")
    print()
    return result.total_pu


def report(
    words: int,
    figures: int,
    tables: int,
    journal: str,
    source_kind: str,
    notes: list[str],
) -> float:
    """Compatibility wrapper around the original report function."""
    return report_result(CountResult(
        words=words,
        figures=figures,
        tables=tables,
        source_kind=source_kind,
        details=notes,
    ), journal)


def list_manuscript_files(directory: str = ".") -> list[str]:
    try:
        names = os.listdir(directory)
    except OSError:
        return []
    return [
        os.path.join(directory, name)
        for name in sorted(names)
        if name.lower().endswith((".tex", ".latex", ".pdf"))
        and os.path.isfile(os.path.join(directory, name))
    ]


def choose_file_interactively(directory: str = ".") -> str | None:
    files = list_manuscript_files(directory)
    if not files:
        print(f"No .tex or .pdf files found in {os.path.abspath(directory)}")
        return None
    print(f"\n.tex / .pdf files in {os.path.abspath(directory)}:\n")
    for index, path in enumerate(files, 1):
        sibling = ""
        if path.lower().endswith(".pdf") and os.path.isfile(os.path.splitext(path)[0] + ".tex"):
            sibling = "  (matching .tex will be used)"
        print(f"  {index:>2}. {os.path.basename(path)}{sibling}")
    while True:
        try:
            choice = input(f"\nSelect a file [1-{len(files)}] (q to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if choice.lower() in {"q", "quit", "exit"}:
            return None
        if choice.isdigit() and 1 <= int(choice) <= len(files):
            return files[int(choice) - 1]
        print("Invalid selection.")


def _non_negative(parser: argparse.ArgumentParser, name: str, value: int | None) -> None:
    if value is not None and value < 0:
        parser.error(f"{name} must be non-negative")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Estimate AGU (GRL/JGR) publication units from .tex/.pdf."
    )
    parser.add_argument(
        "file", nargs="?", default=None,
        help=".tex/.pdf manuscript or a directory; omit to choose interactively",
    )
    parser.add_argument("--journal", choices=sorted(JOURNALS), default="grl")
    parser.add_argument("--words", type=int, default=None,
                        help="override the counted word total exactly")
    parser.add_argument("--figures", type=int, default=None,
                        help="override the detected figure count")
    parser.add_argument("--tables", type=int, default=None,
                        help="override the detected table count")
    parser.add_argument("--include-pls", action="store_true",
                        help="include Plain Language Summary for comparison")
    parser.add_argument(
        "--words-per-cite", type=int, default=None,
        help="force words per citation key; default resolves .bbl labels and "
             "uses a 2-4 word range when unresolved",
    )
    parser.add_argument("--words-per-eq", type=int, default=1,
                        help="words per math span/equation for TeX (default 1)")
    parser.add_argument("--force-pdf", action="store_true",
                        help="do not prefer a sibling .tex for PDF input")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    for name in ("words", "figures", "tables", "words_per_cite", "words_per_eq"):
        _non_negative(parser, "--" + name.replace("_", "-"), getattr(args, name))

    path = args.file
    if path is None:
        path = choose_file_interactively(".")
    elif os.path.isdir(path):
        path = choose_file_interactively(path)
    if path is None:
        return
    if not os.path.isfile(path):
        parser.error(f"file not found: {path}")
    extension = os.path.splitext(path)[1].lower()

    if extension == ".pdf" and not args.force_pdf:
        sibling = os.path.splitext(path)[0] + ".tex"
        if os.path.isfile(sibling):
            print(
                f"[info] Found LaTeX source '{os.path.basename(sibling)}'; "
                "using it (pass --force-pdf to analyze the PDF)."
            )
            path, extension = sibling, ".tex"

    try:
        if extension in {".tex", ".latex"}:
            result = analyze_latex_file(
                path,
                include_pls=args.include_pls,
                words_per_cite=args.words_per_cite,
                words_per_eq=args.words_per_eq,
                verbose=args.verbose,
            )
        elif extension == ".pdf":
            result = analyze_pdf(
                path, include_pls=args.include_pls, verbose=args.verbose
            )
        else:
            parser.error("unsupported file type: expected .tex, .latex, or .pdf")
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    if args.words is not None:
        result.words = result.word_min = result.word_max = args.words
        result.details.append(f"word count manually overridden to {args.words:,}")
    if args.figures is not None:
        result.figures = args.figures
        result.details.append(f"figure count manually overridden to {args.figures}")
    if args.tables is not None:
        result.tables = args.tables
        result.details.append(f"table count manually overridden to {args.tables}")

    report_result(result, args.journal)


if __name__ == "__main__":
    main()
