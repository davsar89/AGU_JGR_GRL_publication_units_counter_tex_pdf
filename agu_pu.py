#!/usr/bin/env python3
"""Estimate AGU publication units (PU) from LaTeX or PDF manuscripts.

AGU uses::

    PU = counted words / 500 + figures + tables

AGU publishes no counting *method* -- its submission system computes the total
from word, figure and table counts the author types in -- so this module
estimates an input to that calculation rather than reproducing an official
algorithm.

The LaTeX path understands the 2019 and 2025 AGU templates.  The PDF path
requires PyMuPDF and uses page geometry so that published-article sidebars,
running heads, figure artwork, table cells, and references are not treated as
manuscript prose.

Design rule: a wrong number that looks confident is worse than an admitted
uncertainty.  Constructs the parser cannot handle -- an unbalanced brace, an
unmatched ``$``, a missing ``\\input`` target -- are reported through
``_parse_problem`` and lower the reported confidence rather than silently
truncating the count.
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass, field
import io
import math
import os
import re
import sys
from typing import Iterable


WORDS_PER_PU = 500

JOURNALS = {
    "grl": ("Geophysical Research Letters", "hard", 12),
    "jgr": ("JGR research article", "threshold", 25),
    "commentary": ("AGU Commentary", "hard", 6),
    "frontier": ("GRL Frontier article", "hard", 19),
    "review": ("AGU review article", "threshold", 30),
    "comment": ("Comment on a published paper", "hard", 5),
    "reply": ("Reply to a Comment", "hard", 5),
    "techreport": ("Technical Reports: Data / Methods", "hard", 13),
}

# AGU limits that are not expressed in publication units.  Reported as
# warnings: they are real submission requirements, but they are not part of the
# PU arithmetic and should not silently change a verdict.
ABSTRACT_WORD_LIMITS = {"grl": 150, "frontier": 150}
DEFAULT_ABSTRACT_WORD_LIMIT = 250
MAX_KEY_POINTS = 3
MAX_KEY_POINT_CHARACTERS = 140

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

# Environments whose bodies are typeset verbatim.  ``%`` and ``$`` inside them
# are ordinary characters, so comment stripping and the math scanner must not
# treat them as markup.
VERBATIM_ENVS = ("verbatim", "lstlisting", "Verbatim", "minted", "alltt")

# ``\\`` may be followed by an optional row-spacing dimension.  That bracket is
# not the start of a ``\[ ... \]`` display, and mistaking it for one deletes
# every word up to the next real ``\]``.
ROW_SPACING_RE = re.compile(
    r"\\\\\s*\[\s*-?[\d.]+\s*(?:pt|em|ex|mm|cm|in|bp|pc|dd|cc|sp)\s*\]",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Parse-problem channel
# ---------------------------------------------------------------------------
#
# The brace/bracket helpers are pure functions used well before a CountResult
# exists (bibliography labels are read in ``analyze_latex_file``).  They report
# malformed input through this module-level log, which ``analyze_latex`` drains
# into the result's warnings.  Silence is the failure mode we are guarding
# against, so an unparseable construct must always surface somewhere.

_PARSE_PROBLEMS: list[str] = []


def _reset_parse_problems() -> None:
    _PARSE_PROBLEMS.clear()


def _parse_problem(message: str) -> None:
    if message not in _PARSE_PROBLEMS:
        _PARSE_PROBLEMS.append(message)


def _drain_parse_problems() -> list[str]:
    problems = list(_PARSE_PROBLEMS)
    _PARSE_PROBLEMS.clear()
    return problems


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
    # Populated by the LaTeX path only; ``None`` means "not recoverable", and
    # the corresponding sub-limit check is skipped rather than guessed.
    abstract_words: int | None = None
    key_points: list[str] | None = None

    def __post_init__(self) -> None:
        if self.word_min is None:
            self.word_min = self.words
        if self.word_max is None:
            self.word_max = self.words
        self.words = max(0, int(self.words))
        self.word_min = max(0, int(self.word_min))
        self.word_max = max(0, int(self.word_max))
        # The reported total must lie inside the reported range, or the report
        # prints a TOTAL outside its own TOTAL RANGE.
        self.word_min = min(self.word_min, self.words)
        self.word_max = max(self.word_max, self.words)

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


def _match_brace(text: str, i: int) -> int | None:
    """Return the index after the brace matching ``text[i] == '{'``.

    Returns ``None`` when the group is never closed.  Callers must treat that
    as "this construct is unparseable, leave it alone" -- returning
    ``len(text)`` instead would silently delete the rest of the manuscript.
    """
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
    _parse_problem(
        "an unbalanced '{' was found; the affected command was left as plain "
        "text (check for a '%' inside \\url{} or a missing brace)"
    )
    return None


def _find_bracket(text: str, i: int) -> int | None:
    """Return the index after a balanced optional argument, or ``None``."""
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
    _parse_problem(
        "an unbalanced '[' was found; the affected optional argument was left "
        "as plain text"
    )
    return None


def _verbatim_spans(text: str) -> list[tuple[int, int]]:
    """Return ``[start, end)`` ranges whose contents are typeset verbatim.

    Covers verbatim-like environments, ``\\verb<delim>...<delim>`` and the
    argument of ``\\url``/``\\nolinkurl``.  A ``%`` is an ordinary character in
    all of them -- notably in percent-encoded URLs, which are legal LaTeX and
    would otherwise lose their closing brace to comment stripping.
    """
    spans: list[tuple[int, int]] = []
    for environment in VERBATIM_ENVS:
        pattern = re.compile(
            r"\\begin\{" + re.escape(environment) + r"\*?\}.*?"
            r"\\end\{" + re.escape(environment) + r"\*?\}",
            re.DOTALL,
        )
        spans.extend(match.span() for match in pattern.finditer(text))
    for match in re.finditer(r"\\verb\*?(.)", text):
        delimiter = match.group(1)
        end = text.find(delimiter, match.end())
        spans.append((match.start(), end + 1 if end != -1 else len(text)))
    for match in re.finditer(r"\\(?:url|nolinkurl|path)\s*\{", text):
        depth, j = 0, match.end() - 1
        while j < len(text):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    j += 1
                    break
            j += 1
        spans.append((match.start(), min(j, len(text))))
    return spans


def _in_spans(index: int, spans: list[tuple[int, int]]) -> bool:
    return any(start <= index < end for start, end in spans)


def strip_comments(text: str) -> str:
    """Strip TeX comments, respecting escaped percent signs and verbatim text.

    ``read_tex`` calls this per file *before* expanding ``\\input``, and
    ``analyze_latex`` calls it again on whatever it is handed, so the
    verbatim awareness lives here rather than in a wrapper -- that way every
    caller gets it, including included files.
    """
    protected = _verbatim_spans(text)
    out: list[str] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        cut = None
        for i, char in enumerate(line):
            if char != "%":
                continue
            if _in_spans(offset + i, protected):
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
        offset += len(line)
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
            # Silently expanding to "" can drop an entire chapter from the
            # count while the tool still reports high confidence.
            _parse_problem(
                f"\\input/\\include target {name!r} was not found; its words "
                "are missing from this estimate"
            )
            return ""
        return "\n" + read_tex(candidate, _seen) + "\n"

    return re.sub(r"\\(?:input|include)\s*\{([^}]*)\}", repl, text)


# ``agujournal2019.cls`` defines ``\supportinginfo{title}``; everything after it
# is Supporting Information, which AGU excludes from the publication-unit count
# entirely -- text, figures and tables alike.
SUPPORTING_INFO_RE = re.compile(r"\\supportinginfo\b")


def _cut_supporting_information(text: str) -> str:
    """Drop everything from ``\\supportinginfo`` onwards.

    Only honoured outside verbatim, so a listing that mentions the command in
    passing cannot truncate a manuscript.
    """
    protected = _verbatim_spans(text)
    for match in SUPPORTING_INFO_RE.finditer(text):
        if not _in_spans(match.start(), protected):
            return text[:match.start()]
    return text


def _document_body(text: str) -> str:
    # Non-greedy so a stray second ``document`` environment (an appended
    # supporting-information file, say) cannot pull the text between them in.
    match = re.search(
        r"\\begin\{document\}(.*?)\\end\{document\}", text, re.DOTALL
    )
    body = match.group(1) if match else text
    return _cut_supporting_information(body)


def strip_command_with_arg(
    text: str, commands: Iterable[str], nargs: int = 1
) -> str:
    """Remove a command, optional argument, and up to ``nargs`` brace args."""
    for command in commands:
        pattern = re.compile(r"\\" + re.escape(command) + r"\b\*?")
        out: list[str] = []
        pos = 0
        for match in pattern.finditer(text):
            if match.start() < pos:
                continue
            j = match.end()
            while j < len(text) and text[j] in " \t":
                j += 1
            if j < len(text) and text[j] == "[":
                end = _find_bracket(text, j)
                if end is None:
                    continue
                j = end
            consumed = 0
            while consumed < nargs:
                k = j
                while k < len(text) and text[k] in " \t\r\n":
                    k += 1
                if k < len(text) and text[k] == "{":
                    end = _match_brace(text, k)
                    if end is None:
                        break
                    j = end
                    consumed += 1
                    # ``\newcommand{\x}[1]{body}`` puts an optional argument
                    # between the brace groups; without this the body leaks.
                    m = j
                    while m < len(text) and text[m] in " \t":
                        m += 1
                    if consumed < nargs and m < len(text) and text[m] == "[":
                        end = _find_bracket(text, m)
                        if end is not None:
                            j = end
                else:
                    break
            out.append(text[pos:match.start()])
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
                    if end is None:
                        continue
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


HEADING_LEVELS = {"section": 1, "subsection": 2, "subsubsection": 3}
HEADING_RE = re.compile(r"\\(section|subsection|subsubsection)\*?\s*\{")
# Structural commands that always end an excluded section, whatever its level.
STRUCTURE_TERMINATOR_RE = re.compile(
    r"\\acknowledg(?:e)?ments\b|"
    r"\\appendix\b|"
    r"\\bibliography\b|"
    r"\\printbibliography\b|"
    r"\\begin\{thebibliography\}|"
    r"\\supportinginfo\b|"
    r"\\end\{document\}",
    re.IGNORECASE,
)


def _title_is_excluded(title: str, wanted: set[str], include_pls: bool) -> bool:
    """Match AGU's excluded headings by pattern, not by exact spelling.

    Authors write "Open Research", "Open Research Section", "Data Availability
    Statement", "Code and Data Availability" and more; an exact-string set
    silently counts every variant it does not list.
    """
    if title in wanted:
        return True
    if "open research" in title or "supporting information" in title:
        return True
    if "availability" in title:
        return True
    if not include_pls and "plain language summary" in title:
        return True
    return False


def remove_named_sections(
    text: str, titles: Iterable[str], include_pls: bool = False
) -> str:
    """Remove named sections without swallowing acknowledgments/appendices.

    Termination is level-aware: a ``\\section``-level exclusion runs until the
    next ``\\section`` or a structural command, so nested ``\\subsection``s
    inside it stay excluded.  Treating any subsection as a terminator would
    leak the tail of a multi-part Open Research section back into the count.
    """
    wanted = {_plain_section_title(title) for title in titles}
    ranges: list[tuple[int, int]] = []
    for match in HEADING_RE.finditer(text):
        level = HEADING_LEVELS[match.group(1)]
        brace = text.rfind("{", match.start(), match.end())
        if brace == -1:
            continue
        end_title = _match_brace(text, brace)
        if end_title is None:
            continue
        title = _plain_section_title(text[brace + 1:end_title - 1])
        if not _title_is_excluded(title, wanted, include_pls):
            continue
        stop = len(text)
        structural = STRUCTURE_TERMINATOR_RE.search(text, end_title)
        if structural:
            stop = structural.start()
        for following in HEADING_RE.finditer(text, end_title):
            if HEADING_LEVELS[following.group(1)] <= level:
                stop = min(stop, following.start())
                break
        ranges.append((match.start(), stop))
    # An excluded subsection nested inside an excluded section produces
    # overlapping ranges.  Removing the inner one first would invalidate the
    # outer one's indices and eat the following section, so coalesce first.
    merged: list[tuple[int, int]] = []
    for start, stop in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
        else:
            merged.append((start, stop))
    for start, stop in reversed(merged):
        text = text[:start] + " " + text[stop:]
    return text


def extract_manuscript_parts(body: str) -> tuple[int | None, list[str] | None]:
    """Measure the abstract and key points before they are folded away.

    AGU limits both independently of the publication-unit total, but the
    counting pipeline removes the key points and merges the abstract into the
    body, so they have to be captured from the raw document first.
    """
    abstract_words: int | None = None
    match = re.search(
        r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, re.DOTALL
    )
    if match:
        text = match.group(1)
        for environment in PLS_ENVIRONMENTS:
            text = remove_environment(text, environment)
        text = keep_arg_of_command(text, ("textbf", "textit", "emph"))
        text = re.sub(r"\\[A-Za-z@]+\*?", " ", text)
        abstract_words = count_tokens(text.replace("{", " ").replace("}", " "))

    key_points: list[str] | None = None
    match = re.search(
        r"\\begin\{keypoints\}(.*?)\\end\{keypoints\}", body, re.DOTALL
    )
    if match:
        items = re.split(r"\\item\b", match.group(1))[1:]
        key_points = [" ".join(item.split()) for item in items if item.strip()]
    return abstract_words, key_points


def strip_excluded_structures(text: str, include_pls: bool = False) -> str:
    for environment in EXCLUDED_ENVIRONMENTS:
        text = remove_environment(text, environment)
    if not include_pls:
        for environment in PLS_ENVIRONMENTS:
            text = remove_environment(text, environment)
    titles = set(EXCLUDED_SECTION_TITLES)
    if include_pls:
        titles.discard("plain language summary")
    return remove_named_sections(text, titles, include_pls=include_pls)


# ---------------------------------------------------------------------------
# LaTeX floats, mathematics, and citations
# ---------------------------------------------------------------------------


def extract_caption(environment_body: str) -> str:
    captions: list[str] = []
    # ``\caption*`` is an unnumbered caption; its text still counts.
    for match in re.finditer(r"\\caption\b\*?\s*", environment_body):
        j = match.end()
        if j < len(environment_body) and environment_body[j] == "[":
            end = _find_bracket(environment_body, j)
            if end is None:
                continue
            j = end
        while j < len(environment_body) and environment_body[j].isspace():
            j += 1
        if j < len(environment_body) and environment_body[j] == "{":
            end = _match_brace(environment_body, j)
            if end is None:
                continue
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


# A caption beginning "Figure S1"/"Table S2" belongs to supporting information,
# which is not a counted display element.  The PDF path already skips these.
SUPPLEMENTARY_CAPTION_RE = re.compile(
    r"^\s*(?:Figure|Fig\.?|Table)\s*S\d", re.IGNORECASE
)

FIGURE_ENVS = ("figure", "sidewaysfigure", "wrapfigure")
TABLE_ENVS = ("table", "sidewaystable", "longtable")


def _iter_floats(text: str, environments: Iterable[str]):
    """Yield the body of each float environment in ``text``."""
    for environment in environments:
        pattern = re.compile(
            r"\\begin\{" + re.escape(environment) + r"\*?\}(.*?)"
            r"\\end\{" + re.escape(environment) + r"\*?\}",
            re.DOTALL,
        )
        for match in pattern.finditer(text):
            yield match.group(1)


def _count_float_kind(text: str, environments: Iterable[str]) -> int:
    count = 0
    for body in _iter_floats(text, environments):
        if SUPPLEMENTARY_CAPTION_RE.match(extract_caption(body)):
            continue
        count += 1
    return count


def count_floats(text: str, include_pls: bool = False) -> tuple[int, int]:
    text = _float_source(text, include_pls=include_pls)
    return (
        _count_float_kind(text, FIGURE_ENVS),
        _count_float_kind(text, TABLE_ENVS),
    )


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
                end = _find_bracket(text, k)
                if end is None:
                    break
                j = end
            else:
                break
        while j < len(text) and text[j].isspace():
            j += 1
        if j < len(text) and text[j] == "{":
            end = _match_brace(text, j)
            if end is not None:
                j = end
        commands.append(text[start:j])
    return " ".join(commands)


NESTED_MATH_ENVS = (
    "matrix", "pmatrix", "bmatrix", "Bmatrix", "vmatrix", "Vmatrix",
    "smallmatrix", "cases", "array", "subarray", "aligned", "gathered",
    "split",
)


def _math_rows(body: str) -> int:
    """Count the numbered rows of a multi-row display environment.

    Rows of a nested ``pmatrix``/``cases``/``array`` are not separate
    equations, so their ``\\\\`` separators must not be counted.
    """
    for environment in NESTED_MATH_ENVS:
        body = re.sub(
            r"\\begin\{" + re.escape(environment) + r"\*?\}.*?"
            r"\\end\{" + re.escape(environment) + r"\*?\}",
            " nestedmath ",
            body,
            flags=re.DOTALL,
        )
    rows = re.split(r"(?<!\\)\\\\(?:\s*\[[^]]*\])?", body)
    return max(1, sum(bool(re.search(r"[A-Za-z0-9]", row)) for row in rows))


def replace_math(text: str, words_per_eq: int = 1) -> tuple[str, int, int]:
    """Replace math spans with placeholders and return display/inline counts."""
    counts = {"display": 0, "inline": 0}

    # Remove ``\\[4pt]`` row spacing first.  Its bracket is not a display-math
    # opener, but ``\[ ... \]`` matching would otherwise swallow everything up
    # to the next real ``\]``.  Matching only a genuine TeX dimension keeps
    # ``text \\\[ x=1 \]`` (a line break followed by real display math) intact.
    text = ROW_SPACING_RE.sub(" ", text)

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
        if j >= len(text):
            # An unmatched '$' would otherwise consume the rest of the
            # manuscript and report a confident, much-too-small count.  Treat
            # it as a stray character and keep scanning so the remaining prose
            # is still counted.
            _parse_problem(
                "an unmatched '$' was found; it was treated as ordinary text "
                "and the surrounding words were still counted"
            )
            out.append(" ")
            i += 1
            continue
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
            if end is None:
                continue
            label = text[j + 1:end - 1]
            j = end
        while j < len(text) and text[j].isspace():
            j += 1
        if j < len(text) and text[j] == "{":
            end = _match_brace(text, j)
            if end is None:
                continue
            key = text[j + 1:end - 1].strip()
            if key and label:
                labels[key] = label
    return labels


# apacite hides the rendered words of a short citation inside macros.  Stripping
# them blindly turns ``Smith \protect\BOthers{.}`` into just "Smith", which
# undercounts the "(Smith et al., 2020)" that AGU actually prints.
APACITE_MACROS = (
    (re.compile(r"\\protect\b"), " "),
    (re.compile(r"\\BOthersPeriod\s*(?:\{[^}]*\})?"), " et al. "),
    (re.compile(r"\\BOthers\s*(?:\{[^}]*\})?"), " et al. "),
    (re.compile(r"\\BBA\s*(?:\{[^}]*\})?"), " & "),
    (re.compile(r"\\BCBL\s*(?:\{[^}]*\})?"), " , "),
    (re.compile(r"\\BCBT\s*(?:\{[^}]*\})?"), " , "),
)

# natbib/plainnat/agufull build the label as ``short(year)full``.  Only the part
# through the year is printed in the text; the trailing full author list is used
# for the first citation in some styles and must not be counted every time.
YEAR_GROUP_RE = re.compile(r"\(\s*\d{4}[a-z]?\s*\)")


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
            if end is None:
                break
            arguments.append(label[j + 1:end - 1])
            j = end
        # apacite emits {full}{short}{year}; ``named`` emits {short}{year}.
        if len(arguments) >= 3:
            label = arguments[1] + " " + arguments[2]
        elif len(arguments) == 2:
            label = arguments[0] + " " + arguments[1]
        for pattern, replacement in APACITE_MACROS:
            label = pattern.sub(replacement, label)
    else:
        # ``short(year)full`` -> keep everything through the year.  Anchor on a
        # year-shaped group rather than the first ')', so a corporate author
        # such as "NOAA (National Oceanic...)(2020)" is not cut before its year.
        year = None
        for match in YEAR_GROUP_RE.finditer(label):
            year = match
        if year is not None:
            label = label[:year.end()]
    label = label.replace("~", " ")
    label = re.sub(r"\\[A-Za-z@]+\*?", " ", label)
    label = re.sub(r"[{}()]", " ", label)
    return max(1, count_tokens(label))


def process_citations(
    text: str,
    words_per_cite: int | None,
    labels: dict[str, str] | None = None,
) -> tuple[str, int, int, int, int]:
    """Replace citations and return key/resolution counts and uncertainty.

    The fourth return value is retained for API compatibility and is always 0:
    the point estimate already uses the lowest plausible per-key cost, so the
    uncertainty is one-sided.
    """
    labels = labels or {}
    roots = sorted(CITE_ROOTS, key=len, reverse=True)
    pattern = re.compile(
        r"\\(?:" + "|".join(roots) + r")\*?(?![A-Za-z@])"
    )
    out: list[str] = []
    pos = 0
    total_keys = resolved = 0
    high_delta = 0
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
                if end is None:
                    break
                notes.append(text[k + 1:end - 1])
                j = end
            else:
                break
        while j < len(text) and text[j].isspace():
            j += 1
        keys: list[str] = []
        if j < len(text) and text[j] == "{":
            end = _match_brace(text, j)
            if end is None:
                out.append(text[match.start():match.end()])
                pos = match.end()
                continue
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
        # A note may itself contain a citation -- ``\citep[see][and
        # \citealp{z}]{a,b}``.  Emitting it raw leaves the bare key as a word
        # and loses the reference, so recurse into it.
        note_text = " ".join(notes)
        if note_text and re.search(r"\\[A-Za-z@]*cite", note_text, re.IGNORECASE):
            note_text, note_keys, note_resolved, _, note_high = process_citations(
                note_text, words_per_cite, labels
            )
            total_keys += note_keys
            resolved += note_resolved
            high_delta += note_high
        out.append(" " + note_text + " " + ("citetoken " * point))
        pos = j
    out.append(text[pos:])
    return "".join(out), total_keys, resolved, 0, high_delta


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

    _reset_parse_problems()
    raw = strip_comments(text)
    figures, tables = count_floats(raw, include_pls=include_pls)
    body = _document_body(raw)
    abstract_words, key_points = extract_manuscript_parts(body)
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
    # AGU excludes table text.  Floats are already reduced to their captions,
    # but a bare tabular outside a float would otherwise leak its cells and
    # column specification into the count.
    for environment in ("tabular", "tabularx", "tabulary", "longtable", "array"):
        body = remove_environment(body, environment)
    body, display_eq, inline_eq = replace_math(body, words_per_eq)
    body, cite_keys, resolved, low_delta, high_delta = process_citations(
        body, words_per_cite, labels=labels
    )

    # ``\def\x{body}`` has no brace around the name, so strip it separately.
    body = re.sub(r"\\def\s*\\[A-Za-z@]+\s*(?:#\d)*\s*(?=\{)", " \\\\relax ", body)
    body = strip_command_with_arg(body, ("relax",), nargs=1)
    # ``\newcommand{\x}[1]{body}`` takes two brace groups; with nargs=1 the
    # macro body leaks into the count.
    body = strip_command_with_arg(body, (
        "newcommand", "renewcommand", "providecommand", "DeclareRobustCommand",
    ), nargs=2)
    body = strip_command_with_arg(body, (
        "ref", "eqref", "autoref", "nameref", "pageref", "cref", "Cref",
        "label", "includegraphics", "url", "nolinkurl", "path", "usepackage",
        "documentclass", "setcounter", "vspace", "hspace", "input", "include",
        "lstset", "graphicspath",
    ))
    # href: remove the URL but leave the second, visible argument.
    body = strip_command_with_arg(body, ("href",), nargs=1)
    # AGU permits footnotes only for author affiliations and table notes, both
    # of which are excluded, so footnote text is not counted prose.
    body = strip_command_with_arg(body, ("footnote", "footnotetext"))
    body = keep_arg_of_command(body, (
        "section", "subsection", "subsubsection", "paragraph", "textbf",
        "textit", "textrm", "textsc", "textsf", "texttt", "emph", "text",
        "mbox", "caption", "underline", "textsuperscript",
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
    warnings: list[str] = _drain_parse_problems()
    unresolved = cite_keys - resolved if words_per_cite is None else 0
    if unresolved:
        warnings.append(
            f"{unresolved} citation key(s) could not be resolved from a .bbl; "
            "the upper word bound allows four words per key"
        )
    if re.search(r"\\(?:if|newif|else|fi)\b", raw):
        warnings.append("TeX conditionals were found and are not expanded")
    if words_per_cite == 0 and cite_keys:
        warnings.append(
            f"--words-per-cite 0 excluded all {cite_keys} citation(s); AGU "
            "counts in-text citations"
        )
    if "\ufffd" in raw:
        warnings.append(
            "the file did not decode cleanly as UTF-8; the count may be "
            "unreliable (re-save the source as UTF-8)"
        )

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
        abstract_words=abstract_words,
        key_points=key_points,
        details=[
            f"{display_eq + inline_eq} equations "
            f"({display_eq} display + {inline_eq} inline) counted at "
            f"{words_per_eq} word(s) each",
            f"{cite_keys} citation key(s); "
            + (
                f"{resolved} resolved from bibliography labels"
                if words_per_cite is None
                else f"counted at {words_per_cite} word(s) each by "
                     "--words-per-cite (bibliography labels not consulted)"
            ),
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
    _reset_parse_problems()
    raw = read_tex(path)
    label_text = raw
    bbl = os.path.splitext(path)[0] + ".bbl"
    if os.path.isfile(bbl):
        with open(bbl, encoding="utf-8", errors="replace") as handle:
            label_text += "\n" + handle.read()
    labels = extract_bibitem_labels(label_text)
    # ``analyze_latex`` resets the log, so carry anything raised while reading
    # the file and its bibliography across the call.
    earlier = _drain_parse_problems()
    result = analyze_latex(
        raw,
        include_pls=include_pls,
        words_per_cite=words_per_cite,
        words_per_eq=words_per_eq,
        labels=labels,
        verbose=verbose,
    )
    for problem in earlier:
        if problem not in result.warnings:
            result.warnings.append(problem)
    if result.warnings:
        result.confidence = "medium"
    return result


# ---------------------------------------------------------------------------
# Coordinate-aware PDF processing
# ---------------------------------------------------------------------------


def _block_is_bold(raw: dict) -> bool:
    """Is the first span of this block bold?

    Wiley sets every caption label bold and no running prose, so this is the
    signal that separates "Table 1\\nProperties of ..." from "Table 2 shows
    results of ...".
    """
    for line in raw.get("lines", []):
        for span in line.get("spans", []):
            if span.get("flags", 0) & 16:
                return True
            return bool(re.search(
                r"(?i)(bold|black|semib|-bd\b|bx\d)", span.get("font", "")
            ))
    return False


# A vector figure is a dense cluster of drawing primitives.  These thresholds
# keep section rules, table rules and fraction bars from being mistaken for
# artwork: a rule is one or two primitives, a plot is dozens.
VECTOR_MIN_ITEMS = 12
VECTOR_JOIN_PT = 6.0
VECTOR_MIN_WIDTH_FRAC = 0.18
VECTOR_MIN_HEIGHT_FRAC = 0.06
VECTOR_MAX_PRIMITIVES = 20000
# Labels in a plot's margin: short, and close to the drawn area.
AXIS_LABEL_MARGIN = 26.0
AXIS_LABEL_MAX_TOKENS = 6


def _vector_artwork_regions(page) -> list[tuple[float, float, float, float]]:
    """Bounding boxes of vector figures on ``page``.

    PyMuPDF reports no image rectangle for a PDF/EPS figure, so without this
    every axis label, tick label and panel letter counts as prose.  Measured on
    a real AGU paper: 82 such blocks, 181 words, 0.36 PU.
    """
    try:
        drawings = page.get_cdrawings()
    except Exception:
        return []
    width, height = float(page.rect.width), float(page.rect.height)
    rects: list[tuple[float, float, float, float]] = []
    for item in drawings[:VECTOR_MAX_PRIMITIVES]:
        rect = item.get("rect")
        if rect is None:
            continue
        x0, y0, x1, y1 = (float(v) for v in rect)
        if x1 - x0 <= 2 and y1 - y0 <= 2:
            continue
        if (x1 - x0) >= width * 0.95 and (y1 - y0) >= height * 0.95:
            continue
        rects.append((x0, y0, x1, y1))
    if len(rects) < VECTOR_MIN_ITEMS:
        return []

    # Merge overlapping primitives into clusters.  Repeat until stable; the
    # pass count is bounded so a pathological page cannot spin.
    groups: list[list[float | int]] = []  # [x0, y0, x1, y1, count]
    for x0, y0, x1, y1 in sorted(rects, key=lambda r: (r[1], r[0])):
        for group in groups:
            if (x0 <= group[2] + VECTOR_JOIN_PT
                    and x1 >= group[0] - VECTOR_JOIN_PT
                    and y0 <= group[3] + VECTOR_JOIN_PT
                    and y1 >= group[1] - VECTOR_JOIN_PT):
                group[0] = min(group[0], x0)
                group[1] = min(group[1], y0)
                group[2] = max(group[2], x1)
                group[3] = max(group[3], y1)
                group[4] += 1
                break
        else:
            groups.append([x0, y0, x1, y1, 1])
    for _ in range(3):
        merged: list[list[float | int]] = []
        for group in groups:
            for other in merged:
                if (group[0] <= other[2] + VECTOR_JOIN_PT
                        and group[2] >= other[0] - VECTOR_JOIN_PT
                        and group[1] <= other[3] + VECTOR_JOIN_PT
                        and group[3] >= other[1] - VECTOR_JOIN_PT):
                    other[0] = min(other[0], group[0])
                    other[1] = min(other[1], group[1])
                    other[2] = max(other[2], group[2])
                    other[3] = max(other[3], group[3])
                    other[4] += group[4]
                    break
            else:
                merged.append(list(group))
        if len(merged) == len(groups):
            groups = merged
            break
        groups = merged

    return [
        (group[0], group[1], group[2], group[3])
        for group in groups
        if group[4] >= VECTOR_MIN_ITEMS
        and group[2] - group[0] >= width * VECTOR_MIN_WIDTH_FRAC
        and group[3] - group[1] >= height * VECTOR_MIN_HEIGHT_FRAC
    ]


def _caption_match(block: "PDFBlock") -> re.Match[str] | None:
    """Match a caption start, requiring bold when the separator is weak."""
    match = CAPTION_RE.match(block.text)
    if not match:
        return None
    if match.group("sep") not in STRONG_CAPTION_SEPARATORS:
        if not _block_is_bold(block.raw):
            return None
    return match


def _caption_identity(match: re.Match[str]) -> tuple[str, str]:
    """Return ``(kind, id)`` with the panel letter dropped.

    "Figure 1a" and "Figure 1b" are one figure, and "Table 1\\nContinued"
    repeats an element that has already been counted.
    """
    kind = "figure" if match.group("kind").lower().startswith(("figure", "fig")) \
        else "table"
    return kind, (match.group("sup") + match.group("seq")).upper()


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


# Display-element captions, as Wiley actually typesets them for AGU.
#
# Two real styles have to be accepted:
#   "Figure 1. Map of the ALOFT detections ..."   (punctuation after the number)
#   "Table 1\nProperties of the Six TGFs"          (number alone on its line)
# while prose references to the same elements must be rejected:
#   "Figure 3 demonstrates a robustness test ..."
#   "Table 2 shows results of the MLA ..."
#   "Figure 5, Panel (a). shows compatible altitudes ..."
#
# Deliberately case-sensitive, and the separator may not be a single space --
# that is what separates a caption from a sentence that starts with the same
# words.  ``panel`` is captured so "Figure 1a"/"Figure 1b" collapse to one
# element rather than counting twice.
CAPTION_RE = re.compile(
    r"""^[ \t]*
        (?P<kind>Figures?|Fig\.|FIGURES?|FIG\.|Tables?|TABLES?|Scheme|Plate|Movie)
        [ \t ]*
        (?P<sup>[A-Za-z]{0,2}?)(?P<seq>\d{1,3})
        (?P<panel>[a-z](?:\s*[–,\-]\s*[a-z])?)?
        [ \t]*
        (?P<sep>[.:)|—–]|\r?\n|[ \t]{2,}|$)
    """,
    re.VERBOSE,
)
# A newline or run of spaces is a weaker signal than punctuation, so it is only
# trusted when the label is bold -- which every real caption label is, and no
# prose reference is.
STRONG_CAPTION_SEPARATORS = {".", ":", ")", "|", "—", "–"}
ACK_RE = re.compile(r"^\s*Acknowledg(?:e)?ments?\b", re.IGNORECASE)
# ``(?![a-z])`` rather than ``\b`` so a run-in heading typeset as
# "AbstractCoastal upwelling..." is still recognised.
ABSTRACT_RE = re.compile(r"^\s*(?:Abstract|ABSTRACT)(?![a-z])")
# Running feet.  AGU's draft template centres a dashed page number at ~0.91 of
# the page height, just inside any fixed bottom-margin cut, so match the shape
# instead of guessing a fraction.
RUNNING_FOOT_RE = re.compile(
    r"""^\s*(?:
          [–—-]?\s*\d{1,4}\s*[–—-]?            # -3-  or  3
        | \d{1,4}\s+of\s+\d{1,4}                # 3 of 9
        | [A-Z][A-Z .,'’‐-]{2,}\s+\d{1,4}(?:\s+of\s+\d{1,4})?  # SMITH ET AL. 3
    )\s*$""",
    re.VERBOSE,
)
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
            match = _caption_match(block)
            if match:
                starts.append((block, match))
        starts.sort(key=lambda item: item[0].y0)
        for position, (start, match) in enumerate(starts):
            kind, identifier = _caption_identity(match)
            if identifier.startswith("S"):
                continue
            if kind == "figure":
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
    vector_rects: list[list[tuple[float, float, float, float]]] = []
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
        artwork = [
            tuple(float(value) for value in info["bbox"])
            for info in page.get_image_info(xrefs=True)
        ]
        # Vector figures carry no image rectangle, so their axis and panel
        # labels would otherwise be counted as manuscript prose.
        vectors = _vector_artwork_regions(page)
        artwork.extend(vectors)
        image_rects.append(artwork)
        vector_rects.append(vectors)
        detected_tables: list[tuple[float, float, float, float]] = []
        # Use the same matcher that counts tables, so cell exclusion and table
        # counting can never disagree about whether a page has a table.
        page_has_table_caption = any(
            (match := _caption_match(block)) is not None
            and _caption_identity(match)[0] == "table"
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
    # The Abstract anchors the main text column.  Published articles put it on
    # the first page, but AGU's draft template gives the title, authors,
    # affiliations and key points a page of their own and starts the abstract
    # on page 2 -- so searching only page 1 silently counts the whole title
    # block as prose (+183 words, +7.9%, on this repository's own fixture).
    abstract_blocks = [
        block
        for page_blocks in blocks_by_page[:3]
        for block in page_blocks
        if ABSTRACT_RE.match(block.text)
    ]
    if abstract_blocks:
        abstract_start = min(
            abstract_blocks, key=lambda block: (block.page, block.y0)
        )
        main_x = abstract_start.x0
        first_body_y = abstract_start.y0
        front_matter_page = abstract_start.page
    else:
        main_x = page_widths[0] * (0.26 if published_agu else 0.08)
        first_body_y = 0.10 * page_heights[0]
        front_matter_page = 0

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
            if block.y0 > height * 0.85 and RUNNING_FOOT_RE.match(block.text):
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
            # Axis, tick and panel labels sit in the gutter just outside the
            # plotted area, so they miss the artwork rectangle itself.  Only
            # short fragments qualify -- real prose beside a figure is long.
            # Uses a cheap split rather than count_tokens so that every
            # count_tokens call still corresponds to a word that was counted.
            if len(block.text.split()) <= AXIS_LABEL_MAX_TOKENS and any(
                _rect_overlap_ratio(
                    block.bbox,
                    (rect[0] - AXIS_LABEL_MARGIN, rect[1] - AXIS_LABEL_MARGIN,
                     rect[2] + AXIS_LABEL_MARGIN, rect[3] + AXIS_LABEL_MARGIN),
                ) > 0.8
                for rect in vector_rects[page_number]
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
            # Everything before the abstract is front matter: the title block,
            # author list, affiliations, key points and corresponding-author
            # line, all of which AGU excludes.
            if page_number < front_matter_page:
                continue
            if page_number == front_matter_page and block.y0 < first_body_y - 2:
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
        # 0.5% would be ~25 words on a typical article, which is narrower than
        # the error we know remains: a display equation broken into text
        # fragments contributes several words instead of one, and typeset
        # citations and section numbers do not tokenise like the source.
        # Measured against its own LaTeX source, the draft fixture still
        # differs by 4%; claiming half a percent for a published article would
        # be precision this parser does not have.
        tolerance_rate = 0.02
    elif manuscript_agu:
        tolerance_rate = 0.06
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
    # A display element referred to in the prose but never matched as a caption
    # is silently missing from the total.  Report it: a missed table is a whole
    # publication unit, and this is exactly how the Wiley "Table 1<newline>"
    # caption style went unnoticed.
    for kind, found in (("Figure", figure_ids), ("Table", table_ids)):
        mentioned = {
            match.group(1)
            for match in re.finditer(rf"\b{kind}s?\s+(\d{{1,3}})\b", all_text)
        }
        numeric = {int(value) for value in found if value.isdigit()}
        # Papers routinely cite figures in *other* papers ("Figure 6 in that
        # paper"), so a number above everything detected is not evidence of a
        # miss.  A gap in the sequence, or nothing detected at all, is.
        if numeric:
            missing = sorted(
                value for value in mentioned
                if value.isdigit() and int(value) < max(numeric)
                and value not in found
            )
        else:
            missing = sorted(mentioned, key=int)
        if missing:
            warnings.append(
                f"{kind} {', '.join(missing)} referred to in the text but no "
                f"caption was matched; {len(found)} {kind.lower()}(s) counted"
            )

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


# ---------------------------------------------------------------------------
# Reporting and CLI
# ---------------------------------------------------------------------------


def _status_for(result: CountResult, journal: str) -> tuple[str, str]:
    name, kind, limit = JOURNALS[journal]
    if result.max_pu <= limit:
        if kind == "threshold":
            status = f"AT OR BELOW {limit}-PU threshold"
        else:
            status = "WITHIN limit"
    elif result.min_pu > limit:
        if kind == "threshold":
            status = f"ABOVE {limit}-PU threshold"
        else:
            status = "OVER limit"
    else:
        status = "UNCERTAIN - estimated range crosses the journal threshold"
    # A Commentary can breach both rules at once; reporting only the display
    # element problem hides a paper that is also many PU over the cap.
    if journal == "commentary" and result.figures + result.tables > 2:
        status += "; OVER display-element limit (maximum two)"
    return name, status


def sub_limit_warnings(result: CountResult, journal: str) -> list[str]:
    """AGU limits that are not measured in publication units."""
    messages: list[str] = []
    limit = ABSTRACT_WORD_LIMITS.get(journal, DEFAULT_ABSTRACT_WORD_LIMIT)
    if result.abstract_words is not None and result.abstract_words > limit:
        messages.append(
            f"abstract is {result.abstract_words:,} words; "
            f"{JOURNALS[journal][0]} allows at most {limit}"
        )
    if result.key_points is not None:
        if len(result.key_points) > MAX_KEY_POINTS:
            messages.append(
                f"{len(result.key_points)} key points; AGU allows at most "
                f"{MAX_KEY_POINTS}"
            )
        for index, point in enumerate(result.key_points, 1):
            if len(point) > MAX_KEY_POINT_CHARACTERS:
                messages.append(
                    f"key point {index} is {len(point)} characters; the limit "
                    f"is {MAX_KEY_POINT_CHARACTERS}"
                )
    return messages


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
    warnings = list(result.warnings) + sub_limit_warnings(result, journal)
    if warnings:
        print("Warnings:")
        for warning in warnings:
            print(f"  - {warning}")
    print()
    return result.total_pu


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


def choose_file_interactively(
    directory: str = ".", force_pdf: bool = False
) -> tuple[str | None, str]:
    """Prompt for a manuscript.

    Returns ``(path, reason)`` where reason is ``"selected"``, ``"quit"`` when
    the user deliberately backed out, ``"empty"`` when the directory holds no
    manuscripts, or ``"aborted"`` on EOF/interrupt.  The caller needs the
    distinction because quitting on purpose is not a failure, while being run
    non-interactively with no argument is.
    """
    files = list_manuscript_files(directory)
    if not files:
        print(f"No .tex, .latex or .pdf files found in {os.path.abspath(directory)}")
        return None, "empty"
    print(f"\n.tex / .latex / .pdf files in {os.path.abspath(directory)}:\n")
    for index, path in enumerate(files, 1):
        sibling = ""
        if (
            not force_pdf
            and path.lower().endswith(".pdf")
            and os.path.isfile(os.path.splitext(path)[0] + ".tex")
        ):
            sibling = "  (matching .tex will be used)"
        print(f"  {index:>2}. {os.path.basename(path)}{sibling}")
    while True:
        try:
            choice = input(f"\nSelect a file [1-{len(files)}] (q to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None, "aborted"
        if choice.lower() in {"q", "quit", "exit"}:
            return None, "quit"
        if choice.isdigit() and 1 <= int(choice) <= len(files):
            return files[int(choice) - 1], "selected"
        print("Invalid selection.")


def _non_negative(parser: argparse.ArgumentParser, name: str, value: int | None) -> None:
    if value is not None and value < 0:
        parser.error(f"{name} must be non-negative")


def main(argv: list[str] | None = None) -> int:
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
    reason = "selected"
    if path is None:
        path, reason = choose_file_interactively(".", force_pdf=args.force_pdf)
    elif os.path.isdir(path):
        path, reason = choose_file_interactively(path, force_pdf=args.force_pdf)
    if path is None:
        # Backing out on purpose is not an error; being run with no argument
        # and no usable input is.
        return 0 if reason == "quit" else 2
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
        # A corrupt PDF or a missing dependency is a runtime failure, not CLI
        # misuse, so it should not print an argparse usage dump.
        print(f"{parser.prog}: error: {exc}", file=sys.stderr)
        return 2

    if args.words is not None:
        result.words = result.word_min = result.word_max = args.words
        result.details.append(f"word count manually overridden to {args.words:,}")
    if args.figures is not None:
        result.figures = args.figures
        result.details.append(f"figure count manually overridden to {args.figures}")
    if args.tables is not None:
        result.tables = args.tables
        result.details.append(f"table count manually overridden to {args.tables}")

    if args.words is not None and args.figures is not None and args.tables is not None:
        # Every input to the PU formula is now authoritative, so extraction
        # uncertainty no longer applies.  Leaving it in place would tell the
        # user to supply the counts they have just supplied.
        result.confidence = "high"
        result.warnings = []
        result.details = [
            detail for detail in result.details
            if "uncertainty" not in detail and "authoritative" not in detail
        ]
        result.details.append(
            "all counts were supplied manually; extraction uncertainty does "
            "not apply"
        )

    report_result(result, args.journal)
    return _exit_code_for(result, args.journal)


def _exit_code_for(result: CountResult, journal: str) -> int:
    """0 within limit, 1 over, 3 uncertain -- so this can gate a pipeline."""
    _, status = _status_for(result, journal)
    if status.startswith("UNCERTAIN"):
        return 3
    if "OVER" in status or "ABOVE" in status:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
