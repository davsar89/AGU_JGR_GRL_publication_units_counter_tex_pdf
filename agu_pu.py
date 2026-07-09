#!/usr/bin/env python3
"""
agu_pu.py - Estimate AGU "publication units" (PU) for a manuscript.

AGU convention (Geophysical Research Letters / JGR family):

    Number of PUs = (word count / 500) + (# figures) + (# tables)

    where 1 PU = 500 words, OR 1 figure, OR 1 table.

What is INCLUDED in the word count:
    * Abstract
    * Main text
    * In-text citations            (e.g. "(Smith et al., 2020)")
    * Equations                    (each math span counts as one word)
    * Figure and table captions
    * Appendices

What is EXCLUDED from the word count:
    * Title, author list, affiliations
    * Plain Language Summary
    * Text inside tables (captions are still counted)
    * Open Research / Data Availability section
    * References (bibliography)
    * Key points, keywords

Journal limits handled:
    grl : Research Letter hard cap = 12 PU (over-length papers are returned).
    jgr : excess-length fee applies above 25 PU (no hard cap).

Usage:
    python agu_pu.py                          # pick a file from this folder
    python agu_pu.py .                         # pick a file from a directory
    python agu_pu.py paper.tex
    python agu_pu.py paper.pdf                 # auto-uses paper.tex if present
    python agu_pu.py paper.pdf --force-pdf
    python agu_pu.py paper.tex --journal jgr
    python agu_pu.py paper.tex --words-per-eq 0 # ignore equations entirely
    python agu_pu.py paper.tex --words-per-cite 3
    python agu_pu.py paper.tex --figures 3 --tables 1   # manual override

Accuracy:
    * .tex is accurate: the source lets us drop the title block, key points,
      Plain Language Summary, Open Research section, references and in-table
      text exactly, and identify float environments precisely.
    * .pdf is best-effort and tends to run slightly high (the author block and
      some excluded sections cannot be cleanly removed). If a .tex with the
      same name sits next to the PDF, the script uses it automatically.
    * In-text citations are counted. From .tex the rendered citation cannot be
      known without compiling, so each cite key is estimated as
      --words-per-cite words (default 2, i.e. ~"Author, year"); any note text
      in \\citep[note]{...} is counted literally. From .pdf citations are
      already rendered text and counted directly.
    * Each equation counts as one word: every displayed environment
      (align/equation/...), \\[..\\] and $$..$$, and every inline $..$ span
      contributes one word (change with --words-per-eq; 0 ignores equations).
      Citations that appear inside equations are still counted separately.

No third-party packages are required for .tex. For .pdf the script tries, in
order: PyMuPDF (fitz), pdfminer.six, then the `pdftotext` command.
"""

import argparse
import os
import re
import subprocess

WORDS_PER_PU = 500

JOURNALS = {
    "grl": ("Geophysical Research Letters", "hard", 12),
    "jgr": ("JGR / most AGU journals", "fee", 25),
    "commentary": ("AGU Commentary", "hard", 6),
    "frontier": ("GRL Frontier article", "hard", 19),
}

# Section titles whose whole content is excluded from the word count.
EXCLUDED_SECTION_TITLES = [
    "Plain Language Summary",
    "Open Research",
    "Open Research Section",
    "Data Availability Statement",
    "Availability Statement",
]

CITE_ROOTS = ["citeyearpar", "citeyear", "citeauthor", "citealp", "citealt",
              "citeA", "citep", "citet", "cite", "Citep", "Citet",
              "parencite", "textcite", "autocite", "citenum"]


# ----------------------------------------------------------------------------
# Brace / bracket helpers
# ----------------------------------------------------------------------------
def _match_brace(text, i):
    """text[i] == '{'  ->  index just after the matching '}'."""
    depth, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "\\":
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return n


def _find_bracket(text, i):
    """text[i] == '['  ->  index just after the matching ']'."""
    j = text.find("]", i + 1)
    return j + 1 if j != -1 else len(text)


def strip_command_with_arg(text, cmds, nargs=1):
    """Remove '\\cmd[..]{..}{..}...' (nargs brace groups) entirely."""
    for cmd in cmds:
        pattern = re.compile(r"\\" + cmd + r"\b")
        out, pos = [], 0
        for m in pattern.finditer(text):
            if m.start() < pos:
                continue
            out.append(text[pos:m.start()])
            j = m.end()
            while j < len(text) and text[j] in " \t":
                j += 1
            if j < len(text) and text[j] == "[":           # optional arg
                j = _find_bracket(text, j)
            for _ in range(nargs):
                while j < len(text) and text[j] in " \t\n":
                    j += 1
                if j < len(text) and text[j] == "{":
                    j = _match_brace(text, j)
            pos = j
        out.append(text[pos:])
        text = "".join(out)
    return text


def keep_arg_of_command(text, cmds):
    """Replace '\\cmd{arg}' with 'arg' (unwrap), keeping inner text."""
    for cmd in cmds:
        pattern = re.compile(r"\\" + cmd + r"\b\s*")
        changed = True
        while changed:
            changed = False
            out, pos = [], 0
            for m in pattern.finditer(text):
                if m.start() < pos:
                    continue
                j = m.end()
                if j < len(text) and text[j] == "{":
                    end = _match_brace(text, j)
                    out.append(text[pos:m.start()])
                    out.append(" " + text[j + 1:end - 1] + " ")
                    pos = end
                    changed = True
            out.append(text[pos:])
            text = "".join(out)
    return text


def extract_caption(env_body):
    caps = []
    for m in re.finditer(r"\\caption\b\s*", env_body):
        j = m.end()
        if j < len(env_body) and env_body[j] == "[":
            j = _find_bracket(env_body, j)
        if j < len(env_body) and env_body[j] == "{":
            end = _match_brace(env_body, j)
            caps.append(env_body[j + 1:end - 1])
    return " ".join(caps)


# ----------------------------------------------------------------------------
# LaTeX processing
# ----------------------------------------------------------------------------
def read_tex(path, _seen=None):
    if _seen is None:
        _seen = set()
    path = os.path.abspath(path)
    if path in _seen:
        return ""
    _seen.add(path)
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    base = os.path.dirname(path)

    def repl(m):
        name = m.group(1).strip()
        if not name.lower().endswith(".tex"):
            name += ".tex"
        cand = name if os.path.isabs(name) else os.path.join(base, name)
        return "\n" + read_tex(cand, _seen) + "\n" if os.path.isfile(cand) else ""

    return re.sub(r"\\(?:input|include)\s*\{([^}]*)\}", repl, text)


def strip_comments(text):
    return re.sub(r"(?<!\\)%.*", "", text)


MATH_PLACEHOLDER = "matheqword"     # one placeholder = one counted word

# displayed-math environments; each whole environment counts as one equation
DISPLAY_MATH_ENVS = ["equation", "align", "eqnarray", "gather", "multline",
                     "displaymath", "flalign", "alignat"]


def _extract_cite_cmds(s):
    """Return the raw citation commands (incl. optional notes + key group)
    found in a string, so they can be preserved when their surrounding math
    is discarded (equations may carry source annotations like
    '&\\textrm{\\citep{key}}')."""
    roots = sorted(CITE_ROOTS, key=len, reverse=True)
    pat = re.compile(r"\\(?:" + "|".join(roots) + r")\*?")
    res, m_n = [], len(s)
    for m in pat.finditer(s):
        start, j = m.start(), m.end()
        for _ in range(2):
            k = j
            while k < m_n and s[k] in " \t":
                k += 1
            if k < m_n and s[k] == "[":
                j = _find_bracket(s, k)
            else:
                break
        k = j
        while k < m_n and s[k] in " \t\n":
            k += 1
        if k < m_n and s[k] == "{":
            j = _match_brace(s, k)
        res.append(s[start:j])
    return " ".join(res)


def replace_math(text, words_per_eq=1):
    """Replace each math span with `words_per_eq` placeholder words (so every
    equation counts as one word by default) while preserving any citation
    commands found inside it. Returns (text, n_display, n_inline).

    'Display' = align/equation/eqnarray/... environments, \\[..\\] and $$..$$.
    'Inline'  = $..$ and \\(..\\). Each whole span is counted once, e.g. a
    multi-line align environment is a single equation = one word."""
    tok = (" " + MATH_PLACEHOLDER) * max(words_per_eq, 0) + " "
    counts = {"disp": 0, "inl": 0}

    def repl_disp(m):
        counts["disp"] += 1
        return " " + _extract_cite_cmds(m.group(0)) + tok

    def repl_inl(m):
        counts["inl"] += 1
        return " " + _extract_cite_cmds(m.group(0)) + tok

    # displayed environments (whole block -> one equation)
    for e in DISPLAY_MATH_ENVS:
        text = re.sub(r"\\begin\{" + e + r"\*?\}.*?\\end\{" + e + r"\*?\}",
                      repl_disp, text, flags=re.DOTALL)
    text = re.sub(r"\\\[.*?\\\]", repl_disp, text, flags=re.DOTALL)   # \[..\]
    text = re.sub(r"\\\(.*?\\\)", repl_inl, text, flags=re.DOTALL)    # \(..\)

    # inline $...$ and $$...$$ via a stateful scan so that '$' delimiters are
    # always paired left-to-right and escaped \$ is ignored (a regex cannot
    # pair '$' reliably when many math spans are present).
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c == "\\" and i + 1 < n:      # keep escaped char (incl. \$)
            out.append(text[i:i + 2])
            i += 2
            continue
        if c == "$":
            if i + 1 < n and text[i + 1] == "$":     # $$ ... $$ (display)
                j = text.find("$$", i + 2)
                span = text[i + 2:j] if j != -1 else text[i + 2:]
                i = j + 2 if j != -1 else n
                counts["disp"] += 1
            else:                                    # $ ... $ (inline)
                j = i + 1
                while j < n:
                    if text[j] == "\\":
                        j += 2
                        continue
                    if text[j] == "$":
                        break
                    j += 1
                span = text[i + 1:j]
                i = j + 1 if j < n else n
                counts["inl"] += 1
            out.append(" " + _extract_cite_cmds(span) + tok)
            continue
        out.append(c)
        i += 1
    return "".join(out), counts["disp"], counts["inl"]


def count_floats(text):
    figs = len(re.findall(r"\\begin\{figure\*?\}", text))
    figs += len(re.findall(r"\\begin\{(?:sidewaysfigure|wrapfigure)\}", text))
    tabs = len(re.findall(r"\\begin\{table\*?\}", text))
    tabs += len(re.findall(r"\\begin\{(?:sidewaystable|longtable)\}", text))
    return figs, tabs


def replace_floats_with_captions(text):
    for e in ["figure", "table", "sidewaysfigure", "sidewaystable",
              "wrapfigure", "longtable"]:
        pat = re.compile(r"\\begin\{" + e + r"\*?\}(.*?)\\end\{" + e + r"\*?\}",
                         re.DOTALL)
        text = pat.sub(lambda m: " " + extract_caption(m.group(1)) + " ", text)
    return text


def remove_named_sections(text, titles):
    """Remove '\\section[*]{Title} ... ' up to the next \\section or
    \\bibliography or end of document, for each title in `titles`."""
    for title in titles:
        pat = re.compile(
            r"\\section\*?\s*\{\s*" + re.escape(title) + r"\s*\}"
            r".*?(?=\\section\b|\\section\*|\\bibliography\b|\Z)",
            re.DOTALL | re.IGNORECASE)
        text = pat.sub(" ", text)
    return text


def process_citations(text, words_per_cite):
    """Replace citation commands with an estimated word contribution: any
    literal [note] text is kept, and each cite key contributes
    `words_per_cite` placeholder words. Returns (text, n_keys)."""
    roots = sorted(CITE_ROOTS, key=len, reverse=True)
    pat = re.compile(r"\\(?:" + "|".join(roots) + r")\*?")
    out, pos, n = [], 0, len(text)
    total_keys = 0
    for m in pat.finditer(text):
        if m.start() < pos:
            continue
        out.append(text[pos:m.start()])
        j = m.end()
        notes = []
        for _ in range(2):                     # up to two optional [..] args
            k = j
            while k < n and text[k] in " \t":
                k += 1
            if k < n and text[k] == "[":
                end = _find_bracket(text, k)
                notes.append(text[k + 1:end - 1])
                j = end
            else:
                break
        k = j
        while k < n and text[k] in " \t\n":
            k += 1
        keys = 0
        if k < n and text[k] == "{":
            end = _match_brace(text, k)
            keylist = text[k + 1:end - 1]
            keys = len([x for x in keylist.split(",") if x.strip()])
            j = end
        total_keys += keys
        out.append(" " + " ".join(notes) + " "
                   + ("citetoken " * (keys * words_per_cite)))
        pos = j
    out.append(text[pos:])
    return "".join(out), total_keys


def latex_word_count(text, include_pls=False, words_per_cite=2,
                     words_per_eq=1, verbose=False):
    text = strip_comments(text)

    m = re.search(r"\\begin\{document\}(.*)\\end\{document\}", text, re.DOTALL)
    if m:
        text = m.group(1)

    # references / bibliography
    text = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}",
                  " ", text, flags=re.DOTALL)
    text = re.sub(r"\\begin\{references\}.*?\\end\{references\}",
                  " ", text, flags=re.DOTALL)
    text = strip_command_with_arg(text, ["bibliography", "bibliographystyle"])
    text = re.sub(r"\\printbibliography\b", " ", text)

    # title block / key points / keywords
    text = re.sub(r"\\begin\{keypoints\}.*?\\end\{keypoints\}",
                  " ", text, flags=re.DOTALL)
    text = re.sub(r"\\begin\{keywords\}.*?\\end\{keywords\}",
                  " ", text, flags=re.DOTALL)
    text = strip_command_with_arg(text, ["affiliation", "affil"], nargs=2)
    text = strip_command_with_arg(text, [
        "title", "authors", "author", "correspondingauthor", "thanks",
        "keypoints", "keywords", "date", "journalname", "runningtitle",
        "runningauthor", "note", "annote", "remove"])

    # excluded sections (Plain Language Summary, Open Research, ...)
    excluded = list(EXCLUDED_SECTION_TITLES)
    if include_pls:
        excluded = [t for t in excluded if t.lower() != "plain language summary"]
    text = remove_named_sections(text, excluded)

    # floats -> captions only
    text = replace_floats_with_captions(text)

    # maths -> each equation counts as `words_per_eq` word(s); citations
    # inside equations are preserved for separate counting
    text, n_disp, n_inl = replace_math(text, words_per_eq)

    # in-text citations -> counted (note text + estimated key words)
    text, n_keys = process_citations(text, words_per_cite)

    # cross-references / non-text commands (NOT citations - already handled)
    text = strip_command_with_arg(text, [
        "ref", "eqref", "autoref", "nameref", "pageref", "cref", "Cref",
        "label", "includegraphics", "url", "href", "nolinkurl", "usepackage",
        "documentclass", "setcounter", "vspace", "hspace", "input", "include",
        "newcommand", "renewcommand", "lstset"])

    # unwrap text-bearing commands (keep inner words, incl. \add{})
    text = keep_arg_of_command(text, [
        "section", "subsection", "subsubsection", "paragraph", "textbf",
        "textit", "textrm", "textsc", "emph", "text", "mbox", "footnote",
        "caption", "underline", "textsuperscript", "textsubscript", "so",
        "uline", "add"])

    # environment markers / list items
    text = re.sub(r"\\begin\{[^}]*\}", " ", text)
    text = re.sub(r"\\end\{[^}]*\}", " ", text)
    text = re.sub(r"\\item\b", " ", text)

    # remaining control sequences and braces
    text = re.sub(r"\\[A-Za-z@]+\*?", " ", text)
    text = re.sub(r"\\[^A-Za-z]", " ", text)
    text = text.replace("{", " ").replace("}", " ").replace("~", " ")
    text = text.replace("&", " ")

    tokens = [t for t in re.split(r"\s+", text) if re.search(r"[A-Za-z0-9]", t)]
    if verbose:
        print("---- cleaned text preview (first 700 chars) ----")
        print(" ".join(tokens)[:700])
        print(f"---- citations: {n_keys} keys (x{words_per_cite} words); "
              f"equations: {n_disp} display + {n_inl} inline "
              f"(x{words_per_eq} word each) ----")
    return len(tokens), n_keys, n_disp, n_inl


# ----------------------------------------------------------------------------
# PDF processing
# ----------------------------------------------------------------------------
def extract_pdf_text(path):
    try:
        import fitz
        return "\n".join(pg.get_text() for pg in fitz.open(path))
    except Exception:
        pass
    try:
        from pdfminer.high_level import extract_text
        return extract_text(path)
    except Exception:
        pass
    try:
        out = subprocess.run(["pdftotext", "-layout", path, "-"],
                             capture_output=True, text=True, check=True)
        return out.stdout
    except Exception as e:
        raise RuntimeError(
            "Could not extract PDF text. Install PyMuPDF (`pip install "
            "pymupdf`) or pdfminer.six, or make `pdftotext` available.") from e


HEADER_PATTERNS = [
    re.compile(r"^\s*manuscript submitted to", re.I),
    re.compile(r"^\s*confidential manuscript", re.I),
    re.compile(r"^\s*[-–—]{0,2}\s*\d+\s*[-–—]{0,2}\s*$"),
    re.compile(r"^\s*\d+\s*$"),
]


def _drop_block(lines, start_re, stop_res):
    out, skipping = [], False
    for ln in lines:
        if not skipping and start_re.search(ln):
            skipping = True
            continue
        if skipping:
            if any(r.search(ln) for r in stop_res):
                skipping = False
                out.append(ln)
            continue
        out.append(ln)
    return out


def pdf_word_count_and_floats(text, include_pls=False, verbose=False):
    lines = text.splitlines()

    fig_ids, tab_ids = set(), set()
    for ln in lines:
        for mm in re.finditer(r"\b(?:Figure|Fig\.?)\s+(\d+)", ln):
            fig_ids.add(mm.group(1))
        for mm in re.finditer(r"\bTable\s+(\d+)", ln):
            tab_ids.add(mm.group(1))

    # trim references onward
    ref_idx = None
    for i, ln in enumerate(lines):
        if re.match(r"^\s*(references|bibliography)\s*$", ln, re.I):
            ref_idx = i
    if ref_idx is not None:
        lines = lines[:ref_idx]

    # heuristically drop excluded sections
    if not include_pls:
        lines = _drop_block(
            lines,
            re.compile(r"plain language summary", re.I),
            [re.compile(r"^\s*key\s*points", re.I),
             re.compile(r"^\s*\d*\.?\s*introduction\s*$", re.I)])
    lines = _drop_block(
        lines,
        re.compile(r"^\s*\d*\.?\s*(open research|data availability)", re.I),
        [re.compile(r"^\s*(acknowledg|references|appendix)", re.I)])

    kept = [ln for ln in lines
            if not any(p.match(ln) for p in HEADER_PATTERNS)]
    body = "\n".join(kept)
    tokens = [t for t in re.split(r"\s+", body) if re.search(r"[A-Za-z0-9]", t)]
    if verbose:
        print(f"[pdf] figure ids: {sorted(fig_ids, key=int)}")
        print(f"[pdf] table ids : {sorted(tab_ids, key=int)}")
    return len(tokens), len(fig_ids), len(tab_ids)


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------
def report(words, figures, tables, journal, source_kind, notes):
    text_pu = words / WORDS_PER_PU
    total_pu = text_pu + figures + tables
    name, kind, limit = JOURNALS[journal]

    print()
    print("=" * 60)
    print(f"  AGU publication-unit estimate  ({source_kind} source)")
    print("=" * 60)
    print(f"  Words (counted)      : {words:>8,}")
    print(f"  Text PU (words/500)  : {text_pu:>8.2f}")
    print(f"  Figures              : {figures:>8}  -> {figures:.2f} PU")
    print(f"  Tables               : {tables:>8}  -> {tables:.2f} PU")
    print("  " + "-" * 40)
    print(f"  TOTAL                : {total_pu:>8.2f} PU")
    print()
    print(f"  Target: {name}")
    if kind == "hard":
        status = "WITHIN limit" if total_pu <= limit else "OVER limit"
        print(f"  Cap = {limit} PU (hard)  ->  {status} "
              f"({limit - total_pu:+.2f} PU margin)")
    else:
        status = "no excess fee" if total_pu <= limit else "EXCESS-LENGTH FEE"
        print(f"  Excess-fee threshold = {limit} PU  ->  {status}")
    print("=" * 60)
    if notes:
        print("Notes:")
        for nnote in notes:
            print(f"  - {nnote}")
    print()
    return total_pu


def list_manuscript_files(directory="."):
    """Return sorted .tex/.latex/.pdf files in `directory`."""
    try:
        names = os.listdir(directory)
    except OSError:
        return []
    files = [os.path.join(directory, n) for n in sorted(names)
             if n.lower().endswith((".tex", ".latex", ".pdf"))
             and os.path.isfile(os.path.join(directory, n))]
    return files


def choose_file_interactively(directory="."):
    """List .tex/.pdf files in `directory` and prompt for a numbered choice.
    Returns the chosen path, or None if the user quits / none are found."""
    files = list_manuscript_files(directory)
    where = os.path.abspath(directory)
    if not files:
        print(f"No .tex or .pdf files found in {where}")
        return None
    print(f"\n.tex / .pdf files in {where}:\n")
    for i, f in enumerate(files, 1):
        stem, ext = os.path.splitext(os.path.basename(f))
        # flag PDFs that have a sibling .tex (which will be used instead)
        sib = ""
        if ext.lower() == ".pdf" and os.path.isfile(
                os.path.splitext(f)[0] + ".tex"):
            sib = "  (a matching .tex exists and will be used)"
        print(f"  {i:>2}. {os.path.basename(f)}{sib}")
    print()
    while True:
        try:
            choice = input(f"Select a file [1-{len(files)}] "
                           f"(q to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if choice.lower() in ("q", "quit", "exit"):
            return None
        if choice.isdigit() and 1 <= int(choice) <= len(files):
            return files[int(choice) - 1]
        print(f"  Please enter a number between 1 and {len(files)}, "
              f"or q to quit.")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Estimate AGU (GRL/JGR) publication units from .tex/.pdf.")
    ap.add_argument("file", nargs="?", default=None,
                    help="path to a .tex or .pdf manuscript, or a directory. "
                         "If omitted, you can pick from the current folder.")
    ap.add_argument("--journal", choices=sorted(JOURNALS), default="grl")
    ap.add_argument("--figures", type=int, default=None,
                    help="override auto-detected figure count")
    ap.add_argument("--tables", type=int, default=None,
                    help="override auto-detected table count")
    ap.add_argument("--include-pls", action="store_true",
                    help="include the Plain Language Summary (excluded by "
                         "default per AGU rules)")
    ap.add_argument("--words-per-cite", type=int, default=2,
                    help="estimated words per in-text citation key "
                         "(tex only; default 2)")
    ap.add_argument("--words-per-eq", type=int, default=1,
                    help="words counted per equation/math span - display "
                         "(align/equation/$$..$$/\\[..\\]) and inline ($..$) "
                         "(tex only; default 1). Use 0 to ignore equations.")
    ap.add_argument("--force-pdf", action="store_true",
                    help="do not switch to a sibling .tex when given a .pdf")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    path = args.file
    if path is None:
        path = choose_file_interactively(".")
    elif os.path.isdir(path):
        path = choose_file_interactively(path)
    if path is None:
        return
    if not os.path.isfile(path):
        ap.error(f"file not found: {path}")
    ext = os.path.splitext(path)[1].lower()

    # prefer a sibling .tex when given a .pdf
    if ext == ".pdf" and not args.force_pdf:
        sibling = os.path.splitext(path)[0] + ".tex"
        if os.path.isfile(sibling):
            print(f"[info] Found LaTeX source '{os.path.basename(sibling)}' "
                  f"next to the PDF - using it for a more accurate count "
                  f"(use --force-pdf to override).")
            path, ext = sibling, ".tex"

    notes = []
    if ext in (".tex", ".latex"):
        raw = read_tex(path)
        words, n_keys, n_disp, n_inl = latex_word_count(
            raw, include_pls=args.include_pls,
            words_per_cite=args.words_per_cite,
            words_per_eq=args.words_per_eq, verbose=args.verbose)
        auto_f, auto_t = count_floats(raw)
        n_eq = n_disp + n_inl
        notes.append(f"{n_eq} equations ({n_disp} display + {n_inl} inline) "
                     f"counted at {args.words_per_eq} word each "
                     f"= {n_eq * args.words_per_eq} words "
                     f"(set with --words-per-eq)")
        notes.append(f"{n_keys} in-text citation keys counted at "
                     f"{args.words_per_cite} words each "
                     f"(set with --words-per-cite)")
        notes.append("counted: abstract, main text, in-text citations, "
                     "equations (1 word each), figure/table captions, "
                     "appendices")
        notes.append("excluded: title/authors/affiliations, Plain Language "
                     "Summary, in-table text, Open Research, references, "
                     "key points")
        if args.include_pls:
            notes.append("Plain Language Summary INCLUDED (--include-pls)")
        source_kind = "LaTeX"
    elif ext == ".pdf":
        text = extract_pdf_text(path)
        words, auto_f, auto_t = pdf_word_count_and_floats(
            text, include_pls=args.include_pls, verbose=args.verbose)
        notes.append("PDF estimate is approximate: references, running "
                     "headers, Plain Language Summary and Open Research are "
                     "trimmed heuristically; the author block cannot be "
                     "cleanly removed, so counts run slightly high")
        notes.append("in-text citations are already rendered in the PDF and "
                     "so are counted directly")
        notes.append("figures/tables counted from 'Figure N'/'Table N' "
                     "captions (supplementary 'Sx' ignored)")
        notes.append("for an accurate number, run on the .tex source")
        source_kind = "PDF"
    else:
        ap.error("unsupported file type: expected .tex or .pdf")

    figures = args.figures if args.figures is not None else auto_f
    tables = args.tables if args.tables is not None else auto_t
    if args.figures is not None:
        notes.append(f"figure count overridden to {figures}")
    if args.tables is not None:
        notes.append(f"table count overridden to {tables}")

    report(words, figures, tables, args.journal, source_kind, notes)


if __name__ == "__main__":
    main()
