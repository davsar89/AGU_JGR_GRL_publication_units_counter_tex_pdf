# agu_pu.py — AGU publication-unit (PU) estimator

Estimate the number of **publication units (PUs)** for an AGU manuscript
(Geophysical Research Letters / JGR family) directly from its LaTeX source or PDF.

```
PU = (word count / 500) + (number of figures) + (number of tables)
```

where **1 PU = 500 words, or 1 figure, or 1 table**.

## What is counted vs. excluded

**Counted** (toward the word total)
- Abstract
- Main text
- In-text citations (each key ≈ a couple of words)
- Equations (each math span = 1 word by default)
- Figure and table **captions**
- Appendices

**Excluded**
- Title, author list, affiliations
- Plain Language Summary
- Key Points and keywords
- Text **inside** tables (the caption is still counted)
- Open Research / Data Availability
- References (bibliography)

## Journal targets (`--journal`)

| Value        | Journal                     | Limit                     |
|--------------|-----------------------------|---------------------------|
| `grl`        | Geophysical Research Letters | 12 PU — **hard cap**      |
| `jgr`        | JGR / most AGU journals      | 25 PU — excess-length fee |
| `commentary` | AGU Commentary               | 6 PU — hard cap           |
| `frontier`   | GRL Frontier article         | 19 PU — hard cap          |

`grl` is the default.

## Requirements

- **Python 3** — no third-party packages needed for `.tex` input.
- For `.pdf` input the script uses whichever of these is available, in order:
  **PyMuPDF** (`pip install pymupdf`), **pdfminer.six**, or the `pdftotext` command.

## Usage

A worked example, `dummy_grl.tex` / `dummy_grl.pdf` (a synthetic GRL manuscript),
is included so the commands below are copy-pasteable:

```bash
python agu_pu.py dummy_grl.tex              # accurate count from LaTeX source
python agu_pu.py dummy_grl.tex --journal jgr
python agu_pu.py dummy_grl.tex --verbose    # show cleaned-text preview + eq/cite tallies

python agu_pu.py dummy_grl.pdf              # a sibling .tex exists -> it is used automatically
python agu_pu.py dummy_grl.pdf --force-pdf  # force the (approximate) PDF text path

python agu_pu.py                            # no args: pick a file from the current folder
python agu_pu.py .                          # pick a file from a directory
```

Handy options:

| Option              | Effect                                                        |
|---------------------|--------------------------------------------------------------|
| `--figures N` / `--tables N` | override the auto-detected float counts             |
| `--words-per-cite N`| estimated words per citation key (LaTeX only; default 2)      |
| `--words-per-eq N`  | words per equation/math span (default 1; `0` ignores equations) |
| `--include-pls`     | include the Plain Language Summary (excluded by default)      |
| `--force-pdf`       | don't switch to a sibling `.tex` when given a `.pdf`          |

## Accuracy

- **`.tex` is exact**: the source lets the script drop the title block, Key Points,
  Plain Language Summary, Open Research, references and in-table text precisely, and
  identify figure/table environments exactly.
- **`.pdf` runs slightly high**: the author block and some excluded sections can't be
  cleanly removed from rendered text. If a `.tex` of the same name sits next to the
  PDF, the script uses it automatically for a more accurate count.

## Included example

`dummy_grl.tex` (+ compiled `dummy_grl.pdf`) is a fictional GRL manuscript built on the
real AGU `agujournal2019` class. It deliberately contains every counted and excluded
category above, and lands at **≈ 7.6 PU** — comfortably within the 12-PU GRL cap.

Bundled alongside it:

- `agujournal2019.cls` — the AGU class, so you can recompile with `pdflatex dummy_grl.tex`.
- `fig1_seasonal.png`, `fig2_scatter.png` — the two figures.
- `make_figs.py` — regenerates the figures (`python make_figs.py .`); needs `numpy` + `matplotlib`.
