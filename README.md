# AGU publication-unit estimator

`agu_pu.py` estimates publication units (PU) for AGU manuscripts, including
Geophysical Research Letters and the Journal of Geophysical Research family.

```text
PU = counted words / 500 + figures + tables
```

The policy constants follow AGU's current
[publication guidance](https://www.agu.org/publications/authors/journals/publication-fees):

- Count abstract, manuscript text and citations, acknowledgments, figure/table
  captions, appendices, and equations (one word each).
- Exclude title metadata, key points, keywords, Plain Language Summary, table
  cells, Open Research/Data Availability, references, and supporting information.
- GRL Research Letters have a hard maximum of 12 PU.
- JGR research articles use 25 PU as the overlength threshold. This script
  reports length only and never infers a fee: AGU waives base publication and
  excess page fees for Open Access articles, and its fully gold Open Access
  journals (GRL among them) have no excess page fee at all.

AGU does not publish a counting *method*. Its submission system computes the
publication unit total from word, figure and table counts that **you type in**,
so this script estimates an input to that calculation rather than reproducing an
official algorithm. AGU's own pages also state slightly different
inclusion/exclusion lists; this script follows the fullest of them, the
[publication fees page](https://www.agu.org/publications/authors/journals/publication-fees),
which is the only one that mentions acknowledgments, table captions and
equations.

## Requirements

- Python 3.10 or newer.
- LaTeX input has no third-party runtime dependency.
- PDF input requires PyMuPDF:

```powershell
python -m pip install -r requirements.txt
```

PDF processing is fully offline. It does not upload the paper or query a DOI.

## Usage

```powershell
python agu_pu.py paper.tex
python agu_pu.py paper.tex --journal jgr
python agu_pu.py paper.pdf --force-pdf --journal jgr
python agu_pu.py paper.pdf --words 9500 --figures 10 --tables 0
python agu_pu.py .
```

If a PDF has a sibling `.tex`, the LaTeX source is used unless `--force-pdf` is
given. The publication-unit calculation itself is journal-independent;
`--journal` selects only the limit or threshold used for the final status.

### Journal targets

| Value | Target | Status rule |
|---|---|---|
| `grl` | GRL Research Letter | Inclusive hard cap of 12 PU. |
| `jgr` | JGR research article | Reports whether the result is above the 25-PU threshold; it does not infer fees. |
| `commentary` | AGU Commentary | Hard cap of 6 PU and no more than two figures/tables combined. Both are reported. |
| `frontier` | GRL Frontier article | Hard cap of 19 PU. |
| `review` | Review article | 30 PU is the recommended length and the excess-length threshold. |
| `comment` | Comment on a published paper | About 5 PU (roughly two published pages). |
| `reply` | Reply to a Comment | Hard cap of 5 PU. |
| `techreport` | Technical Reports: Data / Methods | Hard cap of 13 PU. |

Limits that are not measured in publication units are reported as warnings
rather than verdicts: the abstract limit (150 words for GRL and GRL Frontier
articles, 250 elsewhere) and the key-point limits (at most three, each at most
140 characters). These are checked only for LaTeX input, where the abstract and
key points can be isolated; for PDF input they are skipped rather than guessed.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Within the limit, at or below the threshold, or the file picker was quit deliberately. |
| 1 | Over a hard cap, or above a threshold. |
| 2 | Usage error, unreadable file, no manuscripts found, or the picker got no input (for example when run non-interactively with no argument). |
| 3 | Uncertain: the estimated range crosses the limit. |

Running `python agu_pu.py` with no argument lists the `.tex`, `.latex` and
`.pdf` files in the current directory and prompts for one.

### Options

| Option | Behavior |
|---|---|
| `--words N` | Use an authoritative manual word count. |
| `--figures N`, `--tables N` | Override detected display-element counts. |
| (all three together) | Supplying `--words`, `--figures` *and* `--tables` makes every input to the formula authoritative, so extraction warnings are dropped and the confidence becomes `HIGH`. Supplying only some of them leaves the parser's uncertainty in place, because the remaining counts still came from the parser. |
| `--words-per-cite N` | Force a contribution per citation key, bypassing `.bbl` label resolution entirely. By default compiled `.bbl` labels are used, with a 2-4 word range for unresolved keys. `0` excludes citations altogether and is reported as a warning, because AGU counts them. |
| `--words-per-eq N` | Set the TeX math contribution; default is one word per inline span, equation, or top-level aligned row. |
| `--include-pls` | Include the PLS for comparison, although AGU excludes it. |
| `--force-pdf` | Analyze the PDF even when matching LaTeX exists. |
| `--verbose` | Show parser diagnostics. |

## Accuracy and confidence

The LaTeX parser targets the `agujournal2019` class, which is bundled here and
is what the regression fixture compiles against. It handles the metadata
commands the
[`agujournal2025` template](https://github.com/AGU-Publications/agujournal2025-latex-template)
shares with it — `\authors`, `\affiliation`, `\correspondingauthor`, the
`keypoints` and `abstract` environments — but the 2025 template is not part of
the test suite, so treat it as supported-in-practice rather than verified. The
parser strips comments before expanding includes, keeps acknowledgments and
appendices, and counts only active figure/table environments.

Supporting information is excluded even when it lives in the same `.tex` file:
everything from `\supportinginfo` onwards is dropped, and floats captioned
`Figure S1`/`Table S1` are not counted as display elements.

Citation cost is taken from the compiled `.bbl`. The AGU class defaults to
`apacite`, whose short form hides "et al." inside macros; `plainnat` and
`agufull` instead append the full author list after the year. Both are handled
so that a citation costs what AGU actually prints.

LaTeX still cannot expand arbitrary custom macros or conditionals. Unresolved
citations therefore produce a word range rather than a false claim of exactness.
Malformed input — an unbalanced brace, an unmatched `$`, a missing `\input`
target — is reported as a warning and lowers the confidence to `MEDIUM` instead
of silently truncating the count.

The PDF parser uses coordinates, font information, image and vector-drawing
rectangles, and table detection. For published AGU/Wiley layouts it separates
first-page metadata rails, running heads and feet, figure artwork, table cells,
references, acknowledgments, and appendices. PDF font encoding and formula
fragmentation still introduce uncertainty, which is shown as a PU range. If that
range crosses a journal limit, the script reports `UNCERTAIN` instead of
declaring the paper within or over.

Captions are matched in both styles Wiley uses — `Figure 1. Caption text` and
`Table 1` with the title on the next line — and are distinguished from prose
references to the same element (`Table 2 shows results…`) by the bold label that
only real captions carry. Panel suffixes and `Continued` headers collapse onto
the element they belong to, so `Figure 1a`/`Figure 1b` and a two-page table each
count once. If a numbered element is referenced in the text but no caption is
matched, that is reported as a warning rather than silently dropping a whole
publication unit.

PDF confidence levels have the following meaning:

| Level | Meaning | Reported band |
|---|---|---|
| `HIGH` | A published AGU layout was recognised, along with the abstract and the start of the references. | ±2% |
| `MEDIUM` | An AGU draft-manuscript layout was recognised. | ±6% |
| `LOW` | The layout was not recognised. Use the LaTeX source or manual counts. | ±15% |

Those bands are deliberately wider than the extraction noise alone. A typeset
PDF does not tokenise like its source — a display equation broken into text
fragments contributes several words instead of one, and citations and numbered
headings render differently — so the tracked draft fixture still differs from
its own LaTeX source by about 4%.

**The LaTeX path is therefore the more accurate of the two.** For a
threshold-critical submission, use the source, or enter the count supplied by
the submission system with `--words`.

## Included validation material

The tracked synthetic manuscript, `dummy_grl.tex`, exercises all major counted
and excluded categories and currently estimates to 7.662 PU (2,331 words, two
figures, one table). Its abstract is deliberately 163 words, so it also
demonstrates the GRL abstract-limit warning.

Copyrighted validation papers may be placed locally under `examples/` (or
`example/`). Both directories are ignored by Git; those papers must never be
committed or redistributed. The integration tests pick up whatever is there and
skip cleanly when the directory is empty, so a fresh clone still runs green.

Those tests assert properties every published AGU article must have — the layout
is recognised, front matter and references are outside the count, the vertical
"Downloaded from …" banner is not counted, and no numbered figure or table is
referenced without a matching caption — rather than numbers from one particular
file. The PDF path was calibrated against three real papers spanning the header
eras (JGR 2019, GRL 2024, JGR 2025).

Two things that calibration established, against expectation:

- Real AGU/Wiley articles are typeset as a **single wide column** with a narrow
  metadata rail, not two body columns, so no multi-column reading-order handling
  is needed.
- Published papers are detected reliably from the running head; the header
  carries the journal name and DOI in one block.

Known remaining imprecision in the PDF path: a display equation split across
several text fragments contributes a few words instead of one, and a small
number of table cells can survive on complex layouts. Both inflate the estimate
slightly, and the reported band is sized to cover them.

Run all tests with:

```powershell
python -m unittest discover -s tests -v
```

The suite resolves its fixtures relative to the repository, so it can be run
from any working directory.
