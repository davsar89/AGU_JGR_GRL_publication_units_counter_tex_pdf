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
- JGR research articles use 25 PU as the overlength threshold. Whether a fee is
  charged depends on the journal and Open Access status; this script does not
  infer fees.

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
| `commentary` | AGU Commentary | Hard cap of 6 PU and no more than two figures/tables combined. |
| `frontier` | GRL Frontier article | Hard cap of 19 PU. |

### Options

| Option | Behavior |
|---|---|
| `--words N` | Use an authoritative manual word count. |
| `--figures N`, `--tables N` | Override detected display-element counts. |
| `--words-per-cite N` | Force a contribution per citation key. By default compiled `.bbl` labels are used, with a 2-4 word range for unresolved keys. |
| `--words-per-eq N` | Set the TeX math contribution; default is one word per inline span, equation, or top-level aligned row. |
| `--include-pls` | Include the PLS for comparison, although AGU excludes it. |
| `--force-pdf` | Analyze the PDF even when matching LaTeX exists. |
| `--verbose` | Show parser diagnostics. |

## Accuracy and confidence

The LaTeX parser supports both `agujournal2019` and the current
[`agujournal2025` template](https://github.com/AGU-Publications/agujournal2025-latex-template).
It strips comments before expanding includes, understands both template
metadata styles, keeps acknowledgments and appendices, and counts only active
figure/table environments.

LaTeX still cannot expand arbitrary custom macros or conditionals. Unresolved
citations therefore produce a word range rather than a false claim of exactness.

The PDF parser uses coordinates, columns, font information, image rectangles,
and table detection. For published AGU/Wiley layouts it separates first-page
sidebars, running headers, figure artwork, references, acknowledgments, and
appendices. PDF font encoding and formula fragmentation still introduce small
uncertainty, which is shown as a PU range. If that range crosses a journal limit,
the script reports `UNCERTAIN` instead of declaring the paper within or over.

PDF confidence levels have the following meaning:

- `HIGH`: a published AGU layout, Abstract column, and References boundary were
  recognized.
- `MEDIUM`: an AGU draft-manuscript layout was recognized, but its wider
  uncertainty is retained.
- `LOW`: the layout was not recognized; use manual counts or LaTeX source for a
  submission decision.

For a threshold-critical submission, use the LaTeX source or enter the word
count supplied by the submission system with `--words`.

## Included validation material

The tracked synthetic manuscript, `dummy_grl.tex`, exercises all major counted
and excluded categories and currently estimates to about 7.66 PU.

Copyrighted validation papers may be placed locally under `example/`. PDFs in
that directory are ignored by Git and must not be committed or redistributed.
Optional integration tests skip cleanly when no local PDF fixture is present.

Run all tests with:

```powershell
python -m unittest discover -s tests -v
```
