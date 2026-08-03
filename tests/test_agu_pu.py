import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pymupdf

import agu_pu

# Fixtures are resolved from the repository, not the working directory, so the
# suite passes when run from anywhere.
DUMMY_TEX = str(REPO_ROOT / "dummy_grl.tex")
DUMMY_PDF = str(REPO_ROOT / "dummy_grl.pdf")


def _local_papers():
    """Real published AGU PDFs, if the user has put any here.

    They are copyrighted and gitignored, so these tests skip on a clean clone.
    Either spelling of the directory is accepted.
    """
    papers = []
    for directory in ("examples", "example"):
        papers.extend(sorted((REPO_ROOT / directory).glob("*.pdf")))
    return papers


class LatexCountingTests(unittest.TestCase):
    def test_current_template_metadata_and_pls_are_excluded(self):
        source = r"""
        \begin{document}
        \authors{Excluded Author}
        \authoraddr{Excluded Address}
        \authorrunninghead{Excluded Head}
        \titlerunninghead{Excluded Title}
        \keypoints{Excluded one}{Excluded two}{Excluded three}
        \begin{abstract}
        abstract kept
        \begin{plainlanguagesummary}excluded summary words\end{plainlanguagesummary}
        \end{abstract}
        \section{Introduction}body kept
        \section*{Open Research Statement}excluded repository words
        \acknowledgments acknowledgment kept
        \bibliography{refs}
        \appendix
        \section{Appendix A}appendix kept
        \end{document}
        """
        result = agu_pu.analyze_latex(source, words_per_cite=2)
        self.assertEqual(result.words, 11)

    def test_open_research_does_not_swallow_acknowledgment(self):
        source = r"""
        \begin{document}
        main kept
        \section*{Open Research}excluded words
        \acknowledgments acknowledgment words stay
        \bibliography{x}
        \end{document}
        """
        result = agu_pu.analyze_latex(source, words_per_cite=2)
        self.assertEqual(result.words, 5)

    def test_comments_do_not_create_floats(self):
        source = r"""
        \begin{document}
        % \begin{figure}
        % \caption{not real}
        % \end{figure}
        visible
        \end{document}
        """
        result = agu_pu.analyze_latex(source, words_per_cite=2)
        self.assertEqual((result.figures, result.tables), (0, 0))

    def test_commented_input_is_not_expanded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "hidden.tex").write_text("excluded hidden words", encoding="utf-8")
            (root / "main.tex").write_text(
                "% \\input{hidden}\n\\begin{document}kept\\end{document}",
                encoding="utf-8",
            )
            result = agu_pu.analyze_latex(
                agu_pu.read_tex(str(root / "main.tex")), words_per_cite=2
            )
            self.assertEqual(result.words, 1)

    def test_bibliography_label_resolves_citation(self):
        source = r"""
        \begin{document}
        Text \citep{smith}.
        \begin{thebibliography}{}
        \bibitem[Smith et~al.(2020)]{smith} Reference text.
        \end{thebibliography}
        \end{document}
        """
        result = agu_pu.analyze_latex(
            source, labels=agu_pu.extract_bibitem_labels(source)
        )
        self.assertEqual(result.words, 5)
        self.assertEqual(result.word_min, result.word_max)

    def test_natbib_citeauthoryear_label_uses_short_author_and_year(self):
        # natbib documents the three arguments as {full}{short}{year}
        # (natbib.pdf s8.3); apacite.bst emits them in that order too.
        label = r"\protect\citeauthoryear{Smith, Jones, and Doe}{Smith et~al.}{2020}"
        self.assertEqual(agu_pu._label_word_count(label), 4)

    def test_apacite_short_form_macros_are_expanded(self):
        # Real apacite .bbl output: the short form hides "et al." inside
        # \BOthers, so stripping macros blindly would count 1 word where AGU
        # prints "(Smith et al., 2020)".
        label = (
            r"\citeauthoryear {%" "\n"
            r"Smith%" "\n"
            r", Jones%" "\n"
            r"\BCBL {}\ \BBA {} Lee%" "\n"
            r"}{%" "\n"
            r"Smith%" "\n"
            r"\ \protect \BOthers {.}}{%" "\n"
            r"{\protect \APACyear {2020}}%" "\n"
            r"}"
        )
        self.assertEqual(agu_pu._label_word_count(label), 4)

    def test_plainnat_full_author_tail_is_not_counted(self):
        # plainnat/agufull build the label as short(year)full; only the part
        # through the year is printed for a subsequent citation.
        label = r"{\textit{Smith et~al.}(2020)\textit{Smith, Jones, and Lee}}"
        self.assertEqual(agu_pu._label_word_count(label), 4)

    def test_corporate_author_parenthesis_does_not_truncate_before_year(self):
        label = r"{NOAA (National Oceanic and Atmospheric Administration)(2020)}"
        self.assertEqual(agu_pu._label_word_count(label), 7)

    def test_unresolved_citation_has_range(self):
        source = r"\begin{document}Text \citep{missing}.\end{document}"
        result = agu_pu.analyze_latex(source)
        self.assertEqual((result.words, result.word_min, result.word_max), (3, 3, 5))
        self.assertTrue(result.warnings)

    def test_align_rows_count_as_separate_equations(self):
        source = r"""
        \begin{document}
        \begin{align}
        a &= b \\
        c &= d
        \end{align}
        \end{document}
        """
        result = agu_pu.analyze_latex(source, words_per_cite=2)
        self.assertEqual(result.words, 2)

    def test_plain_language_summary_can_be_included_explicitly(self):
        source = r"""
        \begin{document}
        main
        \begin{plainlanguagesummary}summary words\end{plainlanguagesummary}
        \end{document}
        """
        excluded = agu_pu.analyze_latex(source, words_per_cite=2)
        included = agu_pu.analyze_latex(
            source, include_pls=True, words_per_cite=2
        )
        self.assertEqual((excluded.words, included.words), (1, 3))

    def test_dummy_manuscript_regression(self):
        result = agu_pu.analyze_latex_file(DUMMY_TEX)
        self.assertEqual((result.figures, result.tables), (2, 1))
        self.assertEqual(result.words, 2331)
        self.assertFalse(result.warnings)


class ReportingTests(unittest.TestCase):
    def test_uncertain_range_does_not_claim_a_verdict(self):
        result = agu_pu.CountResult(
            words=5000,
            word_min=4950,
            word_max=5050,
            figures=2,
            tables=0,
            source_kind="test",
        )
        _, status = agu_pu._status_for(result, "grl")
        self.assertIn("UNCERTAIN", status)

    def test_jgr_report_does_not_assert_a_fee(self):
        result = agu_pu.CountResult(
            words=8000, figures=10, tables=0, source_kind="test"
        )
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            agu_pu.report_result(result, "jgr")
        output = stream.getvalue()
        self.assertIn("ABOVE 25-PU threshold", output)
        self.assertNotIn("EXCESS-LENGTH FEE", output)

    def test_commentary_enforces_display_element_limit(self):
        result = agu_pu.CountResult(
            words=100, figures=3, tables=0, source_kind="test"
        )
        _, status = agu_pu._status_for(result, "commentary")
        self.assertIn("OVER display-element", status)

    def test_manual_word_override_is_exact(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            agu_pu.main([DUMMY_TEX, "--words", "1000"])
        output = stream.getvalue()
        self.assertIn("1,000", output)
        self.assertIn("word count manually overridden", output)

    def test_negative_override_is_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                agu_pu.main([DUMMY_TEX, "--figures", "-1"])
        self.assertEqual(raised.exception.code, 2)


def _make_published_pdf(path: Path, extra_sidebar_words: int = 0) -> None:
    document = pymupdf.open()
    page = document.new_page(width=612, height=792)
    page.insert_textbox(
        pymupdf.Rect(115, 35, 575, 70),
        "Journal of Geophysical Research: Atmospheres   10.1029/TEST0001",
        fontsize=10,
    )
    page.insert_textbox(
        pymupdf.Rect(173, 110, 575, 145), "A title that must be excluded", fontsize=14
    )
    sidebar = "Key Points: " + "excluded " * (5 + extra_sidebar_words)
    page.insert_textbox(pymupdf.Rect(36, 155, 150, 350), sidebar, fontsize=8)
    page.insert_textbox(
        pymupdf.Rect(173, 250, 575, 330),
        "Abstract included abstract words.\n1. Introduction\nIncluded body words remain.",
        fontsize=9,
    )
    page.insert_textbox(
        pymupdf.Rect(173, 500, 575, 550),
        "Figure 1. Included figure caption words.",
        fontsize=9,
    )
    page.insert_textbox(pymupdf.Rect(36, 760, 575, 780), "AUTHOR ET AL. 1", fontsize=8)

    page = document.new_page(width=612, height=792)
    page.insert_textbox(
        pymupdf.Rect(115, 35, 575, 70),
        "Journal of Geophysical Research: Atmospheres   10.1029/TEST0001",
        fontsize=10,
    )
    page.insert_textbox(
        pymupdf.Rect(173, 95, 575, 120), "References", fontsize=11
    )
    page.insert_textbox(
        pymupdf.Rect(173, 125, 575, 300), "Excluded reference words " * 20, fontsize=8
    )
    page.insert_textbox(
        pymupdf.Rect(36, 95, 150, 260),
        "Acknowledgments Included acknowledgment words.",
        fontsize=8,
    )

    page = document.new_page(width=612, height=792)
    page.insert_textbox(
        pymupdf.Rect(115, 35, 575, 70),
        "Journal of Geophysical Research: Atmospheres   10.1029/TEST0001",
        fontsize=10,
    )
    page.insert_textbox(
        pymupdf.Rect(173, 95, 575, 180),
        "Appendix A\nAppendix words after references remain included.",
        fontsize=9,
    )
    document.save(path)
    document.close()


def _make_table_pdf(path: Path, cell_text: str) -> None:
    document = pymupdf.open()
    page = document.new_page(width=612, height=792)
    page.insert_textbox(
        pymupdf.Rect(115, 35, 575, 70),
        "Journal of Geophysical Research: Atmospheres 10.1029/TEST0002",
        fontsize=10,
    )
    page.insert_textbox(
        pymupdf.Rect(173, 200, 575, 280),
        "Abstract included words.\n1. Introduction\nBody words.",
        fontsize=9,
    )
    page.insert_textbox(
        pymupdf.Rect(173, 330, 575, 350),
        "Table 1. Included table caption.",
        fontsize=9,
    )
    xs = [173, 300, 430, 575]
    ys = [370, 400, 430]
    for x in xs:
        page.draw_line((x, ys[0]), (x, ys[-1]), color=(0, 0, 0), width=0.5)
    for y in ys:
        page.draw_line((xs[0], y), (xs[-1], y), color=(0, 0, 0), width=0.5)
    page.insert_text((185, 392), cell_text, fontsize=8)
    page.insert_text((315, 392), "other cells", fontsize=8)
    page.insert_text((185, 422), "second row", fontsize=8)

    page = document.new_page(width=612, height=792)
    page.insert_textbox(
        pymupdf.Rect(115, 35, 575, 70),
        "Journal of Geophysical Research: Atmospheres 10.1029/TEST0002",
        fontsize=10,
    )
    page.insert_textbox(pymupdf.Rect(173, 95, 575, 120), "References", fontsize=10)
    document.save(path)
    document.close()


class PDFCountingTests(unittest.TestCase):
    def test_coordinate_parser_ignores_sidebar_and_references(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "base.pdf"
            second = Path(directory) / "with-sidebar-noise.pdf"
            _make_published_pdf(first, extra_sidebar_words=0)
            _make_published_pdf(second, extra_sidebar_words=50)
            base = agu_pu.analyze_pdf(str(first))
            noisy = agu_pu.analyze_pdf(str(second))
            self.assertEqual(base.words, noisy.words)
            self.assertEqual((base.figures, base.tables), (1, 0))
            self.assertEqual(base.confidence, "high")

    def test_table_cells_are_excluded_but_caption_is_counted(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "short-cells.pdf"
            second = Path(directory) / "long-cells.pdf"
            _make_table_pdf(first, "cell")
            _make_table_pdf(second, "excluded " * 25)
            short = agu_pu.analyze_pdf(str(first))
            long = agu_pu.analyze_pdf(str(second))
            self.assertEqual((short.figures, short.tables), (0, 1))
            self.assertEqual(short.words, long.words)

    def test_missing_pymupdf_has_actionable_error(self):
        with mock.patch.dict("sys.modules", {"pymupdf": None}):
            with self.assertRaisesRegex(RuntimeError, "requires PyMuPDF"):
                agu_pu.analyze_pdf("anything.pdf")

    def test_local_published_pdf_integration_when_available(self):
        # Copyrighted papers are never committed, so these assertions describe
        # properties every published AGU article must have rather than numbers
        # from one specific file.  The former assertions (figures == 10,
        # 29.15 <= PU <= 29.45) were baselined against a private PDF using code
        # now known to have miscounted, so they were evidence of nothing.
        papers = _local_papers()
        if not papers:
            self.skipTest("local copyrighted validation PDFs are not present")
        for paper in papers:
            with self.subTest(paper=paper.name[:40]):
                result = agu_pu.analyze_pdf(str(paper))
                # A published Wiley/AGU layout must be recognised as such.
                self.assertEqual(result.confidence, "high")
                self.assertGreater(result.words, 1000)
                self.assertGreaterEqual(result.figures, 1)
                self.assertLessEqual(result.word_min, result.words)
                self.assertGreaterEqual(result.word_max, result.words)
                # Front matter, references and the vertical download banner
                # must all be outside the count.
                self.assertLess(result.words, 12000)

    def test_local_papers_exclude_reference_and_front_matter_text(self):
        papers = _local_papers()
        if not papers:
            self.skipTest("local copyrighted validation PDFs are not present")
        counted = []
        real = agu_pu.count_tokens
        try:
            agu_pu.count_tokens = lambda t: (counted.append(t), real(t))[1]
            agu_pu.analyze_pdf(str(papers[0]))
        finally:
            agu_pu.count_tokens = real
        body = "\n".join(counted)
        for banned in ("Downloaded from", "Key Points:", "Correspondence to:",
                       "Citation:", "This article has been accepted"):
            self.assertNotIn(banned, body)

    def test_local_papers_report_no_missing_display_elements(self):
        papers = _local_papers()
        if not papers:
            self.skipTest("local copyrighted validation PDFs are not present")
        for paper in papers:
            with self.subTest(paper=paper.name[:40]):
                result = agu_pu.analyze_pdf(str(paper))
                missed = [w for w in result.warnings if "no caption was matched" in w]
                self.assertEqual(missed, [])

    def test_tracked_dummy_pdf_agrees_with_its_own_latex_source(self):
        # This used to pass by 18 words against a 183-word error, i.e. it
        # asserted the bias was just small enough to hide.  Assert agreement
        # instead.  The residual is inherent: the PDF has no way to honour
        # LaTeX's "one word per inline $...$" rule, and section numbers are
        # separate tokens in the typeset output.
        pdf = agu_pu.analyze_pdf(DUMMY_PDF)
        tex = agu_pu.analyze_latex_file(DUMMY_TEX)
        self.assertEqual((pdf.figures, pdf.tables), (tex.figures, tex.tables))
        self.assertLess(abs(pdf.words - tex.words), 0.06 * tex.words)
        self.assertLessEqual(pdf.min_pu, tex.total_pu)
        self.assertGreaterEqual(pdf.max_pu, tex.total_pu)

    def test_draft_title_page_is_not_counted(self):
        # The AGU draft template puts the title, authors, affiliations and key
        # points on their own page and starts the abstract on page 2.
        pdf = agu_pu.analyze_pdf(DUMMY_PDF)
        counted = []
        real = agu_pu.count_tokens
        try:
            agu_pu.count_tokens = lambda t: (counted.append(t), real(t))[1]
            agu_pu.analyze_pdf(DUMMY_PDF)
        finally:
            agu_pu.count_tokens = real
        body = "\n".join(counted)
        for banned in ("Key Points:", "Corresponding author",
                       "Department of Ocean and Atmospheric Sciences"):
            self.assertNotIn(banned, body)
        self.assertGreater(pdf.words, 2000)


class SilentTruncationTests(unittest.TestCase):
    """Constructs that used to delete the rest of the manuscript in silence."""

    def setUp(self):
        self.source = Path(DUMMY_TEX).read_text(encoding="utf-8")
        self.labels = agu_pu.extract_bibitem_labels(self.source)

    def count(self, text):
        return agu_pu.analyze_latex(
            text, labels=agu_pu.extract_bibitem_labels(text)
        )

    def test_percent_encoded_url_does_not_truncate_the_document(self):
        mutated = self.source.replace(
            r"\section{Data and Methods}",
            "See \\url{https://example.org/get?a=1%26b=2}.\n"
            r"\section{Data and Methods}",
        )
        # "See" plus the sentence period survive; nothing else is lost.
        self.assertEqual(self.count(mutated).words, 2332)

    def test_row_spacing_is_not_parsed_as_display_math(self):
        mutated = self.source.replace(
            "Eastern boundary upwelling systems",
            "Eastern \\\\[4pt] boundary upwelling systems",
        )
        self.assertEqual(self.count(mutated).words, 2331)

    def test_display_math_after_a_line_break_still_counts(self):
        source = r"\begin{document}alpha beta \\\[ x=1 \] gamma\end{document}"
        result = agu_pu.analyze_latex(source, words_per_cite=2)
        # three prose words plus one equation word
        self.assertEqual(result.words, 4)

    def test_unmatched_dollar_warns_instead_of_swallowing_the_tail(self):
        source = r"\begin{document}one two $ three four five\end{document}"
        result = agu_pu.analyze_latex(source, words_per_cite=2)
        self.assertTrue(any("$" in w for w in result.warnings))
        self.assertEqual(result.confidence, "medium")

    def test_percent_inside_verbatim_is_not_a_comment(self):
        source = (
            "\\begin{document}\n\\begin{verbatim}\n"
            "modulo = 50 % 7 and these words survive\n"
            "\\end{verbatim}\nafter\n\\end{document}"
        )
        # modulo/50/7/and/these/words/survive + "after"; "=" and "%" are not
        # alphanumeric tokens and never counted.
        self.assertEqual(agu_pu.analyze_latex(source, words_per_cite=2).words, 8)

    def test_missing_input_target_is_reported(self):
        source = r"\begin{document}kept \input{sections/nowhere}\end{document}"
        with tempfile.TemporaryDirectory() as directory:
            main = Path(directory) / "main.tex"
            main.write_text(source, encoding="utf-8")
            result = agu_pu.analyze_latex_file(str(main))
        self.assertTrue(any("not found" in w for w in result.warnings))
        self.assertEqual(result.confidence, "medium")


class SupportingInformationTests(unittest.TestCase):
    def test_supportinginfo_command_ends_the_counted_manuscript(self):
        source = (
            r"\begin{document}" "\n"
            "main text words here\n"
            r"\supportinginfo{Title}" "\n"
            + ("supporting information prose " * 50) + "\n"
            r"\begin{figure}\caption{Figure S1. si}\end{figure}" "\n"
            r"\begin{table}\caption{Table S1. si}\end{table}" "\n"
            r"\end{document}"
        )
        result = agu_pu.analyze_latex(source, words_per_cite=2)
        self.assertEqual(result.words, 4)
        self.assertEqual((result.figures, result.tables), (0, 0))

    def test_supplementary_captions_are_not_display_elements(self):
        source = (
            r"\begin{document}" "\n"
            r"\begin{figure}\caption{Figure 1. counted}\end{figure}" "\n"
            r"\begin{figure}\caption{Figure S2. supplementary}\end{figure}" "\n"
            r"\end{document}"
        )
        result = agu_pu.analyze_latex(source, words_per_cite=2)
        self.assertEqual(result.figures, 1)


class SectionExclusionTests(unittest.TestCase):
    BODY = (
        r"\begin{document}" "\n"
        "body one two\n"
        r"\section*{%s}" "\n"
        "excluded alpha beta\n"
        r"\subsection*{Data Availability}" "\n"
        "excluded gamma delta\n"
        r"\subsection*{Software}" "\n"
        "excluded epsilon zeta\n"
        r"\section{Results}" "\n"
        "counted eta theta\n"
        r"\end{document}"
    )

    def test_nested_subsections_stay_excluded(self):
        result = agu_pu.analyze_latex(self.BODY % "Open Research", words_per_cite=2)
        # body(3) + "Results"(1) + counted(3)
        self.assertEqual(result.words, 7)

    def test_heading_variants_are_excluded(self):
        for title in (
            "Open Research", "Open Research Section", "Open Research:",
            "Data Availability Statement", "Code and Data Availability",
            "Data and Software Availability",
        ):
            source = (
                r"\begin{document}keep \section*{" + title
                + r"}one two three four five\end{document}"
            )
            with self.subTest(title=title):
                self.assertEqual(
                    agu_pu.analyze_latex(source, words_per_cite=2).words, 1
                )

    def test_ordinary_sections_are_still_counted(self):
        source = (
            r"\begin{document}keep \section*{Author Contributions}"
            r"one two three\end{document}"
        )
        self.assertEqual(agu_pu.analyze_latex(source, words_per_cite=2).words, 6)

    def test_subsection_level_excluded_heading_is_removed(self):
        source = (
            r"\begin{document}keep \subsection*{Open Research}"
            r"one two three\end{document}"
        )
        self.assertEqual(agu_pu.analyze_latex(source, words_per_cite=2).words, 1)


class ExcludedContentIsLengthInvariantTests(unittest.TestCase):
    """Doubling any excluded region must not change the counted words.

    This is the assertion that would have caught the original defects: it does
    not depend on a magic expected total, only on the exclusion actually
    happening.
    """

    TEMPLATE = (
        r"\begin{document}" "\n"
        r"\begin{keypoints}\item %(kp)s\end{keypoints}" "\n"
        r"\begin{abstract}abstract words\end{abstract}" "\n"
        r"\section*{Plain Language Summary}%(pls)s" "\n"
        r"\section{Introduction}real body words" "\n"
        r"\begin{table}\caption{Cap}\begin{tabular}{ll}%(cell)s\end{tabular}"
        r"\end{table}" "\n"
        r"\section*{Open Research}%(open)s" "\n"
        r"\begin{thebibliography}{}\bibitem{a}%(bib)s\end{thebibliography}" "\n"
        r"\end{document}"
    )

    def render(self, factor):
        filler = " ".join(["filler"] * (5 * factor))
        return self.TEMPLATE % {
            "kp": filler, "pls": filler, "cell": filler,
            "open": filler, "bib": filler,
        }

    def test_excluded_regions_do_not_affect_the_count(self):
        short = agu_pu.analyze_latex(self.render(1), words_per_cite=2)
        long = agu_pu.analyze_latex(self.render(20), words_per_cite=2)
        self.assertEqual(short.words, long.words)


class PolicyAndCliTests(unittest.TestCase):
    def test_commentary_reports_both_pu_and_element_violations(self):
        result = agu_pu.CountResult(
            words=20000, figures=3, tables=0, source_kind="test"
        )
        _, status = agu_pu._status_for(result, "commentary")
        self.assertIn("OVER limit", status)
        self.assertIn("display-element", status)

    def test_count_result_keeps_total_inside_its_range(self):
        for words, low, high in ((100, 150, 160), (100, 150, None), (100, 50, 80)):
            with self.subTest(words=words, low=low, high=high):
                result = agu_pu.CountResult(
                    words=words, word_min=low, word_max=high,
                    figures=0, tables=0, source_kind="test",
                )
                self.assertLessEqual(result.word_min, result.words)
                self.assertLessEqual(result.words, result.word_max)
                self.assertLessEqual(result.min_pu, result.total_pu)
                self.assertLessEqual(result.total_pu, result.max_pu)

    def test_added_agu_paper_types(self):
        for journal, limit in (
            ("review", 30), ("comment", 5), ("reply", 5), ("techreport", 13),
        ):
            with self.subTest(journal=journal):
                self.assertEqual(agu_pu.JOURNALS[journal][2], limit)

    def test_abstract_over_grl_limit_is_reported(self):
        result = agu_pu.analyze_latex_file(DUMMY_TEX)
        self.assertEqual(result.abstract_words, 163)
        self.assertTrue(agu_pu.sub_limit_warnings(result, "grl"))
        self.assertFalse(agu_pu.sub_limit_warnings(result, "jgr"))

    def test_key_point_limits_are_reported(self):
        result = agu_pu.CountResult(
            words=10, figures=0, tables=0, source_kind="test",
            key_points=["a", "b", "c", "d", "x" * 200],
        )
        messages = agu_pu.sub_limit_warnings(result, "grl")
        self.assertTrue(any("key points" in m for m in messages))
        self.assertTrue(any("characters" in m for m in messages))

    def test_sub_limits_are_skipped_when_not_recoverable(self):
        result = agu_pu.CountResult(
            words=10, figures=0, tables=0, source_kind="test"
        )
        self.assertEqual(agu_pu.sub_limit_warnings(result, "grl"), [])

    def test_exit_code_signals_over_limit(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            within = agu_pu.main([DUMMY_TEX])
            over = agu_pu.main([DUMMY_TEX, "--words", "20000"])
        self.assertEqual(within, 0)
        self.assertEqual(over, 1)

    def test_manual_override_clears_extraction_uncertainty(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            agu_pu.main([
                DUMMY_PDF, "--force-pdf", "--words", "2400",
                "--figures", "2", "--tables", "1",
            ])
        output = stream.getvalue()
        self.assertIn("Confidence: HIGH", output)
        self.assertNotIn("authoritative", output)

    def test_words_per_cite_does_not_claim_a_bibliography_failure(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            agu_pu.main([DUMMY_TEX, "--words-per-cite", "2"])
        self.assertNotIn("0 resolved from bibliography labels", stream.getvalue())

    def test_zero_words_per_cite_warns_that_citations_were_dropped(self):
        result = agu_pu.analyze_latex_file(DUMMY_TEX, words_per_cite=0)
        self.assertTrue(any("citation" in w for w in result.warnings))


class CaptionMatchingTests(unittest.TestCase):
    """Caption styles taken verbatim from real published AGU papers."""

    def match(self, text, bold=True):
        raw = {"lines": [{"spans": [{
            "text": text, "font": "STIX-Bold" if bold else "STIX-Regular",
            "flags": 16 if bold else 0,
        }]}]}
        block = agu_pu.PDFBlock(0, 0, (0.0, 0.0, 100.0, 10.0), text, raw)
        return agu_pu._caption_match(block)

    def test_wiley_table_caption_without_punctuation(self):
        # GRL 2024, 10.1029/2024GL110395 -- previously counted as 0 tables.
        match = self.match("Table 1\nProperties of the Six TGFs")
        self.assertIsNotNone(match)
        self.assertEqual(agu_pu._caption_identity(match), ("table", "1"))

    def test_classic_figure_caption(self):
        match = self.match("Figure 1. Map of the ALOFT detections")
        self.assertEqual(agu_pu._caption_identity(match), ("figure", "1"))

    def test_prose_reference_is_not_a_caption(self):
        for prose in (
            "Figure 3 demonstrates a robustness test of our method",
            "Table 2 shows results of the MLA, including the NLL",
            "Figure 1a shows four convective cloud systems imaged",
            "Figure 5, Panel (a). shows compatible altitude",
        ):
            with self.subTest(prose=prose[:32]):
                self.assertIsNone(self.match(prose, bold=False))

    def test_panel_letters_are_one_element(self):
        first = self.match("Figure 1a. Left panel")
        second = self.match("Figure 1b. Right panel")
        self.assertEqual(
            agu_pu._caption_identity(first), agu_pu._caption_identity(second)
        )

    def test_continued_table_is_the_same_element(self):
        first = self.match("Table 1\nSummary of 24 Flickering Gamma-Ray Flashes")
        second = self.match("Table 1\nContinued")
        self.assertEqual(
            agu_pu._caption_identity(first), agu_pu._caption_identity(second)
        )

    def test_supplementary_caption_is_skipped(self):
        match = self.match("Figure S1. Supporting figure")
        self.assertEqual(agu_pu._caption_identity(match)[1], "S1")

    def test_weak_separator_requires_bold(self):
        self.assertIsNotNone(self.match("Table 1\nProperties", bold=True))
        self.assertIsNone(self.match("Table 1\nProperties", bold=False))


class InteractiveChooserTests(unittest.TestCase):
    """`python agu_pu.py` with no argument shows a file picker."""

    def choose(self, replies, directory=None, force_pdf=False):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            with mock.patch("builtins.input", side_effect=replies):
                result = agu_pu.choose_file_interactively(
                    directory or str(REPO_ROOT), force_pdf=force_pdf
                )
        return result, stream.getvalue()

    def test_listing_offers_the_tracked_manuscripts(self):
        (path, reason), output = self.choose(["2"])
        self.assertEqual(reason, "selected")
        self.assertIn("dummy_grl.pdf", output)
        self.assertIn("dummy_grl.tex", output)
        self.assertTrue(path.endswith(".tex"))

    def test_selecting_a_pdf_notes_the_sibling_tex(self):
        (path, _), output = self.choose(["1"])
        self.assertIn("matching .tex will be used", output)
        self.assertTrue(path.endswith(".pdf"))

    def test_force_pdf_does_not_promise_the_sibling_tex(self):
        _, output = self.choose(["1"], force_pdf=True)
        self.assertNotIn("matching .tex will be used", output)

    def test_invalid_input_reprompts(self):
        (path, reason), output = self.choose(["99", "abc", "2"])
        self.assertEqual(output.count("Invalid selection."), 2)
        self.assertEqual(reason, "selected")
        self.assertTrue(path.endswith(".tex"))

    def test_quit_is_not_an_error(self):
        (path, reason), _ = self.choose(["q"])
        self.assertIsNone(path)
        self.assertEqual(reason, "quit")

    def test_eof_is_reported_as_aborted(self):
        (path, reason), _ = self.choose(EOFError())
        self.assertIsNone(path)
        self.assertEqual(reason, "aborted")

    def test_empty_directory_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            (path, reason), output = self.choose([], directory=directory)
        self.assertIsNone(path)
        self.assertEqual(reason, "empty")
        self.assertIn("No .tex", output)

    def test_main_with_no_argument_analyses_the_chosen_file(self):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            with mock.patch(
                "agu_pu.choose_file_interactively",
                return_value=(DUMMY_TEX, "selected"),
            ):
                code = agu_pu.main([])
        self.assertEqual(code, 0)
        self.assertIn("7.662 PU", stream.getvalue())

    def test_main_exit_codes_for_abandoned_selection(self):
        for reason, expected in (("quit", 0), ("aborted", 2), ("empty", 2)):
            with self.subTest(reason=reason):
                with contextlib.redirect_stdout(io.StringIO()):
                    with mock.patch(
                        "agu_pu.choose_file_interactively",
                        return_value=(None, reason),
                    ):
                        self.assertEqual(agu_pu.main([]), expected)


class LatexHygieneTests(unittest.TestCase):
    def test_bare_tabular_cells_are_excluded(self):
        source = (
            r"\begin{document}keep \begin{tabular}{lcr}"
            r"x & y & z \\ p & q & r \\ \end{tabular}\end{document}"
        )
        self.assertEqual(agu_pu.analyze_latex(source, words_per_cite=2).words, 1)

    def test_footnote_text_is_not_counted(self):
        source = r"\begin{document}main text here\footnote{not counted}\end{document}"
        self.assertEqual(agu_pu.analyze_latex(source, words_per_cite=2).words, 3)

    def test_macro_definitions_do_not_leak_their_bodies(self):
        for definition in (
            r"\newcommand{\ncar}[1]{National Center for Atmospheric Research}",
            r"\def\ncar{National Center for Atmospheric Research}",
        ):
            with self.subTest(definition=definition):
                source = r"\begin{document}keep " + definition + r"\end{document}"
                self.assertEqual(
                    agu_pu.analyze_latex(source, words_per_cite=2).words, 1
                )

    def test_starred_spacing_commands_consume_their_argument(self):
        source = r"\begin{document}\vspace*{12pt} real words here\end{document}"
        self.assertEqual(agu_pu.analyze_latex(source, words_per_cite=2).words, 3)

    def test_unnumbered_caption_text_is_counted(self):
        source = (
            r"\begin{document}\begin{figure}"
            r"\caption*{Unnumbered caption words here.}\end{figure}\end{document}"
        )
        result = agu_pu.analyze_latex(source, words_per_cite=2)
        self.assertEqual(result.words, 4)
        self.assertEqual(result.figures, 1)

    def test_text_between_two_document_environments_is_ignored(self):
        source = (
            "\\begin{document}first one\\end{document}\n"
            "LEAKED WORDS HERE\n"
            "\\begin{document}second\\end{document}"
        )
        self.assertEqual(agu_pu.analyze_latex(source, words_per_cite=2).words, 2)

    def test_nested_matrix_rows_are_not_separate_equations(self):
        source = (
            "\\begin{document}\\begin{align}\n"
            "A &= \\begin{pmatrix} a \\\\ b \\end{pmatrix} \\\\\n"
            "C &= d\n\\end{align}\\end{document}"
        )
        self.assertEqual(agu_pu.analyze_latex(source, words_per_cite=1).words, 2)

    def test_citation_nested_in_an_optional_note_is_counted(self):
        _, keys, _, _, _ = agu_pu.process_citations(
            r"text \citep[see][and \citealp{z}]{a,b}", 1
        )
        self.assertEqual(keys, 3)

    def test_removed_legacy_wrappers_are_gone(self):
        for name in (
            "latex_word_count", "extract_pdf_text",
            "pdf_word_count_and_floats", "report",
        ):
            with self.subTest(name=name):
                self.assertFalse(hasattr(agu_pu, name))


if __name__ == "__main__":
    unittest.main()
