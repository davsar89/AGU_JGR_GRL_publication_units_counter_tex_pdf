import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import pymupdf

import agu_pu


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
        label = r"\protect\citeauthoryear{Smith et~al.}{Smith, Jones, and Doe}{2020}"
        self.assertEqual(agu_pu._label_word_count(label), 4)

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
        result = agu_pu.analyze_latex_file("dummy_grl.tex")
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
            agu_pu.main(["dummy_grl.tex", "--words", "1000"])
        output = stream.getvalue()
        self.assertIn("1,000", output)
        self.assertIn("word count manually overridden", output)

    def test_negative_override_is_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                agu_pu.main(["dummy_grl.tex", "--figures", "-1"])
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
        papers = list(Path("example").glob("*.pdf"))
        if not papers:
            self.skipTest("local copyrighted validation PDF is not present")
        result = agu_pu.analyze_pdf(str(papers[0]))
        self.assertEqual((result.figures, result.tables), (10, 0))
        self.assertEqual(result.confidence, "high")
        self.assertGreaterEqual(result.total_pu, 29.15)
        self.assertLessEqual(result.total_pu, 29.45)
        self.assertGreater(result.min_pu, 25)

    def test_tracked_dummy_pdf_range_contains_latex_result(self):
        pdf = agu_pu.analyze_pdf("dummy_grl.pdf")
        tex = agu_pu.analyze_latex_file("dummy_grl.tex")
        self.assertEqual(pdf.confidence, "medium")
        self.assertLessEqual(pdf.min_pu, tex.total_pu)
        self.assertGreaterEqual(pdf.max_pu, tex.total_pu)


if __name__ == "__main__":
    unittest.main()
