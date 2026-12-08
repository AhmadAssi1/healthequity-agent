"""Attach descriptions to figures in ReportLab's A4 reports."""

from contextlib import contextmanager

from reportlab.pdfbase.pdfdoc import (
    PDFArray,
    PDFDictionary,
    PDFName,
    PDFString,
    PDFtrue,
)
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Image


class FigureTaggedCanvas(Canvas):
    def __init__(self, *args, **kwargs):
        kwargs.update(lang="en", pdfVersion=(1, 4))
        super().__init__(*args, **kwargs)
        self._page_descriptions = []
        self._figure_refs = []
        self._parent_entries = []

    @contextmanager
    def figure(self, description):
        mcid = len(self._page_descriptions)
        self._page_descriptions.append(description)
        self.addLiteral(f"/Figure <</MCID {mcid}>> BDC")
        try:
            yield
        finally:
            self.addLiteral("EMC")

    def showPage(self):
        super().showPage()
        if not self._page_descriptions:
            return

        # ReportLab registers the finished page in showPage. Add its structure
        # parent key to the page dictionary and relate the MCIDs to figure tags.
        page = self._doc.Pages.pages[-1]
        page_key = len(self._parent_entries) // 2
        page.StructParents = page_key
        page.__NoDefault__ = [*page.__NoDefault__, "StructParents"]
        page_ref = self._doc.Reference(page)
        if page_key == 0:
            root = PDFDictionary({"Type": PDFName("StructTreeRoot")})
            self._document_tag = PDFDictionary({"Type": PDFName("StructElem"), "S": PDFName("Document"),
                                                "P": self._doc.Reference(root)})
            self._document_tag_ref = self._doc.Reference(self._document_tag)
            self._parent_tree = PDFDictionary()
            root["K"] = self._document_tag_ref
            root["ParentTree"] = self._doc.Reference(self._parent_tree)
            self._doc.Catalog.StructTreeRoot = root
            self._doc.Catalog.MarkInfo = PDFDictionary({"Marked": PDFtrue})

        page_figures = [self._doc.Reference(PDFDictionary({
            "Type": PDFName("StructElem"), "S": PDFName("Figure"), "P": self._document_tag_ref,
            "Pg": page_ref, "K": mcid, "Alt": PDFString(description),
        })) for mcid, description in enumerate(self._page_descriptions)]
        self._figure_refs.extend(page_figures)
        self._parent_entries.extend((page_key, PDFArray(page_figures)))
        self._document_tag["K"] = PDFArray(self._figure_refs)
        self._parent_tree["Nums"] = PDFArray(self._parent_entries)
        self._page_descriptions.clear()


class TaggedFigure(Image):
    def __init__(self, stream, *, width, height, alt_text):
        super().__init__(stream, width=width, height=height)
        self.alt_text = alt_text

    def draw(self):
        with self.canv.figure(self.alt_text):
            super().draw()
