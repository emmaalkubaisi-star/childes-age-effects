# SensitivityReport.py
"""The PDF of one RQ2 sensitivity test: the usual RQ2 plots of the test's own run (plots only; the comparison with the
main run is in the test's Excel file)."""
from __future__ import annotations

from typing import TYPE_CHECKING

from rq2.RQ2Analysis import RQ2Analysis
from rq2.RQ2Report import RQ2Report

if TYPE_CHECKING:                                        # only for the type hints (SensitivityTest imports this file)
    from rq2.SensitivityTest import SensitivityTest


class SensitivityReport(RQ2Report):
    """Builds Results\\RQ2_report_<test>.pdf. It is an RQ2Report of the test's own run: plots only, with the test's
    name at the top right of every page. What the test changed, the counts of each verdict (main run and test), the
    verdicts that change and the pairs' shared ages, children and samples are tables, so they are in the test's Excel
    file only (SensitivityTest.first_sheets). No child names."""

    def __init__(self, test: SensitivityTest, main: RQ2Analysis):
        """Set up the report; save() draws the pages and writes the PDF.

        Args:
            test: The sensitivity test, after run().
            main: The main run.
        """
        super().__init__(test.analysis)
        self.test = test
        self.main = main
        self.label = f"RQ2 {test.LABEL}"

