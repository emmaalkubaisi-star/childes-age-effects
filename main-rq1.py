# main-rq1.py
"""Run on your own computer. RQ1: which measures change with age within each corpus?

Reads the corpora one by one, computes the measures for every sample, runs RQ1, and saves:
  Results\\RQ1_results.xlsx   all numbers (tests, samples, child means, checks, what was left out)
  Results\\RQ1_report.pdf     every plot in one file, page by page (plots only: the numbers and their
                              explanations are in the Excel file)
  Results\\RQ1_R_log.txt     the log of the mixed-model check in R (common\\RLog.py): the forms used, one line per
                              model, and R's messages
File problems (corrected ages, ages that look wrong, files that give no sample) are not in these two files: they
are in Results\\corpora_check.xlsx. The console still shows how many each corpus has, and the ages.

The 10 measures: MLU (morphemes), NDW and the 8 grammatical forms (common\\GrammaticalMeasures.py). To add a
measure: write a small class that inherits from Measure (see Ndw in common\\Measures.py) and add it to MEASURES
below. Nothing else needs to change. CHECK_MEASURES are counted for a check only and are not tested on their own:
the possessive 's plus the possessive pronouns (the possessive check, sheet Possessive check).

How the code is organised (one class per object, the operations are its methods):
  common\\   the shared classes
    ChatFile, Utterance, MorItem, Age   reading a .cha file
    Corpus      one corpus: which files, its age rules and known wrong ages, and its samples (Corpus.samples)
    Sample      one target child in one file, with its measures
    Measures    Measure (parent class), MluMorphemes, Ndw
    GrammaticalMeasures   GrammaticalForm (parent class of the 8 forms) and the 8 forms
    MainTierWords   the words of a main tier as the child said them, paired with their %mor items
    ExcelBook, PlotStyle, PdfReport   how the Excel files, the plots and the PDF are made
    RLog        the log of every run of R (Results\\RQ1_R_log.txt)
  rq1\\      the RQ1 analysis
    AgeTest     parent class of the two tests: Spearman (cross-sectional) and Rmcorr (longitudinal)
    Spearman    the test, one row per child, the Gleason mother/father check, the Garvey partner check,
                outliers from the age trend
    Rmcorr      the test (p and slope CI from the wild cluster bootstrap), the log-age and square-root checks,
                the checks of its assumptions, outliers from the child's own line
    CorrelationResult, ChildRow, FitPoint   small records the tests make
    RQ1Analysis runs a test per corpus and measure, then Benjamini-Hochberg
    RQ1MixedModel   the mixed-model check of the rmcorr tests, in R (RQ1MixedModels.R; R found as for RQ2)
    KidevalCheck    our MLU next to KIDEVAL's for every sample (KIDEVAL's outputs in KidEval\\all_files)
    RQ1Excel, RQ1Report, RQ1Plots   the Excel file, the PDF (a PdfReport) and its plot pages
  init\\     the four Init programs, which describe and check the data before the analysis (run by main-init.py)
Order when this program runs: Corpus.samples() (computes the measures) -> KidevalCheck.run() ->
RQ1Analysis.run() -> RQ1MixedModel.run() (R) -> RQ1Excel.save() -> RQ1Report.save() (which draws RQ1Plots).
The mixed-model check needs R with lme4 and lmerTest (as RQ2); without R it is listed in the sheet Not done and
everything else is saved as usual. To use another R, set RSCRIPT below to the full path of Rscript.exe.
The KIDEVAL check needs KIDEVAL's outputs in KidEval\\all_files (run in CLAN, with no database comparison; each
output named after its folder when its rows give no folder, e.g. Champaign.21p.kideval.xls); without them it is
not run and everything else is saved as usual.
Packages and versions: requirements.txt
"""
from __future__ import annotations

import sys
from pathlib import Path

from common.ChildCodes import ChildCodes
from common.RLog import RLog
from common.Corpus import Corpus
from common.GrammaticalMeasures import GrammaticalForm
from common.Measures import MluMorphemes, Ndw
from rq1.KidevalCheck import KidevalCheck
from rq1.RQ1Analysis import RQ1Analysis
from rq1.RQ1Excel import RQ1Excel
from rq1.RQ1MixedModel import RQ1MixedModel
from rq1.RQ1Report import RQ1Report

# The project folder = the folder this program is in
# Another folder can be given when running: python main-rq1.py D:\some\other\folder
BASE = Path(__file__).resolve().parent

MLU = MluMorphemes()
MEASURES = [MLU, Ndw()] + GrammaticalForm.all()   # MLU, NDW and the 8 grammatical forms
CHECK_MEASURES = GrammaticalForm.checks()          # for the checks only: the possessive 's + possessive pronouns
RSCRIPT = None                                     # None = find R; or the full path of Rscript.exe


def main(base: Path = BASE) -> None:
    """Run RQ1: read every corpus, compute the measures, run the tests and save the Excel file and the PDF in Results.

    Args:
        base: The project folder (with TrainingData and Results in it).
    """
    root = base / "TrainingData"
    results = base / "Results"                  # all program results go here
    excel = results / "RQ1_results.xlsx"
    pdf = results / "RQ1_report.pdf"
    if not root.is_dir():
        sys.exit(f"Data folder not found: {root}")

    folders, skipped = Corpus.folders(root)
    if skipped:
        print(f"Not used (left out of the project): {', '.join(skipped)}")
    if not folders:                              # nothing to analyse (wrong folder, or folder names spelt differently)
        sys.exit(f"No corpus folder found in {root}: expected {', '.join(Corpus.USED)}")

    # ---- step 1: read every corpus and compute the measures (check these counts in the console) ----
    ChildCodes.start(base)                       # no child names in Results: codes (key in Private\child_codes.xlsx)
    analysis = RQ1Analysis(MEASURES)
    for folder in folders:
        corpus = Corpus(folder)
        samples, file_problems = corpus.samples(MEASURES + CHECK_MEASURES)
        analysis.add(corpus, samples)
        ChildCodes.register(samples)
        used = [s for s in samples if not s.excluded]
        print(f"{corpus.name:<11} samples {len(samples):>4}, used {len(used):>4}, children used "
              f"{len({s.child for s in used}):>3}, left out (short or no age) {len(samples) - len(used):>3}, "
              f"file problems {len(file_problems)}")
        for _, file, problem in file_problems:
            if "age in @ID" in problem:                  # still used, so worth seeing right away
                print(f"    {file}: {problem[:110]}{'...' if len(problem) > 110 else ''}")

    # ---- step 2: check the morpheme count against KIDEVAL ----
    kideval = KidevalCheck(base / "KidEval" / "all_files")
    kideval.run(analysis.samples)
    for line in kideval.console_lines():
        print(line)

    # ---- step 3: the RQ1 tests ----
    analysis.run()
    print(f"RQ1 tests (* = {analysis.bh_label()}):")
    for line in analysis.console_lines():
        print("  " + line)

    # ---- step 3b: the mixed-model check of the rmcorr tests (in R; not one of the RQ1 tests) ----
    mixed = RQ1MixedModel(RSCRIPT, RLog(results / "RQ1_R_log.txt", "main-rq1.py"))
    mixed.run(analysis)
    for line in mixed.console_lines():
        print(line)

    # ---- step 4: save the Excel file and the PDF ----
    results.mkdir(exist_ok=True)
    try:
        RQ1Excel(analysis, MEASURES, kideval, mixed).save(excel)   # File problems: see init\Init_CorporaCheck.py
        RQ1Report(analysis, MEASURES).save(pdf)               # plots only
        ChildCodes.save()
    except PermissionError as e:
        sys.exit(f"Could not save {e.filename}. Close it (Excel or the PDF viewer) and run again.")
    print(f"Saved: {excel}")
    print(f"Saved: {pdf}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else BASE)
