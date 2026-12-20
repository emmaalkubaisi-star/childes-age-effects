# main-rq2-sensitivity.py
"""Run on your own computer. The two RQ2 sensitivity tests: RQ2 run again on data changed in one
way, and compared with the main run. The main RQ2 analysis (main-rq2.py) is not changed in any way.

  Test 1, less strict data: the short Wells files (fewer than 50 usable utterances) are used again
  Test 2, stricter data:    the thin end bands and the RQ1 outliers are left out

Reads the corpora once (the same samples as RQ1 and RQ2), runs the main RQ2 analysis as a baseline (it is not saved
again: it is Results\\RQ2_results.xlsx), then each test, and saves for each test its own files:
  Results\\RQ2_results_test1.xlsx, Results\\RQ2_report_test1.pdf
  Results\\RQ2_results_test2.xlsx, Results\\RQ2_report_test2.pdf
and the log of every R run (the main run and each test) in Results\\RQ2_sensitivity_R_log.txt (common\\RLog.py).
Each Excel file starts with the comparison with the main run (which verdicts change, and whether the change is small
or big), then holds all the usual RQ2 sheets of the test's own run. Each PDF holds the usual RQ2 plots of the test's
own run (plots only: the comparison is a set of tables, so it is in the Excel file).

The console says for each test whether the result is small or big. Two cross-checks first: the main run must give
the same verdicts as Results\\RQ2_results.xlsx, and the outliers
must be the same as in Results\\RQ1_results.xlsx (sheet Outliers).

Needs R with lme4, lmerTest, pbkrtest, future and future.apply, as main-rq2.py. Takes about three times as long as
main-rq2.py (three RQ2 runs), plus the RQ1 tests that find the outliers again.

How the code is organised:
  rq2\\SensitivityTest     the two tests (ShortWellsTest, StricterDataTest): how each changes the data, the
                          comparison with the main run, the Excel file
  rq2\\SensitivityReport   the PDF of one test
  everything else is the RQ2 code of main-rq2.py, used as it is (RQ2Analysis, RQ2Excel, RQ2Report)
"""
from __future__ import annotations

import sys
from pathlib import Path

from common.ChildCodes import ChildCodes
from common.Corpus import Corpus
from common.GrammaticalMeasures import GrammaticalForm
from common.Measures import MluMorphemes, Ndw
from common.RLog import RLog
from rq2.MixedModels import MixedModels
from rq2.RQ2Analysis import RQ2Analysis
from rq2.SensitivityTest import SensitivityTest, ShortWellsTest, StricterDataTest

# The project folder = the folder this program is in
# Another folder can be given when running: python main-rq2-sensitivity.py D:\some\other\folder
BASE = Path(__file__).resolve().parent

MEASURES = [MluMorphemes(), Ndw()] + GrammaticalForm.all()   # the same 10 measures as main-rq2.py
TESTS = [ShortWellsTest, StricterDataTest]   # the tests to run; take one out of the list to run only the other
RSCRIPT = None             # None = find R; or the full path, e.g. r"C:\Program Files\R\R-4.6.1\bin\Rscript.exe"
WORKERS = 3                # R sessions that fit the models at the same time (1 = one at a time)


def main(base: Path = BASE) -> None:
    """Run the main RQ2 analysis and the sensitivity tests, and save each test's Excel file and PDF.

    Args:
        base: The project folder (with TrainingData and Results in it).
    """
    root = base / "TrainingData"
    results = base / "Results"
    if not root.is_dir():
        sys.exit(f"Data folder not found: {root}")
    try:
        models = MixedModels(RSCRIPT, WORKERS, RLog(results / "RQ2_sensitivity_R_log.txt", "main-rq2-sensitivity.py"))
    except FileNotFoundError as e:
        sys.exit(str(e))
    print(f"R: {models.rscript}")

    # ---- step 1: read every corpus and compute the measures (the same samples as RQ1 and RQ2) ----
    folders, skipped = Corpus.folders(root)
    if skipped:
        print(f"Not used (left out of the project): {', '.join(skipped)}")
    if not folders:                              # nothing to analyse (wrong folder, or folder names spelt differently)
        sys.exit(f"No corpus folder found in {root}: expected {', '.join(Corpus.USED)}")
    ChildCodes.start(base)                       # no child names in Results: codes (key in Private\child_codes.xlsx)
    corpora = []
    for folder in folders:
        corpus = Corpus(folder)
        samples, _ = corpus.samples(MEASURES)
        corpora.append((corpus, samples))
        ChildCodes.register(samples)
        used = [s for s in samples if not s.excluded]
        print(f"{corpus.name:<11} used samples {len(used):>4}, children {len({s.child for s in used}):>3}")

    # ---- step 2: the main RQ2 run, as the baseline (not saved again) ----
    print("Main RQ2 run (the baseline), fitting the mixed models in R ...")
    main_run = RQ2Analysis(MEASURES)
    for corpus, samples in corpora:
        main_run.add(corpus, samples)
    try:
        main_run.run(models)
    except RuntimeError as e:
        sys.exit(str(e))
    print("  " + SensitivityTest.same_as_saved(main_run, results / "RQ2_results.xlsx"))

    # ---- step 3: each test: change the data, run RQ2, compare, save its own Excel file and PDF ----
    results.mkdir(exist_ok=True)
    conclusions = []
    for test_class in TESTS:
        test = test_class(MEASURES)
        print(f"\n{test.TITLE}")
        print("  Changing the data and fitting the mixed models in R ...")
        try:
            test.run(corpora, models)
        except RuntimeError as e:
            sys.exit(str(e))
        check = test.cross_check(results)
        if check:
            print("  " + check)
        for line in test.summary_lines(main_run):
            print("  " + line)
        try:
            excel, pdf = test.save(results, main_run)
            ChildCodes.save()
        except PermissionError as e:
            sys.exit(f"Could not save {e.filename}. Close it (Excel or the PDF viewer) and run again.")
        print(f"  Saved: {excel}")
        print(f"  Saved: {pdf}")
        conclusions.append(f"{test.LABEL}: {test.conclusion(main_run)}")

    print("\nIn short:")
    for line in conclusions:
        print("  " + line)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else BASE)
