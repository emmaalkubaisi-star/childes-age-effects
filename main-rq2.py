# main-rq2.py
"""Run on your own computer. RQ2: when two corpora differ mainly in one or two named factors, do their age effects
replicate at the ages they share? If not, do they differ in level or in rate?

Reads the corpora one by one (the same samples as RQ1), runs RQ2 and saves:
  Results\\RQ2_results.xlsx   all numbers: the comparison table (which measures replicate at which margin), the
                              differences, the checks, the margins in each measure's own units, and the About notes
  Results\\RQ2_report.pdf     the plots
  Results\\RQ2_R_log.txt     the log of R (common\\RLog.py): the forms used, one line per model, and R's messages
The method is explained in RQ2_methods_and_plots.docx.

The three pairs (common\\CorpusPair.py), each compared only at its shared ages:
  A  Manchester and Wells        recording situation
  B  Gleason and Garvey          conversation partner
  C  Manchester and Champaign    country and place
For each pair and measure, one linear mixed model, fitted in R (rq2\\RQ2Models.R, called by rq2\\MixedModels.py):
the difference in level (at the middle of the shared ages) and in rate between the two corpora, on the pair's z
scale. Each difference is
tested for 'different' and for 'equivalent' (TOST) at the margins 0.2 (planned), 0.5 and 0.7 (checks), with
Benjamini-Hochberg over the 60 differences. The band tests: the two lines within half an age band (3 months of the
pair's growth), or within one band (6 months), at the start and at the end of the shared ages, each with its own
Benjamini-Hochberg. A clear difference in level or rate is never counted as replicated. The level checks compare
the level at three other ages: the start of the shared ages, the mean age and the balanced mean age. The
Kenward-Roger check runs the main test again with Kenward-Roger standard errors and degrees of freedom in place of
Satterthwaite's.

R does the mixed models (as for the RQ1 mixed-model check): they need R with the packages lme4 and lmerTest,
pbkrtest for the Kenward-Roger check, and future and future.apply to fit several models at the same time
(install.packages(c("lme4", "lmerTest", "pbkrtest", "future", "future.apply"))). R is found on the PATH or in
C:\\Program Files\\R; to use another one, set RSCRIPT below to the full path of Rscript.exe. WORKERS below is how
many R sessions fit the models at the same time.

How the code is organised:
  rq2\\   the RQ2 analysis
    PairMeasure     one pair and one measure: the samples at the shared ages, on the pair's z scale
    MixedModels     the bridge to R: writes the data, runs RQ2Models.R, reads the results (ModelFit records)
    Difference      one level or rate difference: CIs, the two tests, BH, the outcome at a margin
    PerChildCheck   the per-child check (each child counts once)
    RQ2Analysis     runs everything: the models, BH, the band test, the checks (with the Kenward-Roger check), the
                    comparison table
    RQ2Excel, RQ2Report, RQ2Plots   the Excel file, the PDF and its plot pages
Order when this program runs: Corpus.samples() -> RQ2Analysis.run() (CorpusPair, PairMeasure, MixedModels.fit(),
Difference.adjust(), the checks) -> RQ2Excel.save() -> RQ2Report.save().
"""
from __future__ import annotations

import sys
from pathlib import Path

from common.ChildCodes import ChildCodes
from common.RLog import RLog
from common.Corpus import Corpus
from common.GrammaticalMeasures import GrammaticalForm
from common.Measures import MluMorphemes, Ndw
from rq2.MixedModels import MixedModels
from rq2.RQ2Analysis import RQ2Analysis
from rq2.RQ2Excel import RQ2Excel
from rq2.RQ2Report import RQ2Report

# The project folder = the folder this program is in
# Another folder can be given when running: python main-rq2.py D:\some\other\folder
BASE = Path(__file__).resolve().parent

MEASURES = [MluMorphemes(), Ndw()] + GrammaticalForm.all()   # MLU, NDW and the 8 grammatical forms, as in RQ1
RSCRIPT = None             # None = find R; or the full path, e.g. r"C:\Program Files\R\R-4.6.1\bin\Rscript.exe"
WORKERS = 3                # R sessions that fit the models at the same time (1 = one at a time)


def main(base: Path = BASE) -> None:
    """Run RQ2: read every corpus, compute the measures, fit the models and save the Excel file and the PDF.

    Args:
        base: The project folder (with TrainingData and Results in it).
    """
    root = base / "TrainingData"
    results = base / "Results"
    excel = results / "RQ2_results.xlsx"
    pdf = results / "RQ2_report.pdf"
    if not root.is_dir():
        sys.exit(f"Data folder not found: {root}")
    try:
        models = MixedModels(RSCRIPT, WORKERS, RLog(results / "RQ2_R_log.txt", "main-rq2.py"))
    except FileNotFoundError as e:
        sys.exit(str(e))
    print(f"R: {models.rscript}")

    # ---- step 1: read every corpus and compute the measures (the same samples as RQ1) ----
    folders, skipped = Corpus.folders(root)
    if skipped:
        print(f"Not used (left out of the project): {', '.join(skipped)}")
    if not folders:                              # nothing to analyse (wrong folder, or folder names spelt differently)
        sys.exit(f"No corpus folder found in {root}: expected {', '.join(Corpus.USED)}")
    ChildCodes.start(base)                       # no child names in Results: codes (key in Private\child_codes.xlsx)
    analysis = RQ2Analysis(MEASURES)
    for folder in folders:
        corpus = Corpus(folder)
        samples, _ = corpus.samples(MEASURES)
        analysis.add(corpus, samples)
        ChildCodes.register(samples)
        used = [s for s in samples if not s.excluded]
        print(f"{corpus.name:<11} used samples {len(used):>4}, children {len({s.child for s in used}):>3}")

    # ---- step 2: the models (R) and the tests ----
    print("Fitting the mixed models in R (about 1-5 minutes) ...")
    try:
        analysis.run(models)
    except RuntimeError as e:
        sys.exit(str(e))
    for pair in analysis.pairs:
        print(pair.console_line())
    print(f"Software: {', '.join(analysis.versions)}")
    print("RQ2 differences (second corpus minus first, z scale; outcomes after Benjamini-Hochberg):")
    for line in analysis.console_lines():
        print("  " + line)
    print("Which measures replicate (mixed model):")
    for pair, margin, reading, yes, no, unclear, flat, which in analysis.summary_rows(analysis.main):
        print(f"  pair {pair}, margin {margin} ({reading}): replicated {yes}, not replicated {no}, "
              f"inconclusive {unclear}, no age effect {flat}"
              + (f" ({which})" if which else ""))
    print("Level checks (age 0 at another age), all pairs together:")
    summary = [r for r in analysis.level_check_summary() if r[0] != analysis.MAIN_LABEL]
    for check in dict.fromkeys(r[0] for r in summary):
        rows = [r for r in summary if r[0] == check]
        print(f"  {check}: age 0 at most {rows[0][2]} months from the middle, level moves at most {rows[0][3]} SD; "
              f"same verdict as the main test: " + ", ".join(f"{r[8]} ({r[1]})" for r in rows))
    pairs = analysis.kenward_roger_rows()
    if pairs:
        ratios = [k.se / d.se for k, d in pairs]
        print(f"Kenward-Roger check: SE {min(ratios):.3f} to {max(ratios):.3f} times Satterthwaite's, df "
              f"{min(k.df - d.df for k, d in pairs):+.1f} to {max(k.df - d.df for k, d in pairs):+.1f}; "
              f"same verdict as the main test: "
              + ", ".join(f"{r[5]} ({r[0]})" for r in analysis.kenward_roger_summary()))
        for r in analysis.kenward_roger_summary():
            if r[6]:
                print(f"  differs at {r[0]}: {r[6]}")
    for row in analysis.not_run:
        print(f"  not done: {row}")

    # ---- step 3: save the Excel file and the PDF ----
    results.mkdir(exist_ok=True)
    try:
        RQ2Excel(analysis).save(excel)
        RQ2Report(analysis).save(pdf)
        ChildCodes.save()
    except PermissionError as e:
        sys.exit(f"Could not save {e.filename}. Close it (Excel or the PDF viewer) and run again.")
    print(f"Saved: {excel}")
    print(f"Saved: {pdf}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else BASE)
