# RQ3TestAISynth.py
"""Step 2 of RQ3 (main-rq3-test-ai-synth.py): the two AIs and KIDEVAL's table tested on synthetic children with a known
level (the gold standard), next to two published rules."""
from __future__ import annotations

import datetime
import sys
import traceback
from pathlib import Path

from common.ConsoleLog import ConsoleLog
from rq3.RQ3AIs import RQ3AIs
from rq3.RQ3Data import RQ3Data
from rq3.SameNetwork import SameNetwork
from rq3.SyntheticChildren import SyntheticChildren
from rq3.SyntheticReport import SyntheticReport

LOG = "RQ3_test_ai_synth_log.txt"
EXCEL = "RQ3_test_ai_synth.xlsx"
PDF = "RQ3_test_ai_synth.pdf"


def main(base: Path) -> None:
    """Run step 2. Everything printed also goes to Results\\RQ3_test_ai_synth_log.txt.

    Args:
        base: The project folder (with TrainingData, KidEval and Results in it).
    """
    results = base / "Results"
    log = ConsoleLog(results / LOG)
    try:
        run(base, results, log)
    except Exception:                       # an error: its message goes into the log too, then the program stops
        log.say(traceback.format_exc())
        raise
    finally:
        log.close()


def run(base: Path, results: Path, log: ConsoleLog) -> None:
    """Read the two AIs, give every synthetic child its level by the two rules and by the three norms, count how often
    they agree, and save the Excel file and the PDF.

    Args:
        base: The project folder.
        results: The Results folder.
        log: Prints each line and writes it to the log file.
    """
    log.say(f"RQ3 step 2, the test on synthetic children, run on {datetime.datetime.now():%d %b %Y %H:%M}")
    ais = RQ3AIs(base)
    try:
        ais.load_data(log)                  # the AIs' training samples: a saved AI is read only if they are the same
        ais.make(log, train=False)
        same = SameNetwork(ais.model, ais.kideval_model)
        same.make(results, log, train=False)
    except (FileNotFoundError, ValueError) as e:
        log.say(str(e))
        sys.exit(1)
    norms = {RQ3Data.OUR_AI: ais.model.predict, RQ3Data.KIDEVAL_AI: ais.kideval_model.predict,
             RQ3Data.KIDEVAL_TABLE: SyntheticChildren.table_norm(ais.norm)}
    synthetic = SyntheticChildren(norms, *ais.data.training_months())
    try:
        synthetic.run()
    except ValueError as e:                 # a KIDEVAL band was not read
        log.say(str(e))
        sys.exit(1)
    for line in synthetic.console_lines():
        log.say(line)
    if not same.same_version:
        same.run_synthetic(*ais.data.training_months())
        for line in same.synth_lines():
            log.say(line)
    excel, pdf = results / EXCEL, results / PDF
    try:
        synthetic.save_excel(excel, same)
        SyntheticReport(synthetic, same).save(pdf)
    except PermissionError as e:
        log.say(f"Could not save {e.filename}. Close it (Excel or the PDF viewer) and run again.")
        sys.exit(1)
    log.say(f"Saved: {excel}")
    log.say(f"Saved: {pdf}")
    log.say(f"Saved: {log.path}")
