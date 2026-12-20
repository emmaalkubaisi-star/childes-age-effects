# RQ3TestAIReal.py
"""Step 3 of RQ3 (main-rq3-test-ai-real.py): the two AIs and KIDEVAL's table tested on real children, the test
corpora in TestData\\Typical (typically developing children)."""
from __future__ import annotations

import datetime
import sys
import traceback
from pathlib import Path

import torch

from common.ChildCodes import ChildCodes
from common.ConsoleLog import ConsoleLog
from rq3.RQ3AIs import RQ3AIs
from rq3.RQ3Excel import RQ3Excel
from rq3.RQ3Report import RQ3Report
from rq3.RQ3Result import RQ3Result
from rq3.SameNetwork import SameNetwork

LOG = "RQ3_test_ai_real_log.txt"
EXCEL = "RQ3_test_ai_real.xlsx"
PDF = "RQ3_test_ai_real.pdf"


def main(base: Path) -> None:
    """Run step 3. Everything printed also goes to Results\\RQ3_test_ai_real_log.txt.

    Args:
        base: The project folder (with TrainingData, TestData, KidEval and Results in it).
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
    """Read the two AIs and the test corpora, give every test sample its three scores, compare the norms, and save
    the Excel file and the PDF.

    Args:
        base: The project folder.
        results: The Results folder.
        log: Prints each line and writes it to the log file.
    """
    log.say(f"RQ3 step 3, the test on real children, run on {datetime.datetime.now():%d %b %Y %H:%M}")
    ais = RQ3AIs(base)
    try:
        ais.load_data(log)                  # the AIs' training samples: a saved AI is read only if they are the same
        ais.data.load_tests()
    except (FileNotFoundError, ValueError) as e:
        log.say(str(e))
        sys.exit(1)
    for line in ais.data.test_lines():
        log.say(line)
    data = ais.data
    ChildCodes.start(base)                  # no child names in Results: codes (key in Private\child_codes.xlsx)
    ChildCodes.register(data.training + [s for c in data.corpora for s in data.test[c]] + data.kideval_training)
    try:
        ais.make(log, train=False)
    except FileNotFoundError as e:
        log.say(str(e))
        sys.exit(1)
    result = RQ3Result(data, ais.model, ais.kideval_model)
    result.run()
    for line in result.console_lines():
        log.say(line)
    same = SameNetwork(ais.model, ais.kideval_model)
    try:
        same.make(results, log, train=False)
    except FileNotFoundError as e:
        log.say(str(e))
        sys.exit(1)
    same.run_real(data)
    for line in same.real_lines():
        log.say(line)
    excel, pdf = results / EXCEL, results / PDF
    try:
        RQ3Excel(data, ais.model, ais.kideval_model, ais.device_name, torch.__version__, result,
                 same).save_real(excel)
        RQ3Report(data, ais.model, ais.kideval_model, result, same).save_real(pdf)
        ChildCodes.save()
    except PermissionError as e:
        log.say(f"Could not save {e.filename}. Close it (Excel or the PDF viewer) and run again.")
        sys.exit(1)
    log.say(f"Saved: {excel}")
    log.say(f"Saved: {pdf}")
    log.say(f"Saved: {log.path}")
