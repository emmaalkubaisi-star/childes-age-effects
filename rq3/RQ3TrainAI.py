# RQ3TrainAI.py
"""Step 1 of RQ3 (main-rq3-train-ai.py): the two AIs, trained (or read from Results when nothing they are made from
changed), with their checks, saved in Results."""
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
from rq3.SameNetwork import SameNetwork

LOG = "RQ3_train_ai_log.txt"
EXCEL = "RQ3_train_ai.xlsx"
PDF = "RQ3_train_ai.pdf"


def main(base: Path) -> None:
    """Run step 1. Everything printed also goes to Results\\RQ3_train_ai_log.txt.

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
    """Read the training samples of both AIs, train or read each AI, and save the Excel file and the PDF.

    Args:
        base: The project folder.
        results: The Results folder.
        log: Prints each line and writes it to the log file.
    """
    log.say(f"RQ3 step 1, the two AIs, run on {datetime.datetime.now():%d %b %Y %H:%M}")
    ais = RQ3AIs(base)
    try:
        ais.load_data(log)
    except (FileNotFoundError, ValueError) as e:
        log.say(str(e))
        sys.exit(1)
    ChildCodes.start(base)                  # no child names in Results: codes (key in Private\child_codes.xlsx)
    ChildCodes.register(ais.data.training + ais.data.kideval_training)
    try:
        ais.make(log, train=True)
        same = SameNetwork(ais.model, ais.kideval_model)
        same.make(results, log, train=True)
        log.say("Same-network check: each AI made again with its own version ...")
        same.own_check()
        for line in same.own_lines():
            log.say(line)
        excel, pdf = results / EXCEL, results / PDF
        report = RQ3Excel(ais.data, ais.model, ais.kideval_model, ais.device_name, torch.__version__, same=same)
        report.save_ai(excel)
        RQ3Report(ais.data, ais.model, ais.kideval_model, same=same).save_ai(pdf)
        ChildCodes.save()
    except PermissionError as e:
        log.say(f"Could not save {e.filename}. Close it (Excel or the PDF viewer) and run again.")
        sys.exit(1)
    log.say(f"Saved: {excel}")
    log.say(f"Saved: {pdf}")
    log.say(f"Saved: {log.path}")
