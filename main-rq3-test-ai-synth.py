# main-rq3-test-ai-synth.py
"""Run on your own computer. RQ3 step 2: the AIs tested on synthetic children with a known level (the gold standard).
Run step 1 (main-rq3-train-ai.py) first; main-rq3.py runs steps 1, 2 and 3 one after the other.

How often does each RQ3 norm (mlu-replicate-ai, kideval-engu-toyplay-ai, kideval-table) give a synthetic child the
level that a published rule gives it? The synthetic children are a table of numbers, not CHILDES files: every whole
month of the training ages (1;09-3;00) with every MLU from 1.0 to 5.0 in steps of 0.1. Two rules give each one its
known level, side by side:
  brown-stages          our rule on Brown's stages: the stage expected at the age (Miller & Chapman 1981, Table 6:
                        I at 21-26 months, II at 27-30, III at 31-34, Early IV at 35-36) is typical; one stage
                        below or above is low or high; two or more is very low or very high
  miller-chapman-1981   the mean and SD Miller & Chapman (1981) predict from age, with the lines of RQ3
The limits of the two rules are in the notes of the Excel file.
The same-network check: when the two AIs chose different versions of the network, each AI made with the other AI's
version in step 1 judges the same synthetic children, to see whether the version changes the agreement.

Reads KIDEVAL's norm and the training samples of both AIs (only to make sure the saved AIs were made from them; TestData
is not read), then the two AIs from Results\\RQ3_model.pt and Results\\RQ3_model_kideval.pt, and the two AIs of the
same-network check. If an AI cannot be read, it stops and says to run step 1.

Saves
  Results\\RQ3_test_ai_synth.xlsx     first the summary (which norm agrees with which rule), then the agreement, the
                                     same for each level of the rule, the level tables, the typical MLUs and the
                                     norms at each age, every synthetic child, the rules, the same-network check
                                     and the About notes (with the limitations)
  Results\\RQ3_test_ai_synth.pdf      pictures only: the agreement as bars, the level maps and the same-network
                                     check
  Results\\RQ3_test_ai_synth_log.txt  everything printed on the screen during the run

How the code is organised:
  rq3\\RQ3TestAISynth     this step
  rq3\\SyntheticChildren  the synthetic children, the two rules, the levels and the agreement; the Excel file
  rq3\\SyntheticReport    the PDF
  rq3\\RQ3AIs             KIDEVAL's norm, the training samples of both AIs, and the AIs (read)
  rq3\\SameNetwork        the AIs of the same-network check (read) and their agreement with the rules
"""
from __future__ import annotations

import sys
from pathlib import Path

from rq3 import RQ3TestAISynth

# The project folder = the folder this program is in
# Another folder can be given when running: python main-rq3-test-ai-synth.py D:\some\other\folder
BASE = Path(__file__).resolve().parent


def main(base: Path = BASE) -> None:
    """Run RQ3 step 2.

    Args:
        base: The project folder.
    """
    RQ3TestAISynth.main(base)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else BASE)
