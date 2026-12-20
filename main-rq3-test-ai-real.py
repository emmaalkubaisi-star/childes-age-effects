# main-rq3-test-ai-real.py
"""Run on your own computer. RQ3 step 3: the AIs tested on real children, the test corpora in TestData. Run step 1
(main-rq3-train-ai.py) first; main-rq3.py runs steps 1, 2 and 3 one after the other.

Run main-init.py (or init\\Init_TestCorporaCheck.py alone) before this step: it checks the test corpora and moves
every file RQ3 cannot use to TestData\\excluded (it should move none).

Reads KIDEVAL's norm, the training samples of both AIs (to make sure the saved AIs were made from them), and the test
corpora: every folder in TestData\\Typical (typically developing children). A test sample is used with the same
rules as RQ1, only inside the training ages (1;09-3;00, in whole months as written), and not when its file is
already in KIDEVAL's database (kideval-engu-toyplay-ai has seen it). Then it reads the two AIs from
Results\\RQ3_model.pt and Results\\RQ3_model_kideval.pt; if an AI cannot be read, it stops and says to run step 1.

Every test sample gets three scores, each (MLU - mean) / SD, and a group by the 1 and 2 SD lines (very low, low,
typical, high, very high):
  mlu-replicate-ai, kideval-engu-toyplay-ai, and kideval-table (KIDEVAL's database mean and SD for the sample's
  6-month band). The RQ3 result: how many samples are in a different group with mlu-replicate-ai than with
  kideval-engu-toyplay-ai (yes+ = a higher group with mlu-replicate-ai, yes- = a lower group), for each test corpus;
  the same for each AI against kideval-table. The groups: with each norm, how many samples are in each of the five
  groups, for each test corpus and for all test samples.
The same-network check: the two AIs can choose different versions of the network. Then the RQ3 result is counted again
with each AI made in step 1 with the other AI's version, for the two pairs that share a network.
MLU is our own count from %mor for every test sample (common\\Measures.py, MluMorphemes), as in RQ1 and RQ2.

Saves
  Results\\RQ3_test_ai_real.xlsx     the result, the samples in each group, the group changes, the same-network
                                    check, every test sample with its three scores, the test corpora, and the
                                    About notes
  Results\\RQ3_test_ai_real.pdf      plots only (no child names)
  Results\\RQ3_test_ai_real_log.txt  everything printed on the screen during the run
  Private\\child_codes.xlsx          the key from the child and file codes to the children and files (never share it)

How the code is organised:
  rq3\\RQ3TestAIReal   this step
  rq3\\RQ3AIs          KIDEVAL's norm, the training samples of both AIs, and the AIs (read)
  rq3\\RQ3Data         the test corpora and their samples, with the kideval-table score
  rq3\\RQ3Result       the three scores for every test sample, the groups, the comparisons and the samples in each group
  rq3\\SameNetwork     the same-network check (the AIs made with the other AI's version, read; their RQ3 result)
  rq3\\RQ3Excel, rq3\\RQ3Report   the Excel file and the PDF
"""
from __future__ import annotations

import sys
from pathlib import Path

from rq3 import RQ3TestAIReal

# The project folder = the folder this program is in
# Another folder can be given when running: python main-rq3-test-ai-real.py D:\some\other\folder
BASE = Path(__file__).resolve().parent


def main(base: Path = BASE) -> None:
    """Run RQ3 step 3.

    Args:
        base: The project folder.
    """
    RQ3TestAIReal.main(base)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else BASE)
