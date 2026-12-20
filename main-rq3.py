# main-rq3.py
"""Run on your own computer. RQ3: does pooling corpora that do not agree make an AI learn the differences between the
corpora instead of child development? The same AI is trained twice, with the same recipe: on the corpora whose MLU
replicates (mlu-replicate-ai) and on KIDEVAL's database, which pools corpora without checking that they agree
(kideval-engu-toyplay-ai). Both judge the same children; KIDEVAL's own table (kideval-table) is shown next to them.

This program runs the three steps one after the other. Each step is also a program of its own, so a step can be run
alone (steps 2 and 3 need step 1 first):
  1. main-rq3-train-ai.py       the two AIs: trained (or read from Results when nothing they are made from changed),
                                with their checks. Results\\RQ3_train_ai.xlsx, .pdf, _log.txt; the AIs in
                                Results\\RQ3_model.pt and Results\\RQ3_model_kideval.pt
  2. main-rq3-test-ai-synth.py  the test on synthetic children with a known level (the gold standard), next to two
                                published rules. Results\\RQ3_test_ai_synth.xlsx, .pdf, _log.txt
  3. main-rq3-test-ai-real.py   the test on real children: the test corpora in TestData\\Typical (typically
                                developing children). Results\\RQ3_test_ai_real.xlsx, .pdf, _log.txt
Each step writes its own log. If a step stops with an error, the next steps do not run.

Before step 3, run main-init.py (or init\\Init_TestCorporaCheck.py alone): it checks the test corpora and moves every
file RQ3 cannot use to TestData\\excluded. The method is explained in RQ3_methods_and_plots.docx; the test corpora in
test_data.docx.
To run on GPU use:
python -m pip uninstall -y torch
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu132
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
"""
from __future__ import annotations

import sys
from pathlib import Path

from rq3 import RQ3TestAIReal, RQ3TestAISynth, RQ3TrainAI

# The project folder = the folder this program is in
# Another folder can be given when running: python main-rq3.py D:\some\other\folder
BASE = Path(__file__).resolve().parent

STEPS = ((1, "the two AIs", RQ3TrainAI), (2, "the test on synthetic children", RQ3TestAISynth),
         (3, "the test on real children", RQ3TestAIReal))


def main(base: Path = BASE) -> None:
    """Run the three RQ3 steps one after the other, each with its own main().

    Args:
        base: The project folder.
    """
    for number, what, step in STEPS:
        print(f"\n===== RQ3 step {number} of {len(STEPS)}: {what} =====")
        step.main(base)
    print("\nRQ3: all three steps are done.")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else BASE)
