# main-rq3-train-ai.py
"""Run on your own computer. RQ3 step 1: the two AIs. main-rq3.py runs steps 1, 2 and 3 one after the other.

The same AI is trained twice, with the same recipe:
  mlu-replicate-ai         on Manchester and Champaign (pair C, the pair whose MLU replicated in RQ2), at the ages
                           they share (1;09-3;00)
  kideval-engu-toyplay-ai  on KIDEVAL's database (KidEval\\database\\engu_toyplay_db.cut, a copy of the file in
                           CLAN's lib\\kideval folder) at the same whole months, after a check that it gives exactly
                           the norms KIDEVAL prints (the KIDEVAL outputs in KidEval\\test 1 and KidEval\\test 2)
Each AI is learned by small neural networks (PyTorch, on the GPU if there is one): each version of the network (size
and training length) is checked by leaving one child out at a time, with 10 random starts; the best version
is trained 10 times on all training samples, the average of the 10 is the AI's norm, and its SD is calibrated on the
left-out children. This takes a long time.

The same-network check: the two AIs can choose different versions of the network. Then each AI is also made with the
version the other AI chose (rq3\\SameNetwork; a few minutes), and saved, so that steps 2 and 3 can count their results
with both AIs on the same network. Each main AI is also made again with its own version: it must give its saved norm
again (the console shows the largest difference).

An AI is saved in Results\\RQ3_model.pt (mlu-replicate-ai) and Results\\RQ3_model_kideval.pt
(kideval-engu-toyplay-ai). The next run reads it from there instead of training it again, unless the training
samples, the settings or the model code changed. To train both again, delete the two files. The two AIs of the
same-network check are saved in Results\\RQ3_model_same_network.pt and Results\\RQ3_model_kideval_same_network.pt.

Saves
  Results\\RQ3_train_ai.xlsx     the norms month by month, the check of each AI, KIDEVAL's norm, the training samples
                                of both AIs, the norms of the same-network check and the About notes
  Results\\RQ3_train_ai.pdf      plots only: the two AIs with their training samples, the check of each AI, and each
                                AI with the other AI's version
  Results\\RQ3_train_ai_log.txt  everything printed on the screen during the run
  Private\\child_codes.xlsx      the key from the child and file codes to the children and files (never share it)

How the code is organised:
  rq3\\RQ3TrainAI   this step
  rq3\\RQ3AIs       KIDEVAL's norm, the training samples of both AIs, and the AIs (trained or read)
  rq3\\RQ3Data      the training samples (and, in step 3, the test samples)
  rq3\\NormModel    an AI norm (with rq3\\NormNetwork): the check of each version, the choice, the final networks
  rq3\\SameNetwork  the same-network check: each AI made with the other AI's version
  rq3\\RQ3Excel, rq3\\RQ3Report   the Excel file and the PDF
"""
from __future__ import annotations

import sys
from pathlib import Path

from rq3 import RQ3TrainAI

# The project folder = the folder this program is in
# Another folder can be given when running: python main-rq3-train-ai.py D:\some\other\folder
BASE = Path(__file__).resolve().parent


def main(base: Path = BASE) -> None:
    """Run RQ3 step 1.

    Args:
        base: The project folder.
    """
    RQ3TrainAI.main(base)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else BASE)
