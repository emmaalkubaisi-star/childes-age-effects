# RQ3AIs.py
"""The two AIs of RQ3 and what they are made from: KIDEVAL's norm (kideval-table), the training samples of both AIs,
and the two trained AIs, read from Results or trained (step 1, main-rq3-train-ai.py)."""
from __future__ import annotations

from pathlib import Path

import torch

from common.ConsoleLog import ConsoleLog
from rq3.KidevalNorm import KidevalNorm
from rq3.NormModel import NormModel
from rq3.RQ3Data import RQ3Data


class RQ3AIs:
    """What every RQ3 step needs: KIDEVAL's norm, the training samples of both AIs (RQ3Data, without the test corpora)
    and the two AIs: mlu-replicate-ai (Results\\RQ3_model.pt) and kideval-engu-toyplay-ai
    (Results\\RQ3_model_kideval.pt).

    Step 1 (train=True) trains an AI when its saved file is not there or was made from other training samples,
    settings or model code (NormModel.load), and saves it; otherwise it reads it. Steps 2 and 3 (train=False) only
    read the saved AIs: if one cannot be read, they stop and say to run step 1 first. To train both AIs again, delete
    the two .pt files and run step 1.
    """

    FILES = {RQ3Data.OUR_AI: "RQ3_model.pt", RQ3Data.KIDEVAL_AI: "RQ3_model_kideval.pt"}

    def __init__(self, base: Path):
        """Set the folders; nothing is read yet.

        Args:
            base: The project folder (with TrainingData, KidEval and Results in it).
        """
        self.base = base
        self.results = base / "Results"
        self.norm: KidevalNorm | None = None
        self.data: RQ3Data | None = None
        self.model: NormModel | None = None              # mlu-replicate-ai
        self.kideval_model: NormModel | None = None      # kideval-engu-toyplay-ai
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_name = (torch.cuda.get_device_name(0) if self.device.type == "cuda"
                            else "CPU (PyTorch found no GPU)")

    def load_data(self, log: ConsoleLog) -> None:
        """Read KIDEVAL's norm (its outputs in KidEval), the training corpora of mlu-replicate-ai and KIDEVAL's
        database (with the check that it gives KIDEVAL's norm), and print them.

        Args:
            log: Prints each line and writes it to the log file.

        Raises:
            FileNotFoundError, ValueError: If something is missing or does not fit (the message says what).
        """
        self.norm = KidevalNorm([self.base / "KidEval" / name for name in RQ3Data.KIDEVAL_OUTPUTS])
        for line in self.norm.lines():
            log.say(line)
        self.data = RQ3Data(self.base, self.norm)
        self.data.load_training()
        self.data.load_database()
        for line in self.data.training_lines():
            log.say(line)

    def make(self, log: ConsoleLog, train: bool) -> None:
        """Read both AIs from Results, or (step 1) train and save the ones that cannot be read.

        Args:
            log: Prints each line and writes it to the log file.
            train: True in step 1; False in steps 2 and 3, which only read the AIs.

        Raises:
            FileNotFoundError: In steps 2 and 3, if an AI cannot be read (step 1 has not made it yet).
            PermissionError: If a file cannot be saved (it is open).
        """
        log.say(f"Device: {self.device_name}; PyTorch {torch.__version__}")
        self.model = self.one(NormModel(self.data.training, self.device, RQ3Data.OUR_AI), log, train)
        self.kideval_model = self.one(NormModel(self.data.kideval_training, self.device, RQ3Data.KIDEVAL_AI), log,
                                      train)

    def one(self, model: NormModel, log: ConsoleLog, train: bool) -> NormModel:
        """Read one AI from its saved file, or train it and save it.

        Args:
            model: The AI, with its training samples, not trained yet.
            log: Prints each line and writes it to the log file.
            train: Whether it may be trained.

        Returns:
            The AI, read or trained.

        Raises:
            FileNotFoundError: If it cannot be read and may not be trained.
        """
        saved = self.results / self.FILES[model.label]
        if model.load(saved):
            log.say(f"{model.label} read from {saved}")
        elif not train:
            raise FileNotFoundError(f"{model.label}: {saved} is not there, or it was made from other training samples, "
                                    "settings or model code. Run main-rq3-train-ai.py first (step 1).")
        else:
            log.say(f"Training {model.label}: {len(NormModel.VERSIONS)} versions x {NormModel.RUNS} random starts x "
                    f"{len(model.children)} children left out, then the final networks ...")
            model.run()
            model.save(saved)
            log.say(f"Saved: {saved}")
        if train:                                    # step 1 shows the check of each AI
            for line in model.console_lines():
                log.say(line)
        return model
