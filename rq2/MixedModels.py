# MixedModels.py
"""Fits the RQ2 mixed models in R: writes the data to a file, runs rq2\\RQ2Models.R with Rscript, reads the
results back."""
from __future__ import annotations

import csv
import glob
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from common.RLog import RLog
from rq2.ModelFit import ModelFit


class MixedModels:
    """The bridge to R (the one part of the project that is not Python; RQ2_methods_and_plots.docx, 1.6).

    R fits the models with the small-sample correction for mixed models (Satterthwaite degrees of freedom,
    lmerTest); for the models that ask for it, also with Kenward-Roger (pbkrtest), for the Kenward-Roger check. All
    the models of one run go to R in one file and come back in one file, so R is started once.
    With workers above 1, that many R sessions fit the models at the same time (the R packages future and
    future.apply); the results are the same as with one. RQ2Models.R can also be run on its own.
    With a log (RLog), every run of R is written to it: the forms used, one line per model and R's messages.
    """

    SCRIPT = Path(__file__).resolve().with_name("RQ2Models.R")
    # where R is usually installed on Windows; the newest version found is used
    WINDOWS_R = r"C:\Program Files\R\R-*\bin\Rscript.exe"

    def __init__(self, rscript: str | Path | None = None, workers: int = 1, log: RLog | None = None):
        """Find Rscript.

        Args:
            rscript: The full path of Rscript.exe, or None to look for it (the PATH, then the usual Windows folder).
            workers: How many R sessions fit the models at the same time (1 = one at a time).
            log: The R log of the program (e.g. Results\\RQ2_R_log.txt), or None for no log.
        """
        self.rscript = self.find(rscript)
        self.workers = workers
        self.log = log
        self.versions: list[str] = []                    # R, lme4, lmerTest (and pbkrtest) versions of the last fit()
        self.residuals: list[dict] = []                  # key, row, fitted, residual of the last fit()

    @classmethod
    def find(cls, rscript: str | Path | None = None) -> Path:
        """Find Rscript.

        Args:
            rscript: A path to use, or None to look for it.

        Returns:
            The path of Rscript.

        Raises:
            FileNotFoundError: If Rscript cannot be found.
        """
        if rscript is not None:
            if Path(rscript).is_file():
                return Path(rscript)
            raise FileNotFoundError(f"Rscript not found at {rscript}")
        on_path = shutil.which("Rscript")
        if on_path:
            return Path(on_path)
        installed = sorted(glob.glob(cls.WINDOWS_R), key=cls._version)
        if installed:
            return Path(installed[-1])
        raise FileNotFoundError("Rscript not found: install R, or give its path (RSCRIPT in main-rq2.py), e.g. "
                                r"C:\Program Files\R\R-4.6.1\bin\Rscript.exe")

    @staticmethod
    def _version(path: str) -> tuple[int, ...]:
        """The R version in a path like ...\\R-4.6.1\\bin\\Rscript.exe, for sorting.

        Args:
            path: The path of an Rscript.exe.

        Returns:
            The version numbers, e.g. (4, 6, 1); () if there are none.
        """
        folder = Path(path).parent.parent.name               # 'R-4.6.1'
        return tuple(int(x) for x in folder[2:].split(".") if x.isdigit())

    def fit(self, rows: list[dict]) -> dict[tuple[str, str], ModelFit]:
        """Fit every model in R.

        Args:
            rows: One dict per sample with key, second, child, age, value and random, and begin and end (the start
                and the end of the shared ages on the same age scale; a row without them gets NA, and then
                'level_start' and 'level_end' are NA) (PairMeasure.rows()), and kenward_roger (1 = also the
                Kenward-Roger numbers for this model; a row without it gets NA = not).

        Returns:
            (key, term) -> ModelFit, for the terms 'intercept', 'age', 'level', 'rate', 'age_second', 'level_start'
            and 'level_end' of every key; se_kr, df_kr and p_kr are nan for the models without Kenward-Roger.

        Raises:
            RuntimeError: If R stops with an error (its message is included).
        """
        columns = ["key", "second", "child", "age", "value", "random", "begin", "end", "kenward_roger"]
        with tempfile.TemporaryDirectory() as folder:
            data, out = Path(folder) / "rq2_input.csv", Path(folder) / "rq2_output.csv"
            with open(data, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=columns)
                writer.writeheader()
                writer.writerows({c: r.get(c, "NA") for c in columns} for r in rows)
            start = time.perf_counter()
            done = subprocess.run([str(self.rscript), str(self.SCRIPT), str(data), str(out), str(self.workers)],
                                  capture_output=True, text=True)
            seconds = time.perf_counter() - start
            if done.returncode != 0:
                self._log(rows, [], [], seconds, done)
                raise RuntimeError(f"R stopped with an error:\n{done.stderr[-2000:]}")
            with open(out, encoding="utf-8") as f:
                fits = {(r["key"], r["term"]): ModelFit(r["key"], r["term"], self._num(r["estimate"]),
                                                       self._num(r["se"]), self._num(r["df"]), self._num(r["p"]),
                                                       r["form"], r["notes"], int(r["children"]), int(r["samples"]),
                                                       self._num(r["se_kr"]), self._num(r["df_kr"]),
                                                       self._num(r["p_kr"]))
                        for r in csv.DictReader(f)}
            with open(out.with_name("rq2_output_residuals.csv"), encoding="utf-8") as f:
                self.residuals = [{"key": r["key"], "row": int(r["row"]), "fitted": self._num(r["fitted"]),
                                   "residual": self._num(r["residual"])} for r in csv.DictReader(f)]
            self.versions = out.with_name("rq2_output_versions.txt").read_text(encoding="utf-8").splitlines()
        self._log(rows, [(f.key, f.form, f.notes, f.children, f.samples) for (key, term), f in fits.items()
                         if term == "level"], self.versions, seconds, done)
        return fits

    def _log(self, rows: list[dict], models: list[tuple], versions: list[str], seconds: float,
             done: subprocess.CompletedProcess) -> None:
        """Write one run of R to the log, if there is one (RLog.add()).

        Args:
            rows: The rows that went to R (fit()).
            models: One (key, form used, forms dropped, children, samples) per model; empty if R stopped.
            versions: The R and package versions.
            seconds: How long R ran.
            done: R's exit code and output.
        """
        if self.log is not None:
            self.log.add(self.rscript, str(self.SCRIPT.relative_to(self.SCRIPT.parent.parent)), self.workers, len(rows),
                         models, versions, seconds, done.returncode, done.stdout, done.stderr,
                         {str(r.get("child", "")) for r in rows})

    @staticmethod
    def _num(text: str) -> float:
        """A number from R's output; R writes a missing number as NA.

        Args:
            text: The text of one cell.

        Returns:
            The number, or nan for NA or an empty cell.
        """
        return float("nan") if text in ("NA", "", "NaN") else float(text)
