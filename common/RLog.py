# RLog.py
"""A text log of every run of R in one program, kept in Results."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path

from common.ChildCodes import ChildCodes


class RLog:
    """The log of the R runs of one program, e.g. Results\\RQ2_R_log.txt.

    R writes no log of its own: the Excel files only keep the model forms (sheet Model notes) and the versions (sheet
    About), and R's own messages were shown only when R stopped. Each run of R adds one block here: when it ran,
    Rscript, the R script, the workers, the R and package versions, how many samples and models went to R, how long
    it took, R's exit code, how often each model form was used, one line per model (key, form used, forms dropped and
    why, children, samples), and everything R printed (stdout and stderr). A run where R stops is logged too, before
    the program stops.
    Children appear as 'corpus:child' in model keys ('B|MLU|without Garvey:ZED'); while ChildCodes is started they
    are written as codes ('Garvey C03'), as in the Excel files, so the log has no child names.
    """

    def __init__(self, path: Path, program: str):
        """Start the log file (a new run of the program replaces the old log).

        Args:
            path: The log file, e.g. Results\\RQ2_R_log.txt.
            program: The program, e.g. 'main-rq2.py'.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.runs = 0
        path.write_text(f"R log of {program}\nStarted: {self._now()}\n", encoding="utf-8")

    @staticmethod
    def _now() -> str:
        """The date and time now, e.g. '2026-11-29 03:52:10'.

        Returns:
            The date and time.
        """
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def add(self, rscript: Path, script: str, workers: int, samples: int, models: list[tuple], versions: list[str],
            seconds: float, returncode: int, stdout: str, stderr: str, children: set[str]) -> None:
        """Add the block of one run of R.

        Args:
            rscript: The Rscript that ran.
            script: The R script, inside the project, e.g. 'rq2\\RQ2Models.R'.
            workers: How many R sessions fitted the models at the same time.
            samples: How many rows (samples) went to R.
            models: One (key, form used, forms dropped, children, samples) per model; empty if R stopped.
            versions: The R and package versions (empty if R stopped before writing them).
            seconds: How long R ran.
            returncode: R's exit code (0 = R finished).
            stdout: What R printed.
            stderr: R's messages.
            children: The child ids in the data ('corpus:child'), to write them as codes.
        """
        self.runs += 1
        forms = Counter("failed" if str(m[1]).startswith("failed") else str(m[1]) for m in models)
        lines = ["", f"== R run {self.runs}, {self._now()} ==",
                 f"Rscript: {rscript}",
                 f"Script: {script}",
                 f"Workers: {workers}",
                 f"Software: {', '.join(versions) if versions else '(not written: R stopped)'}",
                 f"Input: {samples} rows (samples), {len(models)} models",
                 f"Time: {seconds:.1f} s",
                 f"Exit code: {returncode}" + ("" if returncode == 0 else " (R stopped with an error)")]
        if models:
            lines.append("Forms used: " + ", ".join(f"{form} {n}" for form, n in forms.most_common()))
            lines.append("Models (key | form used | forms dropped | children | samples):")
            lines += [f"  {key} | {form} | {notes} | {n_children} | {n_samples}"
                      for key, form, notes, n_children, n_samples in models]
        lines.append("R output: " + (stdout.strip() or "(none)"))
        lines.append("R messages: " + (stderr.strip() or "(none)"))
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(self.coded("\n".join(lines), children) + "\n")

    @staticmethod
    def coded(text: str, children: set[str]) -> str:
        """Write the child ids in a text as codes while ChildCodes is started (ChildCodes.child_id()).

        Args:
            text: The text.
            children: The child ids ('corpus:child') that may be in it.

        Returns:
            The text, with 'Garvey C03' for 'Garvey:ZED'; unchanged if ChildCodes is not started.
        """
        if not ChildCodes.active():
            return text
        for child in sorted(children, key=len, reverse=True):    # the longest first: Garvey:ZEDB before Garvey:ZED
            text = text.replace(child, ChildCodes.child_id(child))
        return text
