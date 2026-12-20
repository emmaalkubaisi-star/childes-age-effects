# ConsoleLog.py
"""Prints a program's lines on the screen and writes the same lines to a log file."""
from __future__ import annotations

from pathlib import Path


class ConsoleLog:
    """The screen and a log file at the same time, so the output of a run is kept in Results after the window closes.

    The file is written line by line (flushed each time), so it holds everything up to a stop in the middle.
    """

    def __init__(self, path: Path):
        """Open the log file (a new run replaces the old log).

        Args:
            path: The log file, e.g. Results\\RQ3_train_ai_log.txt.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.file = open(path, "w", encoding="utf-8")

    def say(self, line: str = "") -> None:
        """Print one line and write it to the log.

        Args:
            line: The line.
        """
        print(line)
        self.file.write(line + "\n")
        self.file.flush()

    def close(self) -> None:
        """Close the log file."""
        self.file.close()
