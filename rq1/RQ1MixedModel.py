# RQ1MixedModel.py
"""The mixed-model check of RQ1: a mixed model in R for each rmcorr test, on the same samples, next to the main
result."""
from __future__ import annotations

import csv
import math
import subprocess
import tempfile
import time
from pathlib import Path

from scipy import stats

from common.RLog import RLog
from rq1.CorrelationResult import CorrelationResult
from rq1.Rmcorr import Rmcorr
from rq2.MixedModels import MixedModels


class RQ1MixedModel:
    """A check, not one of the RQ1 tests (RQ1_methods_and_plots.docx, 1.3, 'Mixed model as a check'). For every
    rmcorr test (the longitudinal corpora) R fits value ~ age + (1 + age | child) on the same samples and children as
    rmcorr (Rmcorr.groups: the children with at least 2 values), with the simpler forms when the full one is singular,
    does not converge or stops with an error (rq1\\RQ1MixedModels.R). The slope gets a p with Satterthwaite degrees of
    freedom (and Kenward-Roger if R has pbkrtest). Then Benjamini-Hochberg and Benjamini-Yekutieli are redone over
    all the RQ1 tests, with the mixed model's p in place of each rmcorr test's bootstrap p (the Spearman p stay as they
    are), and the conclusion is compared with the main one. Nothing of the main results changes.

    R is found as for RQ2 (rq2\\MixedModels.find). If R is missing or stops, the check is not run: why_not says why
    and main-rq1.py still saves the RQ1 results.
    """

    SCRIPT = Path(__file__).resolve().with_name("RQ1MixedModels.R")
    # the model forms of RQ1MixedModels.R, numbered as in RQ2 (1 = the full model)
    FORMS = {"random slope": "model 1: own level and rate (full)",
             "random slope, no corr": "model 2: own level and rate, no link",
             "random level only": "model 3: own level only"}

    def __init__(self, rscript: str | Path | None = None, log: RLog | None = None):
        """Set up the check; run() runs it.

        Args:
            rscript: The full path of Rscript.exe, or None to look for it (the PATH, then C:\\Program Files\\R).
            log: The R log of the program (e.g. Results\\RQ1_R_log.txt), or None for no log.
        """
        self.rscript = rscript
        self.log = log
        self.rows: list[tuple] = []                      # one row per rmcorr test (for Excel, sheet Mixed model check)
        self.versions: list[str] = []                    # R, lme4, lmerTest and pbkrtest versions
        self.why_not = ""                                # why the check was not run ('' if it was)

    def run(self, analysis) -> None:
        """Run the check on an RQ1Analysis after its run().

        Args:
            analysis: The RQ1Analysis (its results, and its used samples per corpus).
        """
        self.rows, self.versions, self.why_not = [], [], ""
        tests = [r for r in analysis.results if r.method == "rmcorr"]
        if not tests:
            self.why_not = "there are no rmcorr tests"
            return
        data = []
        for r in tests:
            for child, samples in Rmcorr().groups(r.measure, analysis.used(r.corpus)).items():
                data += [(self.key(r), child, s.age, s.measures[r.measure]) for s in samples]
        try:
            fits = self.fit(data)
        except (FileNotFoundError, RuntimeError) as e:
            self.why_not = str(e)
            return
        self.rows = self.compare(analysis.results, fits)

    @staticmethod
    def key(r: CorrelationResult) -> str:
        """The key of one test in the data for R, e.g. 'Wells|NDW'.

        Args:
            r: The test.

        Returns:
            'corpus|measure'.
        """
        return f"{r.corpus}|{r.measure}"

    def fit(self, data: list[tuple]) -> dict[str, dict]:
        """Fit every model in R.

        Args:
            data: (key, child, age in months, value) per sample.

        Returns:
            key -> the row of RQ1MixedModels.R (slope, se, ci_low, ci_high, df, p, p_kenward_roger, form, notes,
            children, samples), numbers as floats (nan for NA).

        Raises:
            FileNotFoundError: If R cannot be found.
            RuntimeError: If R stops with an error (its message is included).
        """
        rscript = MixedModels.find(self.rscript)
        with tempfile.TemporaryDirectory() as folder:
            data_file, out = Path(folder) / "rq1_mixed_input.csv", Path(folder) / "rq1_mixed_output.csv"
            with open(data_file, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["key", "child", "age", "value"])
                writer.writerows(data)
            start = time.perf_counter()
            done = subprocess.run([str(rscript), str(self.SCRIPT), str(data_file), str(out)],
                                  capture_output=True, text=True)
            seconds = time.perf_counter() - start
            if done.returncode != 0:
                self._log(rscript, data, [], [], seconds, done)
                raise RuntimeError(f"R stopped with an error:\n{done.stderr[-2000:]}")
            with open(out, encoding="utf-8") as f:
                fits = {}
                for row in csv.DictReader(f):
                    fits[row["key"]] = {k: (row[k] if k in ("key", "form", "notes") else self._num(row[k]))
                                        for k in row}
            self.versions = out.with_name("rq1_mixed_output_versions.txt").read_text(encoding="utf-8").splitlines()
        self._log(rscript, data, [(f["key"], f["form"], f["notes"], self._count(f["children"]),
                                   self._count(f["samples"])) for f in fits.values()], self.versions, seconds, done)
        return fits

    def _log(self, rscript: Path, data: list[tuple], models: list[tuple], versions: list[str], seconds: float,
             done: subprocess.CompletedProcess) -> None:
        """Write the run of R to the log, if there is one (RLog.add()).

        Args:
            rscript: The Rscript that ran.
            data: The rows that went to R (fit()).
            models: One (key, form used, forms dropped, children, samples) per model; empty if R stopped.
            versions: The R and package versions.
            seconds: How long R ran.
            done: R's exit code and output.
        """
        if self.log is not None:
            self.log.add(rscript, str(self.SCRIPT.relative_to(self.SCRIPT.parent.parent)), 1, len(data), models,
                         versions, seconds, done.returncode, done.stdout, done.stderr, {str(r[1]) for r in data})

    @staticmethod
    def _count(x: float) -> int | str:
        """A count from R's output, for the log.

        Args:
            x: The number (nan for NA).

        Returns:
            The whole number, or 'NA'.
        """
        return int(x) if math.isfinite(x) else "NA"

    @staticmethod
    def _num(text: str) -> float:
        """A number from R's output; R writes a missing number as NA.

        Args:
            text: The text of one cell.

        Returns:
            The number, or nan for NA or an empty cell.
        """
        return float("nan") if text in ("NA", "", "NaN") else float(text)

    def compare(self, results: list[CorrelationResult], fits: dict[str, dict]) -> list[tuple]:
        """Benjamini-Hochberg and Benjamini-Yekutieli over all the RQ1 tests with the mixed model's p in place of each
        rmcorr test's p, and each check next to its main result.

        Args:
            results: All the RQ1 results (after RQ1Analysis.benjamini_hochberg).
            fits: key -> the R row (fit()).

        Returns:
            One row per rmcorr test: corpus, measure, children, samples, model used, slope per month, 95% CI low,
            high, df, p, p (Kenward-Roger), p(BH), p(BY), significant, the main slope, p(BH) and significance, same
            direction, same conclusion, and the forms that were dropped. A test whose model gave no p keeps its main
            p in the correction and is marked 'not estimated'.
        """
        def usable(f: dict | None) -> bool:
            return f is not None and math.isfinite(f["p"]) and 0.0 <= f["p"] <= 1.0
        ps = [fits[self.key(r)]["p"] if r.method == "rmcorr" and usable(fits.get(self.key(r))) else r.p
              for r in results]
        bh = stats.false_discovery_control(ps, method="bh")
        by = stats.false_discovery_control(ps, method="by")
        rows = []
        for r, p_bh, p_by in zip(results, bh, by):
            if r.method != "rmcorr":
                continue
            f = fits.get(self.key(r))
            if not usable(f):
                form = f["form"] if f else "not fitted"
                rows.append((r.corpus, r.measure, None, None, form, None, None, None, None, None, None, None, None,
                             "not estimated", r.slope, r.p_bh, r.significance, "", "", f["notes"] if f else ""))
                continue
            significance = "no" if p_bh >= 0.05 else ("yes" if p_by < 0.05 else "yes, BH only")
            same_direction = "yes" if (f["slope"] > 0) == (r.slope > 0) else "no"
            rows.append((r.corpus, r.measure, int(f["children"]), int(f["samples"]), self.model_label(f["form"]),
                         round(f["slope"], 4), round(f["ci_low"], 4), round(f["ci_high"], 4), round(f["df"], 1),
                         f["p"], None if math.isnan(f["p_kenward_roger"]) else f["p_kenward_roger"], float(p_bh),
                         float(p_by), significance, r.slope, r.p_bh, r.significance, same_direction,
                         "same" if significance == r.significance else "different", f["notes"]))
        return rows

    @classmethod
    def model_label(cls, form: str) -> str:
        """The model form in words, with its number (1 = the full model).

        Args:
            form: The form as RQ1MixedModels.R names it, e.g. 'random slope' or 'random level only (singular)'.

        Returns:
            E.g. 'model 1: own level and rate (full)'; a note in brackets is kept; other text is returned as it is.
        """
        base, _, note = form.partition(" (")
        label = cls.FORMS.get(base)
        if label is None:
            return form
        return f"{label} ({note}" if note else label

    def console_lines(self) -> list[str]:
        """A short summary for the console.

        Returns:
            The lines.
        """
        if self.why_not:
            return [f"Mixed-model check not run: {self.why_not.splitlines()[0]}"]
        fitted = [r for r in self.rows if r[13] != "not estimated"]
        return [f"Mixed-model check ({', '.join(self.versions)}): same direction {sum(r[17] == 'yes' for r in fitted)} "
                f"of {len(fitted)}, same conclusion {sum(r[18] == 'same' for r in fitted)} of {len(fitted)}, simpler "
                f"model used in {sum(not r[4].startswith('model 1') for r in fitted)}"]
