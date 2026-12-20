# RQ1Excel.py
"""Writes the RQ1 numbers to Results\\RQ1_results.xlsx (one sheet per topic)."""
from __future__ import annotations

from pathlib import Path

from common.ExcelBook import ExcelBook
from common.Measures import Measure
from rq1.KidevalCheck import KidevalCheck
from rq1.RQ1Analysis import RQ1Analysis
from rq1.RQ1MixedModel import RQ1MixedModel


class RQ1Excel:
    """All RQ1 numbers in one Excel file: the tests, the samples behind them, and what was left out."""

    # the notes of the About sheet, one note per row
    ABOUT = [
        "Corpora and files: Champaign, Garvey, Gleason, Manchester and Wells (New England is not used). Champaign "
        "parent sessions only (P folders; X folders are examiner sessions); Gleason Mother and Father lab sessions "
        "only (not Dinner); every file in Garvey, Manchester and Wells. Machine-transcribed (ASR) files are left out. "
        "Which files and why: corpora_check.xlsx (About).",
        "Ages: age in months = years x 12 + months + days / 30.4375 (the average month length, 365.25 / 12). Known "
        "wrong @ID ages are corrected (Corpus.AGE_FIXES; the .cha files are not changed); ages that look wrong are "
        "listed, not changed, in corpora_check.xlsx, sheet File problems.",
        "Correlations: one row per corpus and measure. Spearman for cross-sectional corpora (Gleason, Garvey), on one"
        " row per child; rmcorr for longitudinal corpora (Champaign, Manchester, Wells), on every sample. r = "
        "Spearman rho or rmcorr r. p from = how p was found. Spearman: a permutation test (ties kept, fixed seed); CI"
        " low / high = the 95% CI of rho (Fisher z with the Bonett & Wright standard error). rmcorr: the restricted "
        "wild cluster bootstrap with the children as the units (Cameron, Gelbach & Miller 2008), the method meant for"
        " few children. Made-up data sets flip the sign of each child's values around the child's own mean (all of a "
        "child's samples together), so they have no age effect, and each child keeps its ages, its number of "
        "recordings and the way its recordings go up and down together; p = the share of flips whose t (the slope / "
        "its child-clustered standard error) is at least as far from 0 as the real t (all sign patterns when there "
        "are at most 99,999, otherwise 99,999 random ones with a fixed seed). rmcorr's own p counts every recording "
        "as independent evidence, so it is too small here; it is in the sheet rmcorr checks, to compare. rmcorr r has"
        " no CI (CI low / high are empty): the CI is given for the slope. Slope per month (rmcorr only) = how much "
        "the measure changes per month inside a child; Slope CI low / high = its 95% CI from the same bootstrap (all "
        "slopes the bootstrap does not rule out; Roodman et al. 2019), so it leaves out 0 exactly when p < 0.05. "
        "rmcorr needs at least 10 effective children (see rmcorr checks), otherwise it is under Not done. p(BH) = "
        "Benjamini-Hochberg adjusted p across all tests in this file; significant = p(BH) < 0.05. The CIs are not "
        "corrected for the number of tests. p(BY) = Benjamini-Yekutieli, a stricter correction that holds for any "
        "link between the tests. BH's guarantee assumes a special kind of link between tests in the same corpus (they"
        " share children) that cannot be proven here; 'yes, BH only' = significant with BH but not with BY, so it "
        "rests on that assumption. The decision is BH, as in the proposal.",
        "Not done: tests and checks that could not be run, with the reason. They are not in the BH correction.",
        "Samples: one row per child per file (Garvey files give two). Used = in RQ1; otherwise the reason is given. "
        "A sample needs at least 50 usable utterances: no xxx/yyy/www (any case), at least one word on the main "
        "tier, and a %mor tier with at least one word. The last three columns count what was left out: usable "
        "utterances with no %mor, usable utterances whose %mor has no word, and %mor items with no word type or "
        "root (e.g. 'noun|'), which are not counted as words. compare_children.xlsx counts utterances the same "
        "way, so its numbers match the ones here.",
        "MLU = morphemes per utterance from %mor: the word is 1, each regular ending adds 1 (plural -s when the "
        "child says the -s, so not men or pence; -ed, "
        "3rd person -s, -ing, -er/-est), clitics ('s, n't, 'll) are separate words; irregular forms are 1 "
        "(went, children, better). Not Brown's MLU, not SALT's. Repeated words and utterances all count.",
        "NDW = different word roots (lemmas from %mor; dog = dogs, word type ignored) in the first 100 words of "
        "the sample (words taken in order from all usable utterances). A sample with fewer than 100 words has no "
        "NDW. 'Words' = all words (on %mor) in the sample's usable utterances.",
        "Grammatical forms = how often the child uses the form: all uses in the sample / all the sample's words x "
        "100 (uses per 100 words). A sample with fewer than 100 words has no value, as for NDW, so the forms use the "
        "same samples as NDW. Every use counts, and the forms count use, not which form (regular and irregular "
        "past forms both count). Plural = plural -s: nouns tagged plural that the child says with -s (dogs, boxes; "
        "not men, feet or sheep), the same rule as the plural ending in MLU. Possessive = the clitic 's "
        "(Mummy's), not the possessive pronouns (see Possessive check). Progressive = -ing participles (running), "
        "not -ing nouns (thing). Past tense = finite past verbs (walked, went, was, did), not past participles. 3rd "
        "person -s = present verbs tagged 3rd person whose spoken "
        "word has the -s (runs, has, does, doesn't), not is or 's, not bare forms (he don't). Articles = a, an, the. "
        "Copula = be as the main verb (it is big, yes it is, there is a dog). Auxiliary = be helping another verb "
        "(is running, was taken), have, do and the modals (can, will), not wanna or hafta. The rules are written "
        "out in common\\GrammaticalMeasures.py.",
        "Values per measure: how many used samples have a value. NDW and the grammatical forms are missing when a "
        "sample has 50 utterances but fewer than 100 words; such samples are left out of those tests only.",
        "Child means: the one-row-per-child table that Spearman uses (Gleason, Garvey): one row per child and one "
        "column per measure. A child's value is the mean of the child's samples (MLU, NDW) or, for the grammatical "
        "forms, the rate over all the child's words, so a longer sample counts more. Samples averaged, mean age, "
        "youngest and oldest age are over all the child's used samples. A measure with no value in one of the "
        "child's samples (fewer than 100 words) uses only the samples that have one, so its mean age in the test is "
        "a little different; such measures are named in the last column (empty = every measure uses all the "
        "child's samples). Spearman therefore compares children (are older children higher?), not growth inside a "
        "child; the age spans show how much averaging hides.",
        "Gleason check: Spearman on mother sessions only and father sessions only; only the direction is compared. "
        "Not part of the Benjamini-Hochberg tests.",
        "Garvey check: each Garvey file is two children playing together, and most children are in two files with two "
        "different partners; the main result uses both files. The check runs Spearman again on three smaller sets: "
        "children with two samples (a child in one file only, or whose second sample has too few utterances, is left "
        "out), other-sex partner (only the files where the other child is of the other sex) and same-sex partner (only "
        "the files where the other child is of the same sex); the sex comes from the @ID lines. Children = the "
        "children in the set. p(BH) (check) = Benjamini-Hochberg over the same tests as the main results, with the "
        "check's p in place of the main Garvey p, as in the square-root check. Same conclusion = the same direction "
        "and the same significance as the main result ('yes' also when neither is significant). With fewer children "
        "a link is harder to find, so 'significant only in the main result' can come from the smaller set alone; "
        "'opposite directions' is the warning sign. Not part of the main results.",
        "rmcorr checks: do the assumptions of rmcorr's own p hold? They show why the bootstrap p is used. rmcorr's "
        "own p (not used) = the t-test of r with df = samples - children - 1, as in the rmcorr R package and "
        "pingouin; it counts every recording as independent evidence. p bootstrap (used) = the p of the test, as in "
        "Correlations. Lag-1 residual r = how much a child's neighbouring recordings go up and down together around "
        "the child's OWN straight line (so different growth rates are not mistaken for a link); 'with no link' = its "
        "average in made-up data with no link, the same ages and each child's own noise level (with few recordings "
        "per child it is far below 0); linked p < 0.05 = the recordings look linked (children with fewer than 3 "
        "recordings and same-age recordings are not used). This p is model-based: the made-up data has normal noise "
        "with one spread per child, so heavy tails or a spread that changes inside a child can make it a little off; "
        "it is a diagnostic and decides nothing. Slopes differ p < 0.05 = children grow at different rates, but this "
        "test is not trusted when recordings are linked (it then says 'differ' far too often); p > 0.05 only means no"
        " difference was found. Linked recordings or different rates make rmcorr's own p too small and its CI too "
        "narrow, so the tests use the bootstrap p, which allows both. It needs the children to be independent of each"
        " other and enough effective children: effective children = how many children of equal weight the slope rests"
        " on (a child with more recordings over a longer age range weighs more). rmcorr is not run below 10 effective "
        "children. The limit was first set by a simulation of the child-clustered t-test (the planned test, whose t "
        "the bootstrap uses), which with no age effect said 'p < 0.05' too often with fewer than 10 (9-40%). A "
        "simulation of the bootstrap itself found no such problem below 10 (0-5%), but with very few children it can"
        " hardly give a small p, so the limit is kept as a minimum number of children for the slope to rest on, not "
        "as a guard against false results. Effective children only look at the ages, not at how noisy each child's "
        "values are. r without one child = "
        "the smallest and largest r when each child is left out in turn. Cook's D = the most influential sample.",
        "Outliers: samples far from what is expected at their age, more than 3.5 robust SD (median and MAD) of "
        "the differences. Expected = the child's own rmcorr line (longitudinal corpora: the sample does not fit "
        "the same child's other recordings; the difference is scaled for the child's number of samples) or the "
        "corpus age trend, LOWESS (Gleason, Garvey). A list for checking files by hand, not a test. Never removed.",
        "Log-age check: rmcorr with log(age) next to rmcorr with age, for the longitudinal corpora. The larger |r| "
        "fits better; log age = fast early growth that levels off. Not part of the Benjamini-Hochberg tests. p (log) "
        "= the bootstrap p, as in the main test. The 10-effective-children rule holds here too, counted on the log "
        "scale (Effective children (log age)): with fewer, the log-age p is left empty and listed under Not done, and"
        " only the two r are compared. Log age changes the age scale only, so it shows curves; it does not change how"
        " the values are spread.",
        "Square-root check: rmcorr again on the square root of each grammatical form's rate (uses per 100 words), "
        "for the longitudinal corpora, with age in months as in the main test. The rates are 0 in many samples and "
        "very high in a few, so the residuals of the main test are skewed and spread out more at higher values "
        "(rmcorr residual pages). The square root evens this out (0, 1, 4, 25, 100 become 0, 1, 2, 5, 10) and keeps "
        "the order of the values. p(BH) (square root) = Benjamini-Hochberg over the same tests as the main results, "
        "with the square-root p in place of each checked test's p. Same conclusion = the same direction and the "
        "same significance on both scales ('yes' also when neither is significant). Not part of the main results. "
        "MLU and NDW are not rates, and Spearman (Gleason, Garvey) needs no such check: it uses ranks, and a square "
        "root does not change the order of the values.",
        "Possessive check: the main Possessive measure is the possessive 's only (Mummy's), Brown's possessive. "
        "The check runs the same test (rmcorr or Spearman, as in Correlations) on the possessive 's plus the "
        "possessive pronouns: my, your, his, her, its, our, their before a noun and mine, yours, his, hers, ours, "
        "theirs standing alone (on %mor: the root of the my-form with the case gen, or with no case; her as an "
        "object is not counted). Rates are uses per 100 words, on the same samples as the main measure. p(BH) ('s + "
        "pronouns) = Benjamini-Hochberg over the same tests as the main results, with the check's p in place of the "
        "main Possessive p in every corpus, as in the square-root check. Same conclusion = the same direction and the "
        "same significance as the main result ('yes' also when neither is significant). 's per 100 words and 's + "
        "pronouns per 100 words = all uses / all words x 100 over the corpus's samples, so the difference shows how "
        "much the pronouns add. Not part of the main results.",
        "File problems (files that give no sample, ages that were corrected or look wrong) are not in this file: "
        "they are in Results\\corpora_check.xlsx, sheet File problems.",
    ]
    # added to the About sheet after the Correlations note, only while fewer than all planned measures are run
    INTERIM_NOTE = ("INTERIM: only {built} of the {planned} measures are built, so the column is called 'Significant "
                    "(interim)': p(BH) covers only the tests run so far, not the proposal's 50 tests (10 measures x "
                    "5 corpora), and will change when the other measures are added.")

    MIXED_NOTE = (
        "Mixed model check (a check, not an RQ1 test; RQ1_methods_and_plots.docx, 1.3): for each rmcorr test, R fits "
        "value ~ age + (1 + age | child) on the same samples and children as rmcorr (rq1\\RQ1MixedModels.R, lme4, "
        "REML; age centred at the test's mean age). If the model is singular, does not converge or cannot be "
        "fitted at all (an error in R), a simpler one is used (every R run is in Results\\RQ1_R_log.txt): model 2 "
        "(no link between a child's level and rate), then model 3 (own level only, one shared rate). "
        "Slope per month with the Wald 95% CI; p with Satterthwaite degrees of freedom (lmerTest), and Kenward-Roger "
        "if R has pbkrtest. p(BH) and p(BY): over all the RQ1 tests, with these p in place of the rmcorr tests' "
        "bootstrap p (the Spearman p unchanged). Same conclusion = the same significance as the main result "
        "(Correlations). Software: {versions}.")

    KIDEVAL_NOTE = (
        "KIDEVAL check (a check of the morpheme count, not an RQ1 test): our MLU next to KIDEVAL's MLU_Morphemes "
        "(MLU in morphemes over its MLU utterances, MLU_Utts) for every sample RQ1 uses, from KIDEVAL's outputs in "
        "KidEval\\all_files (CLAN, no database comparison). They are not expected to match exactly: KIDEVAL picks "
        "utterances by its own rules and counts what %mor says (e.g. 'sheep' as a plural). Difference = ours minus "
        "KIDEVAL's; the average and the largest (sheet KIDEVAL check) are taken with the sign ignored. A KIDEVAL row "
        "is matched to its sample by corpus, file name and speaker code, then by folder (from KIDEVAL's File column "
        "or the output file's name) and by age (KIDEVAL's Age(Month): whole months, plus one from 15 days). "
        "KIDEVAL samples: one row per sample compared. {skipped}")

    def __init__(self, analysis: RQ1Analysis, measures: list[Measure], kideval: KidevalCheck | None,
                 mixed: RQ1MixedModel | None = None):
        """Keep what the Excel file is made from; save() writes it.

        Args:
            analysis: The RQ1Analysis, after run().
            measures: The measures, in the order of the columns.
            kideval: The KIDEVAL check after its run(), or None (then its sheets are not written).
            mixed: The mixed-model check after its run(), or None (then its sheet is not written).
        """
        self.a = analysis
        self.measures = measures
        self.kideval = kideval
        self.mixed = mixed

    def save(self, path: Path) -> None:
        """Write the RQ1 Excel file: one sheet per table, and the About sheet.

        Args:
            path: Where to save the Excel file.
        """
        book = ExcelBook()
        names = [m.name for m in self.measures]
        book.add_sheet("Correlations", ["Corpus", "Measure", "Method", "Children", "Points", "r", "CI low", "CI high",
                                        "p", "p from", "p(BH)",
                                        "Significant (interim)" if self.a.interim else "Significant", "p(BY)",
                                        "Slope per month",
                                        "Slope CI low", "Slope CI high"], self._result_rows())
        not_done = list(self.a.not_run)
        if self.mixed is not None and self.mixed.why_not:
            not_done.append(("", "", f"mixed model check: {self.mixed.why_not}"))
        book.add_sheet("Not done", ["Corpus", "Measure", "Why"], not_done, max_width=90)
        book.add_sheet("Samples", ["Corpus", "Child", "File", "Age (months)", "Usable utterances", *names,
                                   "Words", "Used in RQ1", "Usable, no %mor", "%mor with no word",
                                   "Bad %mor items"], self._sample_rows(names))
        book.add_sheet("Values per measure", ["Corpus", "Measure", "Used samples", "With a value", "Missing",
                                              "Children with a value"], self.a.coverage)
        book.add_sheet("Child means", ["Corpus", "Child", "Samples averaged", "Mean age (months)",
                                       "Youngest (months)", "Oldest (months)", *names,
                                       "Measures from fewer samples"], self._child_mean_rows(names))
        book.add_sheet("Gleason check", ["Measure", "Main rho", "Mother-only rho", "Mother children",
                                         "Father-only rho", "Father children", "Verdict"], self.a.gleason_rows)
        book.add_sheet("Garvey check", ["Measure", "Check", "Children", "rho (main)", "rho (check)", "p (check)",
                                        "p(BH) (check)", "Significant (main)", "Significant (check)",
                                        "Same conclusion"], self.a.garvey_rows)
        book.add_sheet("rmcorr checks", ["Corpus", "Measure", "r", "rmcorr's own p (not used)",
                                         "p bootstrap (used)", "Slopes differ p",
                                         "Child slope min", "Child slope median", "Child slope max", "Lag-1 residual r (own line)",
                                         "Lag-1 r with no link", "Linked p", "r without one child: min",
                                         "Child left out (min)",
                                         "r without one child: max", "Max Cook's D", "File (max Cook's D)",
                                         "Effective children", "What it means"], self.a.rmcorr_checks, max_width=90)
        if self.mixed is not None:
            book.add_sheet("Mixed model check", ["Corpus", "Measure", "Children", "Samples", "Model used",
                                                 "Slope per month", "Slope CI low", "Slope CI high", "df", "p",
                                                 "p (Kenward-Roger)", "p(BH)", "p(BY)", "Significant",
                                                 "Main slope per month", "Main p(BH)", "Main significant",
                                                 "Same direction", "Same conclusion", "Forms dropped"],
                           self.mixed.rows, max_width=40)
        book.add_sheet("Outliers", ["Corpus", "Child", "File", "Age (months)", "Measure", "Value",
                                    "Expected at this age", "Robust z"], self.a.outliers)
        book.add_sheet("Log-age check", ["Corpus", "Measure", "r with age", "r with log age", "p (log)",
                                         "Fits better", "Effective children (log age)"], self.a.log_age_rows)
        book.add_sheet("Square-root check", ["Corpus", "Measure", "r (rate)", "r (square root)", "p (square root)",
                                             "p(BH) (square root)", "Significant (rate)", "Significant (square root)",
                                             "Same conclusion"], self.a.sqrt_rows)
        book.add_sheet("Possessive check", ["Corpus", "Method", "Children", "r ('s only, main)", "r ('s + pronouns)",
                                            "p ('s + pronouns)", "p(BH) ('s + pronouns)", "Significant ('s only)",
                                            "Significant ('s + pronouns)", "Same conclusion", "'s per 100 words",
                                            "'s + pronouns per 100 words"], self.a.possessive_rows)
        if self.kideval is not None:
            if self.kideval.why_not:
                book.add_sheet("KIDEVAL check", ["Not run"], [(self.kideval.why_not,)], max_width=90)
            else:
                book.add_sheet("KIDEVAL check", ["Corpus", "Samples compared", "Average difference",
                                                 "Largest difference"], self.kideval.corpus_rows())
                book.add_sheet("KIDEVAL samples", ["Corpus", "Child", "File", "Age (months)", "Our utterances",
                                                   "KIDEVAL utterances (MLU_Utts)", "Our MLU",
                                                   "KIDEVAL MLU (MLU_Morphemes)", "Difference"],
                               self.kideval.sample_rows())
        about = list(self.ABOUT)
        if self.a.interim:
            after = next(i for i, note in enumerate(about) if note.startswith("Correlations:")) + 1
            about.insert(after, self.INTERIM_NOTE.format(built=len(self.a.measures),
                                                         planned=self.a.PLANNED_MEASURES))
        if self.mixed is not None:
            about.append(self.MIXED_NOTE.format(versions=", ".join(self.mixed.versions) or "R not run"))
        if self.kideval is not None:
            skipped = self.kideval.skipped_text()
            about.append(self.KIDEVAL_NOTE.format(
                skipped=f"Not run: {self.kideval.why_not}." if self.kideval.why_not else
                f"KIDEVAL rows not compared: {skipped}." if skipped else "Every KIDEVAL row was compared."))
        book.add_sheet("About", ["Note"], [(t,) for t in about], max_width=130)
        book.save(path)

    def _result_rows(self) -> list[tuple]:
        """The rows of the Correlations sheet.

        Returns:
            A list of tuples, one per test, in the order of the Correlations columns (rmcorr: CI low / high empty).
        """
        return [(r.corpus, r.measure, r.method, r.children, r.points, round(r.r, 3),
                 *(None if v is None else round(v, 3) for v in (r.ci_low, r.ci_high)), r.p, r.p_method, r.p_bh,
                 r.significance, r.p_by, *(None if v is None else round(v, 4) for v in (r.slope, r.slope_low,
                                                                                          r.slope_high)))
                for r in self.a.results]

    def _sample_rows(self, names: list[str]) -> list[tuple]:
        """The rows of the Samples sheet: every sample, used and excluded.

        Args:
            names: The measure names, in the order of the columns.

        Returns:
            A list of tuples, one per sample, in the order of the Samples columns.
        """
        rows = []
        for corpus, samples in self.a.samples.items():
            for s in samples:
                values = [round(s.measures[n], 3) if s.measures.get(n) is not None else None for n in names]
                rows.append((corpus, s.child, s.file, round(s.age, 2) if s.age is not None else None, s.utterances,
                             *values, s.words, s.excluded or "used", s.no_mor, s.no_words, s.bad_items))
        return rows

    def _child_mean_rows(self, names: list[str]) -> list[tuple]:
        """The rows of the Child means sheet: one row per child of a cross-sectional corpus, one column per measure.

        RQ1Analysis keeps one row per child AND measure (child_rows); here they are put side by side. The age
        columns come from the measure that uses the most of the child's samples (MLU, which every used sample
        has). A measure that uses fewer of them (a sample without a value) is named in the last column, because
        its mean age in the test is a little different.

        Args:
            names: The measure names, in the order of the columns.

        Returns:
            A list of tuples, one per child, in the order of the Child means columns: corpus, child, samples
            averaged, mean age, youngest, oldest, one value per measure (empty if the child has none), and the
            measures from fewer samples.
        """
        children: dict[tuple[str, str], dict[str, tuple]] = {}      # (corpus, child) -> measure -> its numbers
        for corpus, child, measure, samples, age, youngest, oldest, value in self.a.child_rows:
            children.setdefault((corpus, child), {})[measure] = (samples, age, youngest, oldest, value)
        rows = []
        for (corpus, child), by_measure in children.items():
            most = max((by_measure[n] for n in names if n in by_measure), key=lambda t: t[0])
            fewer = [n for n in names if n in by_measure and by_measure[n][:4] != most[:4]]
            rows.append((corpus, child, *most[:4], *(by_measure[n][4] if n in by_measure else None for n in names),
                         ", ".join(fewer)))
        return rows
