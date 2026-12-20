# main-init.py
"""Run on your own computer. The Init programs: they describe and check the data before the analysis.

Runs the four programs in init\\ one after the other, on the same project folder. Each saves one Excel file in
Results:
  init\\Init_CorporaCheck.py      Results\\corpora_check.xlsx       is anything wrong with the files?
  init\\Init_CompareChildren.py   Results\\compare_children.xlsx    what data do we have, and what goes into the
                                                                   analysis?
  init\\Init_Repetitions.py       Results\\repetitions.xlsx         how much do the children repeat, and how is it
                                                                   marked?
  init\\Init_TestCorporaCheck.py  Results\\test_corpora_check.xlsx  the test corpora of RQ3 in TestData: what can RQ3
                                                                   use? It moves every file RQ3 cannot use to
                                                                   TestData\\excluded (a second run moves nothing)
The first three check the training data (TrainingData). The corpora check runs first, so a problem with the files
shows before the others run. The test corpora check runs last; without a TestData folder (RQ1 and RQ2 do not need
one) it is skipped and the console says so. If one program stops (for example because its Excel file is open), the
ones after it do not run: close the file and run again.
One program alone: python init\\Init_CorporaCheck.py (the same for the other three).
The analysis itself: main-rq1.py (RQ1), main-rq2.py (RQ2) and main-rq3.py (RQ3).

The first run also makes Private\\child_codes.xlsx: Results shows codes (C01, F001 ...) instead of the children's
names and files, and this file is the key from each code to the child and the file (common\\ChildCodes.py). The key
is private, so it is not shared with the code (not on GitHub); everyone gets their own key this way, with nothing to
do by hand. Keep it, so the codes stay the same in later runs.
"""
from __future__ import annotations

import sys
from pathlib import Path

from init import Init_CompareChildren, Init_CorporaCheck, Init_Repetitions, Init_TestCorporaCheck

# The project folder = the folder this program is in
# Another folder can be given when running: python main-init.py D:\some\other\folder
BASE = Path(__file__).resolve().parent

PROGRAMS = [Init_CorporaCheck, Init_CompareChildren, Init_Repetitions, Init_TestCorporaCheck]   # run in this order


def main(base: Path = BASE) -> None:
    """Run the four Init programs one after the other, each with its own main(). The test corpora check is skipped
    when there is no TestData folder.

    Args:
        base: The project folder (with TrainingData and Results in it, and TestData for RQ3).
    """
    for program in PROGRAMS:
        name = program.__name__.split('.')[-1]
        print(f"---- {name} ----")
        if program is Init_TestCorporaCheck and not (base / "TestData").is_dir():
            print(f"Skipped: no TestData folder in {base} (only RQ3 needs the test corpora).")
            continue
        program.main(base)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else BASE)
