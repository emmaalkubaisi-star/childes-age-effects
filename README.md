# Age effects across CHILDES corpora

Code for a study of child speech in CHILDES (LIS070 project, Stockholm University, Emma Al Kubaisi). The programs measure
10 things in each child's speech (MLU in morphemes, NDW and 8 grammatical forms) and ask three questions:

- **RQ1:** which measures change with age within each corpus?
- **RQ2:** when two corpora differ mainly in one factor, do their age effects replicate at the ages they share?
- **RQ3:** does an AI norm for MLU learn child development, or the differences between the corpora it was trained
  on? The same AI is trained on the corpora whose MLU replicates and on KIDEVAL's database, and both are compared
  with KIDEVAL's own norm.

The paper: in preparation. To cite this code, see "How to cite" below.

## What is in this repository

| Folder or file | What it is |
|---|---|
| `main-init.py` | Checks and describes the data before the analysis: runs the four programs in `init\` (three for the training corpora, one for the test corpora of RQ3) |
| `main-rq1.py`, `main-rq2.py`, `main-rq2-sensitivity.py`, `main-rq3.py` | The analysis programs. `main-rq3.py` runs the three RQ3 steps (`main-rq3-train-ai.py`, `main-rq3-test-ai-synth.py`, `main-rq3-test-ai-real.py`), which can also be run one by one |
| `common\`, `init\`, `rq1\`, `rq2\`, `rq3\` | The classes the programs use. RQ2's mixed models and RQ1's mixed-model check run in R (`rq2\RQ2Models.R`, `rq1\RQ1MixedModels.R`) |
| `Checks\` | Checks of the code on made-up data with known answers (no corpora needed). See `Checks\README.txt` |
| `tools\` | Helper scripts that are not part of the analysis |
| `requirements.txt` | The Python packages and versions, and the R packages |
| `LICENSE` | The licence of the code (MIT) |
| `CITATION.cff` | How to cite this code (GitHub shows it as "Cite this repository") |

Each program explains what it reads and writes at the top of its file.

## What is not here, and why

The programs need folders that are not in this repository. You make them yourself (see the next section).

| Folder | What it holds | Why it is not here |
|---|---|---|
| `TrainingData\` | The five CHILDES corpora of RQ1 and RQ2 | CHILDES data: download it from CHILDES, under TalkBank's Ground Rules |
| `TestData\` | The four CHILDES test corpora of RQ3 | The same |
| `KidEval\` | KIDEVAL's outputs and its database file | KIDEVAL's outputs list every file and child; the database is part of CLAN |
| `Private\` | `child_codes.xlsx`: the key from the codes in Results to the children's names and files | Private. The programs make it on the first run (see below) |
| `Results\` | Everything the programs write (Excel files, PDFs, logs, the trained AIs) | Made by the programs |

**No child names in Results.** The Excel files show codes (C01, F001 ...) instead of the children's names and file
names, as TalkBank's Code of Ethics asks. The key from each code to the child is `Private\child_codes.xlsx`. You do
not make it by hand: when it does not exist, the first program you run gives every child and file a code and writes
the key. Your codes can differ from the codes in the paper. Keep the key, so the codes stay the same in later runs,
and never share it.

## Setting up your own copy

### 1. Software

- **Python 3.14** and the packages: `pip install -r requirements.txt`. PyTorch (for RQ3) runs on a CPU; an NVIDIA GPU
  makes RQ3 faster (see `requirements.txt`).
- **R**, then in R: `install.packages(c("lme4", "lmerTest", "pbkrtest", "future", "future.apply"))`.
  The programs find R on the PATH or in `C:\Program Files\R`; otherwise set `RSCRIPT` at the top of `main-rq1.py`,
  `main-rq2.py` and `main-rq2-sensitivity.py`.
- **CLAN** (TalkBank), for KIDEVAL: the KIDEVAL check of RQ1 and the KIDEVAL norm of RQ3.

### 2. The folders

Put the data folders next to the code, with these names:

```
childes-age-effects\               the folder with the code
  TrainingData\
    Champaign\  Garvey\  Gleason\  Manchester\  Wells\
  TestData\
    Typical\
      Belfast\  Howe\  MPI-EVA-Manchester\  Tommerdahl\
  KidEval\
    all_files\                     KIDEVAL outputs for the training corpora (RQ1's KIDEVAL check)
    test 1\   test 2\              KIDEVAL outputs with the database comparison (RQ3)
    database\engu_toyplay_db.cut   KIDEVAL's database (RQ3)
```

`Results\`, `Private\` and `TestData\excluded\` are made by the programs.

### 3. The corpora

- **Training corpora** (RQ1, RQ2, RQ3 training), from CHILDES (https://talkbank.org/childes/): Champaign, Garvey and
  Gleason (Eng-NA), Manchester and Wells (Eng-UK). Unzip each corpus into its own folder in `TrainingData\`, named as
  above, with its sub-folders as they come. Other folders in `TrainingData\` are skipped.
- **Test corpora** (RQ3): Belfast, Howe, MPI-EVA-Manchester and Tommerdahl (Eng-UK), each in its own folder in
  `TestData\Typical\`. `main-init.py` checks them (with `init\Init_TestCorporaCheck.py`) and moves every file that
  RQ3 cannot use to `TestData\excluded\`.
- **The %mor and %gra tiers.** The measures are read from the %mor and %gra tiers in the format of Batchalign (UD).
  Our files were tagged with `batchalign3 8e6fa18 | morphosyntax: stanza:1.12.2`. Files tagged with another tool or
  version can give other counts. `Results\corpora_check.xlsx` (sheet Tagging tools, from `main-init.py`) and
  `Results\test_corpora_check.xlsx` (from `init\Init_TestCorporaCheck.py`) show which files were tagged in another
  run. Machine-transcribed (ASR) files are always left out.

### 4. KIDEVAL (in CLAN)

- `KidEval\all_files\`: KIDEVAL run on the training corpora with no database comparison. Without these outputs the
  KIDEVAL check of RQ1 is not run, and everything else is saved as usual. See the top of `main-rq1.py` for how the
  output files are named.
- `KidEval\test 1\` and `KidEval\test 2\`: KIDEVAL run with the toy-play database comparison, one output for each
  6-month age band of the test samples (for example `kideval +leng +t*CHI: +dtoyplay~"2;0-2;5"`). RQ3 stops and
  names the band if one is missing.
- `KidEval\database\engu_toyplay_db.cut`: copy (do not move) this file from CLAN's `lib\kideval` folder. RQ3 checks
  that it gives exactly the norms in the KIDEVAL outputs. Another CLAN version can have another database.

## Running

Run the programs, in this order:

```
python main-init.py
python main-rq1.py
python main-rq2.py
python main-rq2-sensitivity.py
python main-rq3.py
```

Important: `main-rq3.py` must be run once to train the AI models and save them. The trained models are then reused in subsequent runs, so you only need to execute:

```
python main-rq3-test-ai-synth.py
python main-rq3-test-ai-real.py
```

`main-init.py` also checks the test corpora. If no `TestData\` folder is available, this check is skipped. RQ1 and RQ2 do not require it.

`main-rq2-sensitivity.py` compares its results with the saved results from RQ1 and RQ2.

## How to cite

If you use this code, please cite it. The "Cite this repository" button on the right of the GitHub page gives the
citation in APA and BibTeX (from `CITATION.cff`). The paper is in preparation; when it is out, please cite the paper
too.

This request covers the code only. If you use CHILDES data, cite each corpus and the CHILDES grant as TalkBank asks
(see "Using the data").

## Using the data

The CHILDES data is under TalkBank's Ground Rules (https://talkbank.org/0share/rules.html) and its Creative Commons
CC BY-NC-SA 4.0 license. Cite every corpus you use (the citation is on each corpus page) and acknowledge the CHILDES
grant (NICHD HD082736). Follow TalkBank's Code of Ethics (https://talkbank.org/0share/ethics.html): no children's
names in publications.

## Licence

MIT (see `LICENSE`). The licence covers the code only, not the CHILDES data or KIDEVAL's files: those stay under
TalkBank's rules (see "Using the data").

### References of the corpora

| Corpus | Used in | Reference | DOI |
|---|---|---|---|
| Champaign | RQ1, RQ2, RQ3 training | Hadley et al. (2014) | https://doi.org/10.21415/RE7A-2P42 |
| Garvey | RQ1, RQ2 | Garvey & Hogan (1973) | https://doi.org/10.21415/T56W2N |
| Gleason | RQ1, RQ2 | Masur & Gleason (1980) | https://doi.org/10.21415/T5101R |
| Manchester | RQ1, RQ2, RQ3 training | Theakston et al. (2001) | https://doi.org/10.21415/T54G6D |
| Wells | RQ1, RQ2 | Wells & French (1980); Wells (1981) | https://doi.org/10.21415/T5T60K |
| Belfast | RQ3 test | Wilson & Henry (1998) | https://doi.org/10.21415/T5VG79 |
| Howe | RQ3 test | Howe (1981) | https://doi.org/10.21415/T5BP4K |
| MPI-EVA-Manchester | RQ3 test | Lieven et al. (2009) | https://doi.org/10.21415/T5DW48 |
| Tommerdahl | RQ3 test | Tommerdahl & Kilpatrick (2013) | https://doi.org/10.21415/T51885 |

CHILDES: MacWhinney (2000). CHILDES is supported by NICHD grant HD082736.

- Garvey, C., & Hogan, R. (1973). Social speech and social interaction: Egocentrism revisited. *Child Development, 44*(3), 562–568.
- Hadley, P. A., Rispoli, M., Holt, J. K., Fitzgerald, C., & Bahnsen, A. (2014). Growth of finiteness in the third year of life: Replication and predictive validity. *Journal of Speech, Language, and Hearing Research, 57*(3), 887–900. https://doi.org/10.1044/2013_JSLHR-L-13-0008
- Howe, C. (1981). *Acquiring language in a conversational context.* Academic Press.
- Lieven, E., Salomo, D., & Tomasello, M. (2009). Two-year-old children's production of multiword utterances: A usage-based analysis. *Cognitive Linguistics, 20*(3), 481–507. https://doi.org/10.1515/COGL.2009.022
- MacWhinney, B. (2000). *The CHILDES project: Tools for analyzing talk* (3rd ed., Vols. 1–2). Lawrence Erlbaum Associates.
- Masur, E. F., & Gleason, J. B. (1980). Parent–child interaction and the acquisition of lexical information during play. *Developmental Psychology, 16*(5), 404–409.
- Theakston, A. L., Lieven, E. V. M., Pine, J. M., & Rowland, C. F. (2001). The role of performance limitations in the acquisition of verb-argument structure: An alternative account. *Journal of Child Language, 28*(1), 127–152.
- Tommerdahl, J., & Kilpatrick, C. (2013). Analysing frequency and temporal reliability of children's morphosyntactic production in spontaneous language samples of varying lengths. *Child Language Teaching and Therapy, 29*(2), 171–183. https://doi.org/10.1177/0265659012459528
- Wells, C. G. (1981). *Learning through interaction: The study of language development.* Cambridge University Press.
- Wells, G., & French, P. (1980). *Language in the transition from home to school: Final report to the Nuffield Foundation.* University of Bristol. ERIC ED206405.
- Wilson, J., & Henry, A. (1998). Parameter setting within a socially realistic linguistics. *Language in Society, 27*, 1–21.