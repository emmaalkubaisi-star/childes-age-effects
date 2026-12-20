# ChildCodes.py
"""Codes instead of children's names in the Excel files of Results, and the private key that links each code to the
child and the file."""
from __future__ import annotations

import re
from pathlib import Path

from openpyxl import Workbook, load_workbook


class ChildCodes:
    """Codes instead of children's names in Results.

    Every child gets a code inside its corpus (C01, C02, ...), every file a code inside its corpus (F001, F002, ...).
    The codes are kept in Private\\child_codes.xlsx, the key from each code to the child and the file, so the same child
    keeps the same code in every program and every run.

    How it works: a program calls start() first and save() at the end. While started, ExcelBook.add_sheet() sends each
    sheet through code_rows(): the columns in CHILD_COLUMNS, FILE_COLUMNS and FILE_LIST_COLUMNS get codes, and in the
    other text of a row (text()) first every file path (a word ending in .cha, e.g. 24P\\99X.cha) gets its file code,
    then the names of that corpus's children are replaced with their codes (whole words). register() gives the
    children of a list of samples their codes first, in order, so that their names are known in the text too.
    Without start() nothing is changed.

    A name is found as written in the corpus and with a capital first letter (zed and Zed, ZED and Zed). In the
    corpora of PREFIX_CORPORA (Garvey) a child's key is the first three letters of its name in capitals (ZED), so a
    word with a capital first letter that starts with a key is that child too (Zed, Zedekiah). File paths are coded
    first, so a name inside a path (zedabc.cha) never stays and a code is never put inside a path.

    The key file is private and is not shared with the code (it is not uploaded to GitHub): it links each code to a
    child's name and file, and the names must not be published (TalkBank's Code of Ethics). Someone who runs the code
    does not need our key file and does not make one by hand: when Private\\child_codes.xlsx does not exist, the first
    program that is run (main-init.py comes first) gives every child and file of the corpora a code, and save() writes
    a new key file, with the Private folder. Inside a corpus the first codes follow the alphabetical order of the
    children's names and files (C01 = the first name); children added by a later program get the next free codes. So
    the codes can differ from the codes in our Results and in the paper. Keep the key file: with it, every child keeps
    its code in every later run and program. Deleting it gives new codes in the next run.
    """

    FILE = Path("Private") / "child_codes.xlsx"            # private: not uploaded; made by the first run (see above)
    CORPUS_COLUMNS = ("Corpus", "Test corpus", "Test folder")
    CHILD_COLUMNS = ("Child", "Child (from the path)", "Child left out (min)", "Child left out (lowest)",
                     "Child left out (highest)")
    FILE_COLUMNS = ("File", "File (max Cook's D)")
    FILE_LIST_COLUMNS = ("Which files lack it",)          # file names joined by ', '
    PREFIX_CORPORA = ("Garvey",)                          # a child key = the first 3 letters of the name, in capitals
    # a file path inside a text: folders and a file name ending in .cha (24P\99X.cha, Name/020806.cha, zedabc.cha)
    FILE_IN_TEXT = re.compile(r"(?<![\w\\/.-])((?:[\w-]+[\\/])*[\w-]+\.cha)(?![\w-])", re.IGNORECASE)

    path: Path | None = None                               # the key file; None = not started
    children: dict[tuple[str, str], str] = {}               # (corpus, child) -> code
    files: dict[tuple[str, str], str] = {}                  # (corpus, file) -> code
    changed = False
    _names: dict[str, tuple[re.Pattern, dict, dict] | None] = {}   # corpus -> names() (cache)

    @classmethod
    def start(cls, base: Path) -> None:
        """Start coding: read the key file if there is one.

        Args:
            base: The project folder.
        """
        cls.path = base / cls.FILE
        cls.children, cls.files, cls.changed, cls._names = {}, {}, False, {}
        if cls.path.is_file():
            wb = load_workbook(cls.path, read_only=True)
            for corpus, code, child in list(wb["Children"].iter_rows(values_only=True))[1:]:
                cls.children[(str(corpus), str(child))] = str(code)
            for corpus, code, file in list(wb["Files"].iter_rows(values_only=True))[1:]:
                cls.files[(str(corpus), str(file))] = str(code)
            wb.close()

    @classmethod
    def stop(cls) -> None:
        """Stop coding (the state is forgotten; the key file is not written)."""
        cls.path, cls.children, cls.files, cls.changed, cls._names = None, {}, {}, False, {}

    @classmethod
    def active(cls) -> bool:
        """Whether a program has started coding.

        Returns:
            True after start(), until stop().
        """
        return cls.path is not None

    @staticmethod
    def _next(codes: dict, corpus: str, letter: str, width: int) -> str:
        """The next free code of a corpus.

        Args:
            codes: The codes so far.
            corpus: The corpus.
            letter: 'C' or 'F'.
            width: The digits, e.g. 2 for C01.

        Returns:
            e.g. 'C13'.
        """
        used = [int(code[1:]) for (c, _), code in codes.items() if c == corpus and code[1:].isdigit()]
        return f"{letter}{(max(used) + 1) if used else 1:0{width}d}"

    @classmethod
    def child(cls, corpus: str, child: str) -> str:
        """The code of a child, given a new one if it has none yet.

        Args:
            corpus: The corpus.
            child: The child as the corpus names it (Corpus.child_key).

        Returns:
            The code, e.g. 'C03'.
        """
        key = (str(corpus), str(child))
        if key not in cls.children:
            cls.children[key] = cls._next(cls.children, key[0], "C", 2)
            cls.changed = True
            cls._names.pop(key[0], None)
        return cls.children[key]

    @classmethod
    def child_id(cls, child_id: str) -> str:
        """A child named as 'corpus:child' (Sample.child_id), for text that Results shows: 'corpus code' while coding
        is started, the id itself otherwise.

        Args:
            child_id: e.g. 'Garvey:ZED'.

        Returns:
            e.g. 'Garvey C03' (started) or 'Garvey:ZED' (not started, or no ':' in the id).
        """
        if not cls.active() or ":" not in child_id:
            return child_id
        corpus, child = child_id.split(":", 1)
        return f"{corpus} {cls.child(corpus, child)}"

    @classmethod
    def file(cls, corpus: str, file: str) -> str:
        """The code of a file, given a new one if it has none yet.

        Args:
            corpus: The corpus.
            file: The file's path inside the corpus folder (\\ or / between folders).

        Returns:
            The code, e.g. 'F042'.
        """
        key = (str(corpus), str(file).replace("/", "\\"))
        if key not in cls.files:
            cls.files[key] = cls._next(cls.files, key[0], "F", 3)
            cls.changed = True
        return cls.files[key]

    @classmethod
    def register(cls, samples: list) -> None:
        """Give the children and files of some samples their codes, in order (corpus, child, file), so that new codes
        follow that order and the children's names are known when other text is coded. Does nothing if not started.

        Args:
            samples: Samples (each with corpus, child and file).
        """
        if not cls.active():
            return
        for s in sorted(samples, key=lambda s: (str(s.corpus), str(s.child), str(s.file))):
            cls.child(s.corpus, s.child)
            cls.file(s.corpus, s.file)

    @classmethod
    def names(cls, corpus: str) -> tuple[re.Pattern, dict, dict] | None:
        """The names of a corpus's coded children as one pattern of whole words (names with at least 3 characters and
        a letter; short ids such as 01 are left alone): each name as written and with a capital first letter, and in
        PREFIX_CORPORA every word with a capital first letter that starts with a 3-letter key.

        Args:
            corpus: The corpus.

        Returns:
            (the pattern, form of a name -> child, 3-letter key in capitals -> child), or None if the corpus has no
            such name.
        """
        if corpus not in cls._names:
            forms: dict[str, str] = {}
            for c, child in cls.children:
                if c != corpus or len(child) < 3 or not re.search(r"[A-Za-z]", child):
                    continue
                forms[child] = child
                if child.isalpha():
                    forms.setdefault(child[0].upper() + child[1:].lower(), child)     # ZED -> Zed, zed -> Zed
            prefixes = ({child: child for c, child in cls.children if c == corpus and len(child) == 3
                         and child.isalpha() and child.isupper()} if corpus in cls.PREFIX_CORPORA else {})
            words = [re.escape(w) for w in sorted(forms, key=len, reverse=True)]
            if prefixes:                                    # Zed + more small letters: Zedekiah
                words.insert(0, "(?:" + "|".join(k[0] + k[1:].lower() for k in sorted(prefixes)) + ")[a-z]+")
            cls._names[corpus] = ((re.compile(r"(?<![\w-])(" + "|".join(words) + r")(?![\w-])"), forms, prefixes)
                                  if words else None)
        return cls._names[corpus]

    @classmethod
    def file_in_text(cls, corpus: str, path: str, near: str = "") -> str:
        """The code of a file named inside a text. A file name without folders is looked for first in the folder of
        the row's own file, then in every folder of the corpus (if it is in exactly one); a file not found gets a new
        code, beside the row's own file.

        Args:
            corpus: The corpus.
            path: The path as written, e.g. '24P\\99X.cha' or '020712.cha'.
            near: The row's own file (its File column), or ''.

        Returns:
            The file's code, e.g. 'F042' (a new code if the file has none yet).
        """
        path = path.replace("/", "\\")
        if (corpus, path) in cls.files:
            return cls.files[(corpus, path)]
        beside = path
        if "\\" not in path and "\\" in near:
            beside = near.replace("/", "\\").rsplit("\\", 1)[0] + "\\" + path
            if (corpus, beside) in cls.files:
                return cls.files[(corpus, beside)]
        ends = [f for c, f in cls.files if c == corpus and f.lower().endswith("\\" + path.lower())]
        return cls.files[(corpus, ends[0])] if len(ends) == 1 else cls.file(corpus, beside)

    @classmethod
    def text(cls, corpus: str, value: str, near: str = "") -> str:
        """Replace the file paths in a text with their file codes, then the names of a corpus's children with their
        codes.

        Args:
            corpus: The corpus.
            value: The text.
            near: The row's own file (its File column), or '' (for a file name without folders, see file_in_text()).

        Returns:
            The text with codes for file paths and names.
        """
        value = cls.FILE_IN_TEXT.sub(lambda m: cls.file_in_text(corpus, m.group(1), near), value)
        found = cls.names(corpus)
        if not found:
            return value
        pattern, forms, prefixes = found

        def code(m: re.Match) -> str:
            word = m.group(1)
            return cls.children[(corpus, forms[word] if word in forms else prefixes[word[:3].upper()])]

        return pattern.sub(code, value)

    @classmethod
    def code_rows(cls, header: list[str], rows: list[tuple]) -> list[tuple]:
        """The rows of one sheet with codes: the child and file columns get codes, and in the other text of a row the
        file paths and the names of that corpus's children are replaced (text()). A child column in a sheet without a
        corpus column holds 'corpus:child' (Sample.child_id) and shows 'corpus code'. Does nothing if not started.

        Args:
            header: The column names.
            rows: The rows.

        Returns:
            The rows with codes.
        """
        if not cls.active():
            return rows
        corpus_col = next((i for i, h in enumerate(header) if h in cls.CORPUS_COLUMNS), None)
        file_col = next((i for i, h in enumerate(header) if h in cls.FILE_COLUMNS), None)
        kinds = {i: "child" if h in cls.CHILD_COLUMNS else "file" if h in cls.FILE_COLUMNS else
                 "files" if h in cls.FILE_LIST_COLUMNS else "" for i, h in enumerate(header)}
        out = []
        for row in rows:
            corpus = str(row[corpus_col]) if corpus_col is not None and row[corpus_col] is not None else ""
            near = row[file_col] if file_col is not None and isinstance(row[file_col], str) else ""
            new = []
            for i, v in enumerate(row):
                kind = kinds.get(i, "")
                if not isinstance(v, str) or not v or i == corpus_col:
                    new.append(v)
                elif kind == "child":
                    if corpus_col is None and ":" in v:
                        new.append(cls.child_id(v))
                    else:
                        new.append(cls.child(corpus, v[len(corpus) + 1:] if v.startswith(corpus + ":") else v))
                elif kind == "file":
                    new.append(cls.file(corpus, v))
                elif kind == "files":
                    new.append(v if v.startswith("(") else ", ".join(cls.file(corpus, f) for f in v.split(", ")))
                else:
                    new.append(cls.text(corpus, v, near) if corpus else v)
            out.append(tuple(new))
        return out

    @classmethod
    def save(cls) -> None:
        """Write the key file, if a code was added. Gives a PermissionError if it is open in Excel."""
        if not cls.active() or not cls.changed:
            return
        cls.path.parent.mkdir(parents=True, exist_ok=True)
        wb = Workbook()
        ws = wb.active
        ws.title = "Children"
        ws.append(["Corpus", "Code", "Child"])
        for (corpus, child), code in sorted(cls.children.items(), key=lambda kv: (kv[0][0], kv[1])):
            ws.append([corpus, code, child])
        ws = wb.create_sheet("Files")
        ws.append(["Corpus", "Code", "File"])
        for (corpus, file), code in sorted(cls.files.items(), key=lambda kv: (kv[0][0], kv[1])):
            ws.append([corpus, code, file])
        ws = wb.create_sheet("About")
        ws.append(["Note"])
        ws.append(["The key from the codes in the Excel files of Results to the children and files. Private: never "
                   "share this file. The codes stay the same in every program and run; a new child or file gets the "
                   "next free code of its corpus. Delete this file only if all codes may change."])
        wb.save(cls.path)
        cls.changed = False
