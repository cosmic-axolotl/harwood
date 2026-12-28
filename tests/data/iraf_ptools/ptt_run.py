"""IRAF 2.18's pttest, through PyRAF: python3 ptt_run.py iraf-source folder, which writes
pttest.log.gz. The script that comes with IRAF stops half way: the table it makes has a name
that its own istable does not take for a table's. Here the tables are called .tab."""

import gzip
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
source, folder = (Path(a).resolve() for a in sys.argv[1:3])
text = (source / "noao" / "digiphot" / "ptools" / "pttest.cl").read_text()
text = text.replace("procedure pttest", "procedure mytest").replace('".tbl.1"', '"_tbl.tab"')
start = text.index("if (! defpac")
head, tables = text[:start], text[start:]
for name in ("app.1", "sel.1", "srt.1", "srt.2"):
    tables = tables.replace(f'".{name}"', f'"_{name.replace(".", "")}.tab"')
folder.mkdir(parents=True, exist_ok=True)
os.chdir(folder)
Path("mytest.cl").write_text(head + tables)
Path("answer").write_text("y\n")

from pyraf import iraf  # noqa: E402 -- in the folder it is to run in

for package in ("nttools", "noao", "digiphot", "ptools"):
    getattr(iraf, package)(_doprint=0)
iraf.task(mytest="mytest.cl")
iraf.mytest("w", ptlogfile="", ptplotfile="", Stdin="answer", Stdout="out", Stderr="err")
(HERE / "pttest.log.gz").write_bytes(gzip.compress(Path("w.log").read_bytes(), 9, mtime=0))
