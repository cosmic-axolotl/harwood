"""The catalogues the sessions start from."""

import shutil
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE.parent
#: The package's own test catalogues, which pttest uses too.
TEST = DATA.parent.parent / "src" / "harwood" / "data" / "iraf" / "ptoolstest"


def write(folder):
    folder = Path(folder)
    for name, source in (("t1", TEST / "test1.dat"), ("t2", TEST / "test2.dat"),
                         ("mag", DATA / "iraf_daophot" / "m.mag"),
                         ("grp", DATA / "iraf_daophot" / "g_g2.grp"),
                         ("als", DATA / "iraf_daophot" / "a_g2.als"),
                         ("arr", DATA / "iraf_phot_format" / "photA.mag")):
        shutil.copy(source, folder / name)
        lines, records, kept = (folder / name).read_text().splitlines(True), 0, []
        for line in lines:
            if records < 40 or line.startswith("#"):
                kept.append(line)
            records += not line.startswith("#") and not line.endswith("\\\n")
        (folder / name).write_text("".join(kept))
    (folder / "cat").write_text((folder / "t1").read_text() + (folder / "t2").read_text())
    (folder / "plain").write_text("1 2 3\n4 5 6\n")
