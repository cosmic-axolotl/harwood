"""What IRAF's rvidlines did in each case, as rvidlines.json: each run's standard
output and error and its graphs' metacode (base64), and after the last run the log
file and the database records."""

import base64
import json
import sys
from pathlib import Path

from rvid_cases import CASES

results = Path(sys.argv[1])
target = Path(__file__).with_name("rvidlines.json")
# cases not run this time keep what they had
gold = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}


def text(path: Path):
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else None


for case, runs in CASES.items():
    work = results / case
    if not work.exists():
        continue
    entry = {"runs": []}
    for index in range(len(runs)):
        vdm = work / f"g{index}.vdm"
        entry["runs"].append({
            "out": text(work / f"out{index}.txt"), "err": text(work / f"err{index}.txt"),
            "vdm": base64.b64encode(vdm.read_bytes()).decode() if vdm.exists() else ""})
    entry["log"] = text(work / "rvid.log")
    entry["database"] = {p.name: text(p) for p in sorted((work / "database").glob("*"))} \
        if (work / "database").exists() else {}
    gold[case] = entry
target.write_text(json.dumps(gold, indent=0), encoding="utf-8")
