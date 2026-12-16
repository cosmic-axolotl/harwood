"""IRAF's own CL (irafcl), as these are CL scripts: PyRAF translates them."""
import os, shutil, subprocess, sys
sys.path.insert(0, ".")
from cases import CASES
os.makedirs("iraf", exist_ok=True)
lines = ["images", "imcoords"]
for tag, (task, image, ref, kw) in CASES.items():
    out = f"iraf/{tag}.fits"
    if os.path.exists(out):
        os.remove(out)
    if image:
        shutil.copy(f"{image}.fits", out)
    args = [f'"{out}"']
    if ref:
        args.append(f'wcsref="{ref}.fits"')
    for k, v in kw.items():
        args.append(f'{k}={v}' if not isinstance(v, str) or v in ("INDEF",) else
                    (f'{k}={v}' if v in ("yes", "no") else f'{k}="{v}"'))
    lines.append(f"{task} ({', '.join(args)})")
lines.append("logout")
open("iraf/run.cl", "w").write("\n".join(lines) + "\n")
r = subprocess.run(["irafcl"], stdin=open("iraf/run.cl"), capture_output=True, text=True,
                   timeout=300)
open("iraf/run.log", "w").write(r.stdout + r.stderr)
