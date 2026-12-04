"""Writes gabarito.json: SLALIB as IRAF 2.18 compiles it, called through ctypes.

libsla.so is IRAF's own archive linked as a shared library (the three routines
it names but nothing here calls are stubbed):

    printf 'void slnutc80_(void){}\nvoid slepv_(void){}\nvoid slpltu_(void){}\n' > stub.c
    gcc -shared -fPIC -o libsla.so stub.c -Wl,--whole-archive \
        /usr/lib/iraf/lib/libslalib.a -Wl,--no-whole-archive \
        /usr/lib/iraf/unix/bin/libf2c.a -lm

Values are stored as float.hex(), so the comparison is bit for bit.
"""
import ctypes as C
import json
import math
import random
import sys

L = C.CDLL(sys.argv[1] if len(sys.argv) > 1 else "./libsla.so")
D = C.c_double


def b(x):
    return C.byref(D(x))


def call(name, args, nout, ints=()):
    outs = [D() for _ in range(nout)]
    a = [C.byref(C.c_int(v)) if k in ints else b(v) for k, v in enumerate(args)]
    getattr(L, name)(*a, *[C.byref(o) for o in outs])
    return [o.value for o in outs]


random.seed(7)
rows = []
for _ in range(60):
    r = random.uniform(0, 2 * math.pi)
    d = random.uniform(-1.5, 1.5)
    ep = random.uniform(1850, 2100)
    ep2 = random.uniform(1850, 2100)
    mjd = random.uniform(20000, 70000)
    eq = random.choice([0.0, random.uniform(1900, 2100)])
    row = {"in": [r, d, ep, ep2, mjd, eq]}
    for sysno in (1, 2):
        ra, de = D(r), D(d)
        L.slprcs_(C.byref(C.c_int(sysno)), b(ep), b(ep2), C.byref(ra), C.byref(de))
        row[f"prcs{sysno}"] = [ra.value, de.value]
    row["addet"] = call("sladet_", [r, d, ep], 2)
    row["subet"] = call("slsuet_", [r, d, ep], 2)
    row["fk45z"] = call("slf45z_", [r, d, ep], 2)
    row["fk54z"] = call("slf54z_", [r, d, ep], 4)
    row["fk5hz"] = call("slf5hz_", [r, d, ep], 2)
    row["hfk5z"] = call("slhf5z_", [r, d, ep], 4)
    row["eqgal"] = call("sleqga_", [r, d], 2)
    row["galeq"] = call("slgaeq_", [r, d], 2)
    row["galsup"] = call("slgasu_", [r, d], 2)
    row["supgal"] = call("slsuga_", [r, d], 2)
    row["eqecl"] = call("sleqec_", [r, d, mjd], 2)
    row["ecleq"] = call("sleceq_", [r, d, mjd], 2)
    row["pm"] = call("slpm_", [r, d, 1e-7, -2e-7, 0.1, 20.0, ep, ep2], 2)
    row["nutc"] = call("slnutc_", [mjd], 3)
    arrs = [(D * 3)() for _ in range(4)]
    L.slevp_(b(mjd), b(eq), *arrs)
    row["evp"] = [list(a) for a in arrs]
    row["map"] = call("slmap_", [r, d, 0.0, 0.0, 0.0, 0.0, eq or 2000.0, mjd], 2)
    row["amp"] = call("slamp_", [r, d, mjd, eq or 2000.0], 2)
    rows.append(row)


def hexify(x):
    if isinstance(x, list):
        return [hexify(v) for v in x]
    if isinstance(x, dict):
        return {k: hexify(v) for k, v in x.items()}
    return float(x).hex()


json.dump(hexify(rows), open("gabarito.json", "w"), indent=None)
