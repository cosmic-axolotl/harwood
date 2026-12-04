# Image formats, extensions, mosaics and 3D cubes

## Supported file extensions

harwood reads FITS images in all of their common on-disk forms, plus IRAF's
pixel-list masks:

| extension | what it is | how harwood handles it |
|---|---|---|
| `.fits`, `.fit`, `.fts` | Standard uncompressed FITS (single HDU or multi-extension MEF) | Read and written natively, including harwood's `SCI`/`VAR`/`DQ` layout and astropy's `CCDData` layout |
| `.fits.fz`, `.fit.fz`, `.fts.fz`, `.fz` | Tile-compressed FITS (`fpack` / CFITSIO, `CompImageHDU`) used by archives such as NOIRLab (DECam, Mosaic), Pan-STARRS, ZTF and LCO | Decompressed transparently on read, inheriting primary-header keywords when `INHERIT = T`. Integer frames compressed with Rice are lossless |
| `.fits.gz`, `.fit.gz`, `.fts.gz` | Gzip-compressed FITS | Decompressed transparently on read |
| `.pl` | IRAF pixel-list mask | Read as an integer mask (and written by mask tasks such as `ccdmask` and `imcopy`) |

Omitting the extension on the command line (`arc` instead of `arc.fits` or
`arc.fits.fz`) resolves to the first matching file on disk (`.fits`, `.fit`,
`.fts`, `.fits.fz`, `.fz`, `.fits.gz`).

## What harwood writes

By default, tasks write standard uncompressed `.fits` files. When a task
derives output names automatically from compressed inputs (writing into a run
directory or an output folder), `obj.fits.fz` becomes `obj.fits` so an
uncompressed image is never mislabelled as `.fz`.

If you explicitly ask for a `.fz` destination in [imcopy](task:imcopy) or a
MEF writer (for example `harwood imcopy frame.fits frame.fits.fz`), harwood
writes a genuine tile-compressed `CompImageHDU`.

## Multi-extension FITS (MEF) and mosaics

Archive exposures from mosaic cameras (such as NOIRLab DECam `c4d_*_ori.fits.fz`
with 70 CCD extensions `S1..N31`, or Mosaic `ksb_*` with `IM1..IM16`) store the
exposure metadata in an empty primary HDU (`0`) and each detector in its own
extension (`1`, `2`, ...).

- With no extension named, harwood opens the **first HDU that holds pixels**.
- To pick a specific detector, append the extension name or 1-based number in
  brackets — always **quoted in the shell** so brackets are not treated as
  wildcards:

```bash
harwood imheader 'c4d_170804_023910_ori.fits.fz[S1]'
harwood imstatistics 'c4d_170804_023910_ori.fits.fz[2]'
harwood display 'obj.fits[SCI,2]'
```

### Extracting one CCD from a mosaic

Use [imcopy](task:imcopy) to pull a single detector out of a mosaic (compressed
or uncompressed) into a standalone 2D `.fits` file, preserving the inherited
primary-header keywords and pixel type:

```bash
harwood imcopy 'c4d_170804_023910_ori.fits.fz[S1]' s1.fits
```

You can combine an extension selector with a 1-based `(x, y)` pixel section in
one command:

```bash
harwood imcopy 'c4d_170804_023910_ori.fits.fz[S1][100:500,100:500]' s1_cut.fits
```

To inspect which extensions a file contains, run `harwood imheader` on the file
or inspect it with `astropy.io.fits` (`fitsinfo`).

## 3D cubes and flattening 3D to 2D

Some archive images arrive as 3D cubes (`NAXIS = 3`), either with multiple
planes or with a single degenerate third axis such as `(1, ny, nx)`
(`NAXIS3 = 1`). Tasks that expect a 2D frame (such as `daophot` tasks,
`daofind`, `phot` or `imexamine`) will ask for a 2D plane.

In IRAF section syntax, a **bare integer** on an axis drops that axis, whereas
a range with `:` keeps it:

- `[*,*,1]` selects plane 1 and **reduces the 3D cube to 2D** (`NAXIS = 2`).
- `[*,*,1:1]` selects plane 1 while **keeping it 3D** (`NAXIS = 3`, `NAXIS3 = 1`).

You can pass `[*,*,1]` directly to any task, or flatten the cube once into a
standalone 2D `.fits` file with [imcopy](task:imcopy):

```bash
# Flatten a 3D cube (e.g. NAXIS3 = 1) to a 2D image
harwood imcopy 'psg_140822_010532_ori.fits.fz[*,*,1]' m15_2d.fits

# Or read a single 2D plane directly without writing a copy
harwood imstatistics 'psg_140822_010532_ori.fits.fz[*,*,1]'
```

If the cube lives in a specific extension of a MEF file, combine both brackets:

```bash
harwood imcopy 'cube.fits.fz[1][*,*,1]' plane1_2d.fits
```

## Unpacking `.fits.fz` files in bulk

You do not need to decompress `.fits.fz` files before using harwood. If you
still want an uncompressed copy of an entire multi-extension archive file on
disk (for example to share with tools that do not read `CompImageHDU`), you can
use CFITSIO's `funpack`:

```bash
funpack exposure.fits.fz
funpack -O output.fits exposure.fits-noirlab.fz
```
