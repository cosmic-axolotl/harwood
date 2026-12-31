"""The calls, for run.py (IRAF) and test_quadred_iraf.py: IRAF's commands of each case."""

CASES = {}


def _add(name, *lines):
    CASES[name] = lines


OT = "fixpix- overscan+ trim+ zerocor- darkcor- flatcor-"
for _k in ("q4h", "q2h", "p2h", "q4", "q2", "q1", "w2"):
    for _w in ("datasec", "trimsec", "biassec", "reflect", "duplicate"):
        _add(f"sec_{_k}_{_w}", f'quadsections {_k}o1 window={_w} template="$I $A $S\\n"')
        _add(f"part_{_k}_{_w}",
             f'quadsections {_k}o1 window={_w} section="[10:50,5:40]" template="$A$S "')
    _add(f"split_{_k}", f"quadsplit {_k}o1")
    _add(f"splitjoin_{_k}", f"quadsplit {_k}o1 output=par", "quadjoin par output=whole")
    _add(f"scale_{_k}", f"quadscale {_k}o1 out gain11=1.1 gain12=1.5 gain21=2 gain22=2.4")
    _add(f"gain_{_k}", f'gainmeasure {_k}f1 {_k}f2 {_k}z1 {_k}z2 "[6:30,5:25]"')
    _add(f"stat_{_k}", f"qstatistics {_k}o1")
    _add(f"ot_{_k}", f"quadproc {_k}o1 {OT}")
    _add(f"red_{_k}", f"quadproc {_k}o1 {OT}",
         f'quadsections {_k}o1 window=datasec template="$I $A $S\\n"',
         f'quadsections {_k}o1 window=reflect section="[3:9,4:12]"',
         f"quadscale {_k}o1 out gain11=2 gain12=3 gain21=4 gain22=5 opperation=divide")
    _add(f"all_{_k}", f"quadproc {_k}z1,{_k}f1,{_k}d1,{_k}o1 fixpix- darkcor+")
_add("sec_default", "quadsections q4ho1")
_add("sec_name", 'quadsections "q4ho1[1:50,1:20],q2o1[30:60,*]" window=trimsec')
_add("sec_mixed", f"quadproc q4o1 {OT}", 'quadsections "q4o1,q4z1" window=trimsec')
_add("sec_tab", 'quadsections q4ho1 window=trimsec template="%18tAMP$A $S\\n"')
_add("split_real", "quadsplit r4ho1 output=par", "quadjoin par output=whole delete-")
_add("split_noclob", "quadsplit q2ho1", "quadsplit q2ho1 clobber-")
_add("join_inplace", "quadsplit q4ho1", "quadjoin q4ho1")
_add("join_backup", "backup=B", "quadsplit q4ho1", "quadjoin q4ho1")
_add("join_part", "quadsplit q4ho1", "imdelete q4ho1.22 verify-", "quadjoin q4ho1 output=out")
_add("join_none", "quadjoin nothere output=out")
_add("scale_div", "quadscale q4ho1 out gain11=2 gain12=3 gain21=4 gain22=5 opperation=divide")
_add("scale_zero", "quadscale q4ho1 out gain11=0 opperation=divide")
_add("scale_neg", "quadscale q2o1 out gain11=-1 gain12=0")
_add("gain_nohead", 'gainmeasure q4hf1 q4hf2 q4hz1 q4hz2 "[6:30,5:25]" print_headers-')
_add("gain_all", 'gainmeasure q4hf1 q4hf2 q4hz1 q4hz2 ""')
_add("gain_out", 'gainmeasure q4hf1 q4hf2 q4hz1 q4hz2 "[60:70,5:25]"')
_add("gain_indef", 'gainmeasure q4hf1 q4hf1 q4hz1 q4hz2 "[6:30,5:25]"')
_add("stat_trim", 'qstatistics q4ho1 window=trimsec fields="image,npix,mean,midpt,mode"')
_add("stat_bias", "qstatistics q2ho1 window=biassec format-")
_add("hist_list", "qhistogram q4ho1 listout+ nbins=8 autoscale-")
_add("hist_trim", "qhistogram q2o1 window=trimsec listout+ z1=1500 z2=2200 nbins=7")
_add("fit", f"quadproc q4ho1 {OT} function=chebyshev order=3 niterate=2 low=2 high=2 naver=2")
_add("fit_sample", f'quadproc q2o1 {OT} function=spline3 order=2 sample="3:28"')
_add("ovonly", "quadproc q4ho1 fixpix- overscan+ trim- zerocor- darkcor- flatcor-")
_add("trimonly", "quadproc q4o1 fixpix- overscan- trim+ zerocor- darkcor- flatcor-")
_add("fix", "quadproc q4ho1 fixpix+ zerocor- darkcor- flatcor- fixfile=bad.dat")
_add("fix_old", "quadproc q2o1 fixpix+ zerocor- darkcor- flatcor- fixfile=bad.dat")
_add("fix_multi", "quadproc q4ho1 fixpix+ zerocor- darkcor- flatcor- fixfile=multi.dat")
_add("again", f"quadproc q4ho1 {OT}", "quadproc q4ho1,q4hz1 fixpix- darkcor- flatcor-")
_add("params", "quadproc q4ho1 fixpix- darkcor- zero=q4hz1 flat=q4hf1")
_add("type", f"quadproc q4ho1,q4hz1,q4hf1 {OT} ccdtype=object")
_add("type_none", f"quadproc q4ho1,q4hz1 {OT} ccdtype=flat")
_add("flat_type", "quadproc q4hz1,q4hf1,q4ho1 fixpix- darkcor- ccdtype=flat")
_add("mixed", "quadproc q4hz1,q4hf1,q4ho1,q1z2 fixpix- darkcor- flatcor- zerocor-")
_add("pixeltype", 'pixeltype="short real"', "quadproc q4ho1 fixpix- darkcor- flatcor- zero=q4hz1")
_add("verbose", "verbose+", "quadproc q4ho1 fixpix- darkcor- flatcor- zero=q4hz1")
_add("backup", "backup=B", "quadproc q4ho1 fixpix- darkcor- flatcor- zero=q4hz1")
_add("zero", "qzerocombine q4hz?.fits")
_add("zero_proc", "quadproc.fixpix=no", "qzerocombine q4hz?.fits output=Z process+")
_add("flat", "qflatcombine q4hf?.fits process-")
_add("dark", "qdarkcombine q4hd?.fits process-")
_add("night", "qzerocombine q4hz?.fits process-", "quadproc.fixpix=no", "quadproc.darkcor=no",
     "quadproc.zero=\"Zero\"", "quadproc.flat=\"FlatV\"", "qflatcombine q4hf?.fits",
     "quadproc q4ho1")
