"""The sessions of longslit's extinction, fluxcalib, fceval and lscombine gabarito:
name: (task, its parameters by IRAF's names); "dispaxis" is longslit's own."""

CASES = {}


def _add(prefix, task, base, **cases):
    for name, params in cases.items():
        CASES[f"{prefix}_{name}"] = (task, base | params)


_add("ex", "extinction", dict(output="o", extinction="ext.dat"),
     x=dict(input="spx"), y=dict(input="spy"), short=dict(input="spi"), one=dict(input="one"),
     cube=dict(input="cube"), cubey=dict(input="cubey"), cd=dict(input="spcd"),
     log=dict(input="splog"), red=dict(input="spred"),
     kpno=dict(input="spx", extinction="onedstds$kpnoextinct.dat"),
     ctio=dict(input="spy", extinction="onedstds$ctioextinct.dat"),
     zd=dict(input="zd"), ha=dict(input="ha"), st=dict(input="st"),
     inplace=dict(input="spx", output="spx"), sky=dict(input="st", output="st"),
     turned=dict(input="turned"), noaxis=dict(input="noaxis", dispaxis=1),
     nodc=dict(input="nodc"), nosky=dict(input="nosky"), done=dict(input="done"),
     few=dict(input="spx,spy", output="o"), two=dict(input="spx,nodc,spy", output="o,p,q"))

_add("fl", "fluxcalib", dict(output="o", fluxfile="sens"),
     x=dict(input="spx"), y=dict(input="spy"), short=dict(input="spi"), one=dict(input="one"),
     cube=dict(input="cubey"), log=dict(input="splog"), cd=dict(input="spcd"),
     fnu=dict(input="spx", fnu=True), fnulog=dict(input="splog", fnu=True),
     same=dict(input="spx", fluxfile="senssame"),
     samefnu=dict(input="spx", fluxfile="senssame", fnu=True),
     senslog=dict(input="spx", fluxfile="senslog"),
     bothlog=dict(input="splog", fluxfile="senslog"),
     edge=dict(input="spx", fluxfile="sensedge"),
     beyond=dict(input="spx", fluxfile="sensshort"),
     exptime=dict(input="spy", exposure="exptime"), red=dict(input="spred"),
     inplace=dict(input="spx", output="spx"), two=dict(input="spx,splog,spy", output="o,p,q"),
     turned=dict(input="turned"), noaxis=dict(input="noaxis", dispaxis=1),
     notime=dict(input="notime"), zero=dict(input="zero"), done=dict(input="done"),
     lost=dict(input="notime", output="notime"))

_add("fc", "fceval", dict(input="coords.txt", output="o.txt"),
     wave=dict(fitnames="arc"), slit=dict(fitnames="arct"),
     both=dict(fitnames="arct,arc"), twowave=dict(fitnames="arc,legarc"),
     twoslit=dict(fitnames="arct,arcu"), slitwave=dict(fitnames="arct,arc,legarc"),
     four=dict(fitnames="arct,arcu,arc,legarc"),
     stdout=dict(fitnames="arc", output="STDOUT"), missing=dict(fitnames="none"))

NOISE = dict(rdnoise="RDN", gain="GAIN", snoise="0.01")
_add("ls", "lscombine", dict(input="s1,s2,s3", output="o"),
     plain={}, median=dict(combine="median"), sum=dict(combine="sum"),
     linear=dict(interptype="linear"), nearest=dict(interptype="nearest"),
     poly3=dict(interptype="poly3"), poly5=dict(interptype="poly5"),
     grid=dict(x1=5.0, x2=30.0, y1=5010.0, y2=5090.0),
     steps=dict(dx=0.5, dy=3.0), size=dict(nx=20, ny=30),
     from1=dict(y1=5010.0, dy=1.5, ny=40), to2=dict(y2=5080.0, dy=1.5, ny=40),
     all4=dict(y1=5010.0, y2=5080.0, dy=1.5, ny=7), down=dict(dy=-2.0),
     same=dict(input="h1,h2,h3"), samemove=dict(input="h1,h2,h3", y1=4990.0),
     back=dict(input="s1,back"), backs=dict(input="back,back"), one=dict(input="s2"),
     scale=dict(scale="median", zero="none", weight="exposure", expname="EXPTIME"),
     zero=dict(scale="exposure", zero="mean", expname="EXPTIME", statsec="[5:30,10:40]"),
     mode=dict(scale="mode", weight="mode"),
     sigclip=dict(reject="sigclip", lsigma=1.0, hsigma=1.0, nkeep=1),
     avsig=dict(reject="avsigclip", scale="exposure", expname="EXPTIME", hsigma=1.5),
     ccd=dict(reject="ccdclip", scale="exposure", expname="EXPTIME", **NOISE),
     cr=dict(reject="crreject", scale="exposure", expname="EXPTIME", grow=1.0, **NOISE),
     minmax=dict(reject="minmax", nlow=0, nhigh=1), pclip=dict(reject="pclip"),
     thresh=dict(lthreshold=100.0, hthreshold=2000.0, blank=-1.0),
     masks=dict(input="m1,m2,m3", masktype="goodvalue"),
     samemasks=dict(input="g1,g2,g3", masktype="goodvalue"),
     unmasked=dict(input="m1,m2,m3"),
     outputs=dict(reject="minmax", nlow=0, nhigh=1, sigmas="sig", nrejmasks="nrej.pl",
                  rejmasks="rej.pl", bpmasks="bpm.pl", expmasks="exp.pl", expname="EXPTIME"),
     limits=dict(outlimits="5 25 11 40"), short=dict(input="i1,i2,i3"),
     shortsame=dict(input="i1,i1"), extension=dict(input="s1.fits,s2.fits"),
     twelve=dict(input=",".join(f"q{k:02d}" for k in range(1, 13)), scale="@scales.txt"),
     twelvefree=dict(input=",".join(f"q{k:02d}" for k in range(1, 13))),
     somemask=dict(input="s1,m2,m3", masktype="goodvalue"),
     lastmask=dict(input="m1,s2,s3", masktype="goodvalue"))
