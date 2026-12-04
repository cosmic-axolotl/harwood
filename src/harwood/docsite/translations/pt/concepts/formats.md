<!-- from: 0eae5a476376 -->
# Formatos de imagem, extensões, mosaicos e cubos 3D

## Extensões de arquivo suportadas

O harwood lê imagens FITS em todas as formas comuns em disco, além das
máscaras de lista de pixels do IRAF:

| extensão | o que é | como o harwood trata |
|---|---|---|
| `.fits`, `.fit`, `.fts` | FITS padrão sem compressão (HDU único ou multi-extensão MEF) | Leitura e escrita nativas, incluindo o layout `SCI`/`VAR`/`DQ` do harwood e o `CCDData` do astropy |
| `.fits.fz`, `.fit.fz`, `.fts.fz`, `.fz` | FITS comprimido por blocos (`fpack` / CFITSIO, `CompImageHDU`), usado em arquivos como NOIRLab (DECam, Mosaic), Pan-STARRS, ZTF e LCO | Descomprimido de forma transparente na leitura, herdando as palavras-chave do header primário quando `INHERIT = T`. Imagens inteiras comprimidas com Rice são sem perdas (*lossless*) |
| `.fits.gz`, `.fit.gz`, `.fts.gz` | FITS comprimido com gzip | Descomprimido de forma transparente na leitura |
| `.pl` | Máscara de lista de pixels do IRAF | Lida como máscara inteira (e escrita por tarefas de máscara como `ccdmask` e `imcopy`) |

Omitir a extensão na linha de comando (`arc` em vez de `arc.fits` ou
`arc.fits.fz`) resolve para o primeiro arquivo correspondente em disco
(`.fits`, `.fit`, `.fts`, `.fits.fz`, `.fz`, `.fits.gz`).

## O que o harwood grava

Por padrão, as tarefas gravam arquivos `.fits` comuns (sem compressão). Quando
uma tarefa gera o nome de saída automaticamente a partir de uma entrada
comprimida (ao salvar num diretório de execução ou numa pasta de saída),
`obj.fits.fz` vira `obj.fits` para que uma imagem descomprimida nunca fique
rotulada por engano como `.fz`.

Se você pedir explicitamente um destino terminado em `.fz` no
[imcopy](task:imcopy) ou em tarefas MEF (por exemplo, `harwood imcopy
frame.fits frame.fits.fz`), o harwood grava um `CompImageHDU` realmente
comprimido por blocos.

## FITS multi-extensão (MEF) e mosaicos

Exposições de câmeras de mosaico em arquivos públicos (como DECam no NOIRLab,
`c4d_*_ori.fits.fz`, com 70 extensões de CCD `S1..N31`, ou Mosaic `ksb_*`, com
`IM1..IM16`) guardam os metadados da exposição num HDU primário vazio (`0`) e
cada detector em sua própria extensão (`1`, `2`, ...).

- Sem informar extensão, o harwood abre o **primeiro HDU que contém pixels**.
- Para escolher um detector específico, acrescente o nome ou número (a partir
  de 1) da extensão entre colchetes — sempre **entre aspas no shell**, para
  que os colchetes não sejam interpretados como curingas:

```bash
harwood imheader 'c4d_170804_023910_ori.fits.fz[S1]'
harwood imstatistics 'c4d_170804_023910_ori.fits.fz[2]'
harwood display 'obj.fits[SCI,2]'
```

### Como extrair apenas um CCD de um mosaico

Use [imcopy](task:imcopy) para extrair um único detector de um mosaico
(comprimido ou não) para um arquivo `.fits` 2D independente, preservando as
palavras-chave herdadas do header primário e o tipo de pixel:

```bash
harwood imcopy 'c4d_170804_023910_ori.fits.fz[S1]' s1.fits
```

Você pode combinar a seleção de extensão com uma seção de pixels `(x, y)` (a
partir de 1) no mesmo comando:

```bash
harwood imcopy 'c4d_170804_023910_ori.fits.fz[S1][100:500,100:500]' s1_cut.fits
```

Para ver quais extensões um arquivo possui, rode `harwood imheader` ou
inspecione com `astropy.io.fits` (`fitsinfo`).

## Cubos 3D e achatamento de 3D para 2D

Algumas imagens de arquivo vêm como cubos 3D (`NAXIS = 3`), seja com vários
planos ou com um terceiro eixo degenerado do tipo `(1, ny, nx)` (`NAXIS3 = 1`).
Tarefas estritamente 2D (como `daophot`, `daofind`, `phot` ou `imexamine`)
pedem um plano 2D.

Na sintaxe de seções do IRAF, um **inteiro isolado** em um eixo descarta esse
eixo, enquanto um intervalo com `:` o mantém:

- `[*,*,1]` seleciona o plano 1 e **reduz o cubo 3D para 2D** (`NAXIS = 2`).
- `[*,*,1:1]` seleciona o plano 1 **mantendo 3D** (`NAXIS = 3`, `NAXIS3 = 1`).

Você pode passar `[*,*,1]` diretamente a qualquer tarefa ou achatar o cubo uma
vez para um arquivo `.fits` 2D independente com [imcopy](task:imcopy):

```bash
# Achatar um cubo 3D (ex.: NAXIS3 = 1) para uma imagem 2D
harwood imcopy 'psg_140822_010532_ori.fits.fz[*,*,1]' m15_2d.fits

# Ou ler o plano 2D diretamente, sem gravar cópia
harwood imstatistics 'psg_140822_010532_ori.fits.fz[*,*,1]'
```

Se o cubo estiver dentro de uma extensão específica de um arquivo MEF, combine
os dois colchetes:

```bash
harwood imcopy 'cube.fits.fz[1][*,*,1]' plane1_2d.fits
```

## Descompactação em lote de arquivos `.fits.fz`

Não é necessário descompactar arquivos `.fits.fz` antes de usar o harwood. Se
ainda assim você quiser uma cópia descomprimida de todas as extensões em disco
(por exemplo, para abrir em programas que não leem `CompImageHDU`), use o
`funpack` do CFITSIO:

```bash
funpack exposure.fits.fz
funpack -O saida.fits exposure.fits-noirlab.fz
```
