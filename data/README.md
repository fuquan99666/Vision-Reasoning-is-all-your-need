# Data

No dataset files are committed. `VREASON_ROOT` (default: the repository
root) controls where this tree is looked up.

Expected layout:

```
data/
  visualswap/<subset>/test-00000-of-00001.parquet   # VS-Bench modified images
  visualswap_orig/<subset>.tsv                      # original VLMEvalKit rows + I_b
```

Subsets under `visualswap/`: `MathVista_MINI`, `MathVerse_MINI`,
`MathVision`, `MMMU_Pro_10c_COT` (see `VS_SUBSETS` in
`src/vreason/plugins/visualswap/dataset.py`).

## Download

You need `huggingface_hub` (already in `requirements.txt`) for the modified
images and `curl` for the original TSVs. Run these from the repository root.

### 1. VS-Bench modified images (about 217 MB)

```bash
hf download ChufanSHI/VisualSwap --repo-type dataset --local-dir data/visualswap
```

This produces `data/visualswap/<subset>/test-00000-of-00001.parquet`. If the
download asks for authentication, run `hf auth login` first. In mainland China
you can set `HF_ENDPOINT=https://hf-mirror.com` before the command.

### 2. Original VLMEvalKit TSVs (about 451 MB total)

The upstream file names are not always the local names, so save them with
`-o` exactly as below:

```bash
mkdir -p data/visualswap_orig
curl -L -o data/visualswap_orig/MathVista_MINI.tsv \
  https://opencompass.openxlab.space/utils/VLMEval/MathVista_MINI.tsv
curl -L -o data/visualswap_orig/MathVerse_MINI.tsv \
  http://opencompass.openxlab.space/utils/benchmarks/MathVerse/MathVerse_MINIV.tsv
curl -L -o data/visualswap_orig/MathVision.tsv \
  https://opencompass.openxlab.space/utils/VLMEval/MathVision.tsv
curl -L -o data/visualswap_orig/MMMU_Pro_10c.tsv \
  https://opencompass.openxlab.space/utils/VLMEval/MMMU_Pro_10c.tsv
```

Verify the downloads (Linux/macOS):

```bash
md5sum data/visualswap_orig/*.tsv
```

| file | md5 |
|---|---|
| `MathVista_MINI.tsv` | `f199b98e178e5a2a20e7048f5dcb0464` |
| `MathVerse_MINI.tsv` | `5017caca32b7fa110c350a1bea861b65` |
| `MathVision.tsv` | `93f6de14f7916e598aa1b7165589831e` |
| `MMMU_Pro_10c.tsv` | `22cee868fe6b680d14b99bfff6db8172` |

### Minimal setup

To try one subset, only these two files are needed:

```
data/visualswap/MathVista_MINI/test-00000-of-00001.parquet
data/visualswap_orig/MathVista_MINI.tsv
```

## Relocating artifacts

`data/*` is gitignored. If the data lives outside this repository, point
`VREASON_ROOT` at a directory that contains `data/`, `models/` and
`results/` with the layout above.
