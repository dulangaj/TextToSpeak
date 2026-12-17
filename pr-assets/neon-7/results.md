# Issue #7 results: drop torch and speed up cold start

## Before vs after

All three environments use CPython 3.13.16 (`uv venv`), include `.[dev]` plus `en-core-web-sm==3.8.0`, and were measured on the same Apple Silicon Mac with a warm disk cache after `.pyc` compilation.

| Metric | Before (baseline `.venv`) | After: constrained A/B (`-c`) | Delta (A/B) | After: fresh unconstrained | Delta (unconstrained) |
|---|---:|---:|---:|---:|---:|
| Venv size (`du -sk`, MiB) | 1,156.9 (1,184,620 KiB) | 559.8 (573,276 KiB) | -597.0 (-51.6%) | 632.5 (647,656 KiB) | -524.4 (-45.3%) |
| Installed packages | 99 | 92 | -7 | 96 | -3 |
| `torch` / `curated-*` installed | yes (`torch==2.14.0`) | no | removed | no | removed |
| `import spacy` median (7 runs) | 0.590 s (0.575–0.778) | 0.228 s (0.226–0.233) | -0.363 s (-61.4%) | 0.220 s (0.218–0.220) | -0.371 s (-62.8%) |
| `speak` median time-to-first-audio (7 runs) | 1.933 s (1.826–1.992) | 1.303 s (1.291–1.313) | -0.630 s (-32.6%) | 1.282 s (1.229–1.306) | -0.651 s (-33.7%) |
| `speak-serve` median time to `ready` (5 runs) | 1.796 s (1.709–1.823) | 1.201 s (1.175–1.282) | -0.595 s (-33.1%) | 1.477 s (1.269–2.460) | -0.319 s (-17.8%) |
| `speak-serve` median first `AUDIO` frame (5 runs) | 0.070 s (0.070–0.076) | 0.070 s (0.070–0.071) | -0.001 s (-0.9%) | 0.061 s (0.061–0.063) | -0.009 s (-12.9%) |
| `pytest -q` | 110 passed, 2 skipped | 111 passed, 1 skipped | +1 active test | 111 passed, 1 skipped | +1 active test |

### Measurement boundaries

- Venv size: `du -sk <venv>` after running `pytest` and `speak` (so `.pyc` files exist in all three venvs; before `.pyc` compilation the fresh venvs were 547.4 MiB constrained and 620.6 MiB unconstrained).
- `import spacy`: 1 warm-up + 7 runs of `<venv>/bin/python -c "import spacy"`.
- `speak` time-to-first-audio: 1 warm-up + 7 runs of `<venv>/bin/speak "Hello there. This is a test." -o <wav>` measured from process spawn to exit.
- `speak-serve`: 1 warm-up + 5 runs of `<venv>/bin/speak-serve --socket <tmp.sock>`, timing process launch to the `ready, listening on` stderr line (includes model load and warm-up synthesis), followed by `SpeakClient.stream("Hello there. This is a test.", voice="af_heart")` timing request send to first `AUDIO` frame.
- Baseline venv was never modified (`/Users/dulangaj/Code/TextToSpeak/.venv`, 1,184,620 KiB before and after).
- Note on unconstrained venv size and `speak-serve` ready time: removing constraints upgraded `mlx`/`mlx-metal` (`0.32.2 -> 0.32.5`, +44.7 MiB), `mlx-audio` (`0.5.6 -> 0.6.12`, adding `kernels` +6.4 MiB and `sentencepiece` +3.3 MiB), and `transformers` (`5.17.0 -> 5.27.1`, +5.2 MiB). `mlx-audio 0.6.12` also wraps `istftnet._affine_snake` in `@partial(mx.compile, shapeless=True)`, which adds compile time during server warm-up and trims per-request latency from 0.070 s to 0.061 s.

## Why cold start dropped

`-X importtime` on a full `speak` run showed that `spacy-curated-transformers` cost twice during startup:

1. `thinc.compat` eagerly imported `torch` on `import spacy` (~358 ms on warm cache).
2. spaCy loaded the `spacy_curated_transformers.pipeline.transformer` factory entry point, which imported `curated_transformers` and `transformers` (~758 ms on warm cache).

Removing `spacy-curated-transformers` eliminates both imports. `import spacy` fell from 0.590 s to 0.228 s, and `spacy` + `misaki.en` no longer import `torch`, `spacy_curated_transformers`, or `transformers` (guarded by `tests/test_imports.py::test_spacy_and_misaki_do_not_import_torch`).

## Packages dropped (constrained A/B diff)

`pip show torch` in the baseline venv reported `Required-by: curated-transformers, spacy-curated-transformers`. Removing `misaki[en]` and listing its other four `en` deps directly dropped exactly 7 packages:

- `torch==2.14.0` (544.8 MiB: `torch` 542.3 MiB + `torchgen` 2.5 MiB)
- `sympy==1.14.0` (28.5 MiB)
- `networkx==3.7` (8.1 MiB)
- `spacy-curated-transformers==0.3.1`
- `curated-transformers==0.1.1`
- `curated-tokenizers==0.0.10`
- `mpmath==1.3.0`

## Reference WAV verification

Kokoro's `istftnet.py` (`SineGen`) draws unseeded `mx.random.uniform` and `mx.random.normal` samples during synthesis, so two consecutive `speak` runs in the same baseline venv produce different SHA-256 hashes (identical byte lengths, max sample diff ~3,994). Even with `mx.random.seed(0)`, Metal GPU parallel reductions differ by ±1 LSB in 5 of 55,200 samples across back-to-back runs in the same process.

To isolate packaging changes from RNG and GPU reduction order, all 5 reference lines were rendered with `mx.set_default_device(mx.cpu)` and `mx.random.seed(0)` before each line, and G2P phonemes were compared directly:

| Case | Voice | Bytes | Baseline SHA-256 (seeded CPU) | Constrained A/B SHA-256 match | Diff samples (A/B) | Unconstrained G2P phoneme match |
|---|---|---:|---|---|---|---|
| `01_us_af_heart` | `af_heart` | 110,444 | `44b410c44f80b02e7c72feb9c60481964ab1a1db603fb229c6a106df7032bf70` | exact match | 0 / 55,200 | exact match |
| `02_uk_bf_emma` | `bf_emma` | 199,244 | `444d3d2a54cac6eaf28aa8dbf088e4daf52e86c59708814043e426ce0b6c3e15` | exact match | 0 / 99,600 | exact match |
| `03_es_ef_dora` | `ef_dora` | 145,244 | `31adb89c23e6dec77522ae5674a28c36f100ed0c31458f6fb21824000ff83c29` | exact match | 0 / 72,600 | exact match |
| `04_numbers_am_michael` | `am_michael` | 481,244 | `22ee201e82208985441e9593d8d59692a85c7a50670d358d2449f1ff3f2998ba` | exact match | 0 / 240,600 | exact match |
| `05_oov_bm_george` | `bm_george` | 192,044 | `b4bbed7a46c8657fbaa7fd12996b3fb0db24299de53a14c9039a5706512f7b40` | exact match | 0 / 96,000 | exact match |

- Constrained A/B (`spacy==3.8.16`, `thinc==8.3.13`, `mlx==0.32.2`, `mlx-audio==0.5.6`, minus `torch` and `curated-*`; a throwaway venv deleted after the run): 5/5 WAV files match baseline byte-for-byte by SHA-256 (0 of 564,000 samples differ).
- Fresh unconstrained (`spacy==3.8.21`, `thinc==10.0.0`, `mlx==0.32.5`, `mlx-audio==0.6.12`): 5/5 WAV byte lengths and 5/5 G2P phoneme strings match baseline identically, confirming `spacy` does not need a version pin. Seeded CPU WAV hashes differ from baseline because `mlx-audio 0.6.12` changed `istftnet.py` (`AdaINResBlock1` now uses fused `mx.fast.layer_norm` + compiled `_affine_snake`) and `mlx` upgraded to `0.32.5` (including on `03_es_ef_dora`, which bypasses spaCy entirely).

## Remaining large dependencies (possible future work)

These remain installed as hard dependencies of `mlx-audio` or `phonemizer-fork` (sizes measured in `.venv` after fresh unconstrained install):

| Package | Disk size (MiB) | Pulled in by | Used by Kokoro runtime? |
|---|---:|---|---|
| `mlx` (`mlx` + `mlx-metal`) | 250.5 | `mlx-audio` | yes |
| `scipy` | 70.2 | `mlx-audio` | no |
| `transformers` + `tokenizers` | 69.0 (58.8 + 10.1) | `mlx-audio` | no |
| `babel` | 35.0 | `phonemizer-fork` -> `segments` -> `csvw` | indirect |
| `sentencepiece` | 3.3 | `mlx-audio` (0.6.x) | no |
| `miniaudio` + `sounddevice` | 1.2 | `mlx-audio` | no |

Dropping `scipy` or `transformers` without changing install tooling would require upstream `mlx-audio` optional extras or `uv` dependency overrides, so they were left untouched.
