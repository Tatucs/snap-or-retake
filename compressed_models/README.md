# Compressed models

This folder holds a weight-only quantization study of 4 trained models. The study measures how much the out-of-fold (OOF) RMSE gets worse when the weights are stored with fewer bits.

## Models

| Short name | Model | Source folder | fp32 file |
|---|---|---|---|
| SmallCNN | reference SmallCNN (step 0) | `models/reference` | 110.6 kB |
| ResNet18 | ResNet18, 1024 px (step 6) | `models/resnet18_1024` | 44.76 MB |
| Tiny | ConvNeXt-Tiny (step 25) | `models/convnext_tiny_avgmaxattn_llrd` | 111.34 MB |
| Nano | ConvNeXt-Nano (step 40) | `models/convnext_nano_avgmaxattn_llrd` | 59.86 MB |

## Method

- Only Conv2d and Linear weights are quantized. All other tensors stay in fp32.
- The quantization is symmetric. The scales are stored in fp32.
- The integer codes are bit-packed into a real file, so the file sizes are real.
- The evaluation loads that file and computes in fp32. The score is the pooled OOF RMSE on the 4 `group_strict` folds (`eval_ok == 1` rows).

## Variants

- `fp32`: the baseline, no quantization.
- `bf16_check`: a harness check only, with no file. It reproduces the `models/` OOF scores.
- `b1_<bits>`: per-channel quantization (one scale for each output channel), 8 / 4 / 3 / 2 bits.
- `b2_<bits>`: per-tensor quantization (one scale for each tensor), 8 / 4 bits.
- `b3_4`: `b1_4`, but the stem, the head and `attn` stay in fp32.

## Results

Pooled OOF RMSE. Lower is better. A constant prediction (the label mean) scores 0.2303.

| Variant | SmallCNN | ResNet18 | Tiny | Nano |
|---|---|---|---|---|
| `fp32` | 0.1957 | 0.1321 | 0.1118 | 0.1199 |
| `b1_8` | 0.1958 | 0.1323 | 0.1118 | 0.1200 |
| `b1_4` | 0.2338 | 0.1695 | 0.1309 | 0.1517 |
| `b1_3` | 0.2389 | 0.2585 | 0.2497 | 0.2588 |
| `b1_2` | 0.2489 | 0.5211 | 0.3043 | 0.2530 |
| `b2_8` | 0.1961 | 0.1330 | 0.1120 | 0.1198 |
| `b2_4` | 0.2312 | 0.2416 | 0.3899 | 0.2286 |
| `b3_4` | 0.1965 | 0.1475 | 0.1248 | 0.1346 |

File size:

| Variant | SmallCNN | ResNet18 | Tiny | Nano |
|---|---|---|---|---|
| `fp32` | 110.6 kB | 44.76 MB | 111.34 MB | 59.86 MB |
| `b1_8` | 38.5 kB | 11.30 MB | 28.26 MB | 15.25 MB |
| `b1_4` | 26.1 kB | 5.72 MB | 14.38 MB | 7.80 MB |

## Key findings

- **8 bits is basically "free".** With per-channel quantization, dRMSE is < 0.0003 for every model. The files are about 4× smaller.
- **4 bits is harmful.** With per-channel quantization, the cost is +0.019 to +0.038 RMSE.
- **3 and 2 bits break every model.** All scores are at or above the constant-prediction score 0.2303.
- **Per-channel is better than per-tensor at 4 bits** for the 3 large models. For SmallCNN, the two are about equal.
- **fp32 stem and head (`b3_4`)** noticeably improves the performance of the 4 bit models.
- **At about 15 MB, the smaller model wins:** Nano at 8 bits (15.25 MB, 0.1200) is better than Tiny at 4 bits (14.38 MB, 0.1309).

## Contents

- `summary.csv`: all numbers, for each model and variant (OOF RMSE, dRMSE, verdict, file size, compression ratio, share of zero codes).
- `fig_bits.png`: OOF RMSE against bits, per-channel quantization, one line for each model.
- `fig_techniques_<model>.png`: OOF RMSE against bits for the 3 techniques, one figure for each model.
- `fig_methods.png`: dRMSE of the 3 techniques at 4 bits, for each model.
- `fig_size.png`: OOF RMSE against the real file size of one fold checkpoint, for every variant with a file.
- `<model>/` subfolders: the compressed files and their evaluation outputs (not in git).

## Reproduce

All variants are the default.

```bash
docker compose run --rm dev python scripts/compress_models.py --model models/<name>   # write the compressed files
docker compose run --rm dev python scripts/compress_eval.py --model <name>            # evaluate them on the OOF folds
docker compose run --rm dev python scripts/compress_summary.py                        # write summary.csv and the figures
```

## Limitations

- The study measures file size only, not inference speed.
- Only the weights are quantized, not the activations.

## References

- R. Krishnamoorthi, "Quantizing deep convolutional networks for efficient inference: A whitepaper", arXiv:1806.08342, 2018.
- M. Nagel et al., "A White Paper on Neural Network Quantization", arXiv:2106.08295, 2021.
