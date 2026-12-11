# Snap or Retake: Document Photo Usability

My solution for the Kaggle competition of BME VITMMA19 Deep Learning, 2026. A
model predicts `usability = 1 − clip(CER, 0, 1)` from one phone photo of a
document. The metric is RMSE.

The repository started from the course's reference solution. The chain of
changes from the reference to the submissions, with the fold scores and the
config of each step, is in [`EXPERIMENTS.md`](EXPERIMENTS.md).

## Result

| | out-of-fold RMSE (4 `group_strict` folds) | public RMSE |
|---|---|---|
| reference solution (step 0) | 0.1958 | 0.216 |
| **submission 1:** step 39 | **0.1094** | 0.12358 |
| submission 2: step 49 | 0.1098 | 0.12430 |

Both submissions are equal-weight ensembles of 4 models. Each model contributes
its 4 fold checkpoints, so one submission averages 16 checkpoints.

- **Step 39:** ConvNeXt-Tiny (ImageNet weights), avg + max + attention
  pooling, layer-wise lr decay, trained with pseudo-labelled test photos.
  Members: steps 33, 34, 37 and 38 (1024 px, 1024 px, 1536 × 1184 px,
  2048 × 1568 px).
- **Step 49:** the same models without pseudo-labels. Members: steps 25, 42 and
  43 (ConvNeXt-Tiny at 1024, 1536 and 2048 px) and 46 (ConvNeXt-Small at
  1024 px).

## Setup

Everything runs in Docker, from the repo root:

```bash
cp .env.example .env          # on a GPU machine, uncomment the COMPOSE_FILE line
docker compose build
```

Put the competition data into `data/raw/`: `train.csv`, `train/`, `test/` and
`sample_submission.csv`. Then make the resized 1024 px copies:

```bash
docker compose run --rm dev python -m src.prepare
```

## Checkpoints

The link of the folder containing both checkpoint zips is the following: [`Drive Folder`](https://drive.google.com/drive/folders/1jlXqSgoWxTa9bfwArXq7GTBYdGY6dXJS?usp=sharing)

The direct links to the checkpoint zips can be found at the end of EXPERIMENTS.md. Also clicking the .zip names in the following table directs you to the files.

| file | contents | size (bytes) | SHA-256 |
|---|---|---|---|
| [`submission1_step39.zip`](https://drive.google.com/file/d/1RmmtD7UHQZwVPF_mJq93wePwuT5UVof9/view?usp=sharing) | 16 checkpoints of step 39 | 1781670374 | `e1382f1f1a590e74ae83cb0b90f4777885fb0840ec35db14cd366a2836a31928` |
| [`submission2_step49.zip`](https://drive.google.com/file/d/161CIaPK4dOp2VumA3cGf1ICo85IF84fN/view?usp=sharing) | 16 checkpoints of step 49 | 2128067142 | `75d7d1666f23cf5f9a7a7ab086207fc8f45def1b9ed9ce389d71f945ecb3189e` |

Download the zips into the repo root, check them and unpack them there. The
checkpoints go to `models/<run>/`:

```bash
sha256sum submission1_step39.zip submission2_step49.zip
python -m zipfile -e submission1_step39.zip .
python -m zipfile -e submission2_step49.zip .
```

`scripts/pack_checkpoints.py` made the zips from the trained `models/` folders.

## Make the submissions

```bash
# submission 1 (step 39)
docker compose run --rm dev bash -c 'python -m src.predict \
  models/convnext_tiny_avgmaxattn_pseudoens/*_fold?_*.pt \
  models/convnext_tiny_avgmaxattn_pseudoens_w05/*_fold?_*.pt \
  models/convnext_tiny_avgmaxattn_pseudoens_w05_1536/*_fold?_*.pt \
  models/convnext_tiny_avgmaxattn_pseudoens_w05_2048/*_fold?_*.pt \
  --batch-size 4 --out submissions/ens_33_34_37_38.csv'

# submission 2 (step 49)
docker compose run --rm dev bash -c 'python -m src.predict \
  models/convnext_tiny_avgmaxattn_llrd/*_fold?_*.pt \
  models/convnext_tiny_avgmaxattn_llrd_sq1536/*_fold?_*.pt \
  models/convnext_tiny_avgmaxattn_llrd_sq2048/*_fold?_*.pt \
  models/convnext_small_avgmaxattn_llrd/*_fold?_*.pt \
  --batch-size 4 --out submissions/ens_25_42_43_46.csv'

docker compose run --rm dev python scripts/check_submission.py submissions/ens_33_34_37_38.csv
docker compose run --rm dev python scripts/check_submission.py submissions/ens_25_42_43_46.csv
```

The batch size changes only memory use, not the predictions.

## Commits

Each model was trained, and each submission was made, at the code state of the
`exp(...)` commit that logs its step in `EXPERIMENTS.md`. These commits change
only `EXPERIMENTS.md`.

| step | model (`models/` folder) | commit |
|---|---|---|
| 25 | `convnext_tiny_avgmaxattn_llrd` | `6e64755` exp(25-29) |
| 33 | `convnext_tiny_avgmaxattn_pseudoens` | `9c495e8` exp(30-34) |
| 34 | `convnext_tiny_avgmaxattn_pseudoens_w05` | `9c495e8` exp(30-34) |
| 37 | `convnext_tiny_avgmaxattn_pseudoens_w05_1536` | `7bf07b5` exp(35-39) |
| 38 | `convnext_tiny_avgmaxattn_pseudoens_w05_2048` | `7bf07b5` exp(35-39) |
| 42 | `convnext_tiny_avgmaxattn_llrd_sq1536` | `7e670ca` exp(40-44) |
| 43 | `convnext_tiny_avgmaxattn_llrd_sq2048` | `7e670ca` exp(40-44) |
| 46 | `convnext_small_avgmaxattn_llrd` | `784fad3` exp(45-48) |

| submission | file | commit |
|---|---|---|
| 1 (step 39) | `submissions/ens_33_34_37_38.csv` | `7bf07b5` exp(35-39) |
| 2 (step 49) | `submissions/ens_25_42_43_46.csv` | `6b2bc94` exp(49) |

## Train again

`EXPERIMENTS.md` names the config of each step. Train its 4 folds and compute
the out-of-fold RMSE (`X` is the config name):

```bash
docker compose run --rm dev bash -c 'for k in 0 1 2 3; do python -m src.train --fold $k --config configs/X.yaml --out models/X; done'
docker compose run --rm dev python scripts/oof.py models/X
```

If the GPU runs out of memory, add `--micro-batch N` to `src.train` (N must
divide 32). For the ConvNeXt configs this changes only memory use and speed.

The step 39 members (steps 33, 34, 37, 38) also train on pseudo-labelled test
photos. The labels used are in the `pseudo/` folder of the
[`Drive Folder`](https://drive.google.com/drive/folders/1jlXqSgoWxTa9bfwArXq7GTBYdGY6dXJS?usp=sharing).
Download it and put it into `data/work/`, so that the files are in
`data/work/pseudo/ens22_23_24/`.

To make the labels yourself instead (a new GPU run can give slightly different
labels):

1. Train the teachers, steps 22, 23 and 24 (`convnext_tiny_headlr_avgmaxattn`,
   `convnext_tiny_headlr_llrd`, `convnext_tiny_headlr_in22k`), with the loop
   above.
2. Write the labels to `data/work/pseudo/ens22_23_24/`:

   ```bash
   docker compose run --rm dev python scripts/pseudo_label.py --config configs/convnext_tiny_avgmaxattn_pseudoens.yaml
   ```

All 4 members use this one labels folder.

## References

Pretrained weights (ImageNet initialisation, fine-tuned on the training set):

- ConvNeXt-Tiny, torchvision `ConvNeXt_Tiny_Weights.IMAGENET1K_V1`: all
  ConvNeXt-Tiny members of both submissions, and teachers 22 and 23.
  [torchvision docs](https://pytorch.org/vision/stable/models/generated/torchvision.models.convnext_tiny.html)
- ConvNeXt-Small, torchvision `ConvNeXt_Small_Weights.IMAGENET1K_V1`: step 46,
  a member of submission 2.
  [torchvision docs](https://pytorch.org/vision/stable/models/generated/torchvision.models.convnext_small.html)
- ConvNeXt-Tiny ImageNet-22k, timm `convnext_tiny.fb_in22k_ft_in1k`: teacher 24,
  used only to make the pseudo-labels of submission 1.
  [Hugging Face](https://huggingface.co/timm/convnext_tiny.fb_in22k_ft_in1k)
- ResNet-18, torchvision `ResNet18_Weights.IMAGENET1K_V1`: earlier steps only,
  not in the selected submissions.
  [torchvision docs](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
- ConvNeXt V2-Tiny, timm `convnextv2_tiny.fcmae_ft_in22k_in1k`: earlier steps
  only, not in the selected submissions.
  [Hugging Face](https://huggingface.co/timm/convnextv2_tiny.fcmae_ft_in22k_in1k)
- ConvNeXt-Nano, timm `convnext_nano.in12k_ft_in1k`: earlier steps only, not in
  the selected submissions.
  [Hugging Face](https://huggingface.co/timm/convnext_nano.in12k_ft_in1k)

The model definitions come from the torchvision and timm libraries.
