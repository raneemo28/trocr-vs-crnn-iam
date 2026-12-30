# CRNN baseline on IAM (TrOCR project)

CRNN-CTC baseline for handwritten text recognition on the IAM line dataset, built as the baseline step of a TrOCR comparison project (see `PROJECT_PLAN.md`).

Based on the TrOCR paper (Li et al., "TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models", 2021).

## Layout
- `data/` : `iam-line-train.arrow`, `iam-line-validation.arrow`, `iam-line-test.arrow`
- `pretrained/` : `crnn.pth` (crnn.pytorch checkpoint)
- `notebooks/` : `CRNN_IAM.ipynb` (run 1, no augmentation), `CRNN_IAM_augmented.ipynb` (run 2, with augmentation)
- `lib/` : data, model, training, metrics, `data_aug.py` (IAM augmentation), plus augmentation utilities
- `eda/`, `docs/`, `PROJECT_PLAN.md`

## Checkpoint
Download from the crnn.pytorch README links and place as `pretrained/crnn.pth`:
- https://www.dropbox.com/s/dboqjk20qjkpta3/crnn.pth?dl=0
- https://pan.baidu.com/s/1pLbeCND

## Run
`pip install -r requirements.txt`, then run a notebook from inside `notebooks/`, top to bottom.

Scene-text augmentation demo (optional, from the project root): `pip install -r requirements-augmentation.txt`, then `python -m lib.augmentation.test` (also needs ImageMagick).

## Outputs
- `checkpoints/crnn_pretrained_noaug.pt`, `crnn_pretrained_aug.pt` — best model states
- `results/` — test predictions CSV and results JSON per run

## Sources
`lib/augmentation/` and `lib/data_aug.py` come from https://github.com/microsoft/unilm (trocr).
The CRNN layer layout follows https://github.com/meijieru/crnn.pytorch.
