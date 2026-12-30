# TrOCR Handwritten Text Recognition: Project Plan

Updated 28 Dec 2026. This plan replaces all earlier versions.

## 1. Goal

Compare a classic CRNN-CTC baseline with TrOCR on IAM handwritten text lines, and study how much of full fine-tuning's accuracy a parameter-efficient method (LoRA) keeps, on a single Colab GPU.

## 2. Experiments

| # | Model | Training | Augmentation | Purpose |
|---|---|---|---|---|
| 1 | CRNN-CTC | pretrained init (crnn.pytorch checkpoint) | no | Baseline |
| 2 | CRNN-CTC | pretrained init | yes | Baseline with the paper's augmentation |
| 3 | TrOCR-small | full fine-tuning from the stage-1 checkpoint | no | Main method |
| 4 | TrOCR-small | full fine-tuning | yes | Effect of augmentation |
| 5 | TrOCR-small | LoRA | no | Full fine-tuning vs LoRA |
| 6 | TrOCR-small | LoRA | yes | Full fine-tuning vs LoRA |
| 7 | TrOCR-base | LoRA | yes | Larger model on one GPU |

Optional extra for the CRNN: the same two runs with random initialization (`INIT = 'scratch'`). Label every row clearly as "pretrained init" or "from scratch".

## 3. Comparisons in the final presentation

- **Error analysis on the best trained model.** CER by line length and by character position, split into substitutions, deletions and insertions, plus examples of typical failures.
- **Full fine-tuning vs LoRA, small model:** runs 3 and 4 against runs 5 and 6, all trained by us.
- **Full fine-tuning vs LoRA, base model:** run 7 against the paper's published TrOCR-base full fine-tuning (CER 3.42 on IAM).
- **Baseline vs TrOCR:** runs 1 and 2 against runs 3 and 4.

## 4. Metrics and reporting rules

- **CER:** total character edits divided by total reference characters, case-sensitive, spaces and punctuation included.
- **WER:** the same at word level.
- **Inference speed:** sentences per second over the whole test set at batch size 1. Report the GPU used.
- **For LoRA runs, also report:** trainable parameters (%), peak GPU memory and training time per epoch.
- **Always state the decoding method** next to a number: greedy for the CRNN, beam size for TrOCR (the paper uses beam 10).
- Pick the best epoch on validation CER. Evaluate the test set once, at the end.
- Save per-line test predictions for every run (truth, prediction, per-line CER). The error analysis uses them.

## 5. Setup decisions

- **Data:** Hugging Face IAM line dataset, already split: train 6,482, validation 976, test 2,915 lines. The paper's Aachen split is 6,161 / 966 / 2,915, so the test set has the same size but train and validation differ slightly.
- **TrOCR starting point:** the stage-1 pretrained checkpoint, not the checkpoints the authors fine-tuned on IAM. The repo's default input handling is a plain resize to 384×384, which distorts the aspect ratio.
- **LoRA:** Hugging Face PEFT on the attention projections (encoder `query`/`value`, decoder `q_proj`/`v_proj`). Print the module names to confirm. Try at least two ranks before concluding anything. Merge the adapter before measuring speed.
- **Augmentation:** the repo's `data_aug.py` IAM recipe (`lib/data_aug.py`): one of seven options with equal probability: rotation (±10°, canvas grows), Gaussian blur (3×3), dilation (MaxFilter 3), erosion (MinFilter 3), downscale (to 128×128, nearest), underline, original. The same `PaperAugment` for CRNN and TrOCR, before each model's own resize. The CRNN resizes to the width of the original line so augmentation does not change the number of CTC steps.
- **CRNN:** alphabet built from the train labels only, case-sensitive, with space and punctuation. Images keep their aspect ratio at height 32. Training uses AdamW, one-cycle schedule, gradient clipping, 40 epochs, learning rate 3e-4 (pretrained) or 1e-3 (scratch).
- **Out of scope:** ResizePad, YOLO text detection, DTrOCR and TrOCR-large.

## 6. Caveats to state in the presentation

1. **The base comparison is not like for like.** The paper's 3.42 comes from its own split and from a model that also had a second pretraining stage on synthetic handwriting. Our run starts from stage-1 only and uses LoRA. Part of any gap comes from this setup, not only from LoRA.
2. **No CRNN-on-IAM result exists in the paper.** The paper runs its CRNN baseline only on SROIE. Our CRNN rows are our own results.
3. **The CRNN and TrOCR see the augmented image at different sizes.** The augmentation is the same, but downscale and rotation can affect a 32-pixel-high CRNN input differently from a 384×384 TrOCR input.
4. **Training is much shorter than in the paper, and the GPU is smaller.** Expect CERs above the paper's 4.22 (small) and 3.42 (base). Report your own numbers honestly.
5. **Speed numbers are hardware-dependent.** The paper's sentences/s (small 8.37, base 4.60) were measured on its own hardware, so don't compare them directly with yours.

## 7. Suggested order

| When | Work |
|---|---|
| Before Meeting 2 (7 Jan) | Run the CRNN overfit test, then runs 1 and 3, so you have a baseline and a first TrOCR CER with sample predictions |
| After Meeting 2 | Runs 2 and 4, then 5 and 6, then 7 (the heaviest) |
| Last week | Error analysis on the best model, comparison tables, demo, rehearsal |
| 21 Jan | Meeting 3: final presentation and live demo |

If time gets short, drop run 7 or run 2 first, and keep the full-vs-LoRA comparison on the small model.

## 8. Code status

- `lib/` and `notebooks/` (`CRNN_IAM.ipynb`, `CRNN_IAM_augmented.ipynb`) are written for runs 1 and 2. They have not been run on real IAM.
- The TrOCR full fine-tuning and LoRA notebooks (runs 3–7) are not written yet.

## 9. Open items

- Download the crnn.pytorch checkpoint into `pretrained/`.
- Confirm that runs 5 and 6 mean LoRA with and without augmentation.
- Run the CRNN overfit test on real IAM and check the architecture-check cell prints `True`.
- Confirm that the stage-1 checkpoints for TrOCR-small and TrOCR-base exist on Hugging Face.
