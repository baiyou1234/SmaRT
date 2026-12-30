# SmaRT

**Style-Modulated Robust Test-Time Adaptation for Source-Free Cross-Domain Brain Tumor Segmentation**

SmaRT adapts a 3D U-Net to a cohort of four-channel brain MRI volumes. A momentum teacher guides the student during adaptation. At inference, SmaRT aligns predictions from two normalization settings, combines them using a style vector, and refines the boundary between non-enhancing core and edema.

## Setup

Use the `m36` branch and run the commands from the repository root. Install PyTorch for your CUDA environment, then install the remaining dependencies.

```bash
python -m pip install -r requirements.txt
python -m smart --help
```

The examples use a GPU. Pass `--device cpu` to run a model command on the CPU. Each command writes to a new output path.

## Prepare the data

Use one folder per case. The folder name is the case ID. For example, a volume named `case01` has the following layout.

```text
data/target/
└── case01/
    ├── case01-t1c.nii.gz
    ├── case01-t1n.nii.gz
    ├── case01-t2w.nii.gz
    ├── case01-t2f.nii.gz
    └── case01-seg.nii.gz
```

Image preprocessing reads T1c, T1n, T2w and T2f in that order. Each spatial axis is symmetrically padded to at least 218 voxels. The images are resampled to 128 × 128 × 128 with trilinear interpolation and normalized over nonzero voxels. Each output is a float32 NumPy array of shape `[4, 128, 128, 128]`.

```bash
python -m smart prepare --root data/target --out runs/target/images
```

The annotation file is used only by `prepare --labels`. Labels use nearest-neighbor interpolation. The internal class order is background (0), non-enhancing core (1), edema (2) and enhancing tumor (3). Use `--label-map` to give one output class per raw label, starting at zero. For example, when raw classes 1–4 denote enhancing tumor, non-enhancing tumor, cystic component and edema respectively, use `--label-map 0 3 1 1 2`.

## Source model

Start with a four-channel source checkpoint compatible with [UNet3d](smart/source.py), or train one on labeled source volumes. The following example uses a directory containing the source training split. The source trainer minimizes weighted cross-entropy and multiclass Dice loss.

```bash
python -m smart prepare --root data/source --out runs/source/images
python -m smart prepare --root data/source --labels --out runs/source/labels
python -m smart pretrain --images runs/source/images --labels runs/source/labels \
    --epochs 120 --batch-size 4 --lr 0.001 --out runs/source/unet3d_best.pth
```

## Adapt and predict

Run each target cohort independently from the same source checkpoint. In the examples, `runs/target` denotes the working directory for one cohort.

```bash
python -m smart adapt --source runs/source/unet3d_best.pth --images runs/target/images \
    --out runs/target/student.pt
python -m smart calibrate --student runs/target/student.pt --images runs/target/images \
    --out runs/target/calibration.json
python -m smart predict --student runs/target/student.pt --calibration runs/target/calibration.json \
    --images runs/target/images --out runs/target/predictions
```

1. **Adaptation.** The student processes five augmented views of one volume per step. AdamW updates the trainable layers and the augmentation policy. The teacher uses a momentum of 0.95. The command saves the student after the final pass. The default is five passes with seed 42. [Training settings](smart/training.py) include the parameter groups, per-class update rates and loss coefficients.
2. **Calibration.** The frozen full student generates pseudo-labels through the [fixed teacher readout](smart/teacher.py). The calibrator fits a weighted logistic model to 36 features per voxel and stores its coefficients with a reference bank of style vectors. By default, the first third of the cohort in [deterministic hash order](smart/data.py) is used for calibration, giving 20 of 60 SSA volumes and 33 of 99 PED volumes. Pass `--cases calibration.txt` to specify the calibration subset explicitly.
3. **Prediction.** The frozen model uses the original volume and seven flips under each normalization setting. The 16 outputs are aligned before fusion. Predictions are uint8 class masks in the 128³ model grid, saved as `<case>.npy`. The calibration file is matched to the student by its SHA-256 digest.

The source-only baseline uses the same preprocessed volumes.

```bash
python -m smart predict --source runs/source/unet3d_best.pth --images runs/target/images \
    --out runs/target/notta
```

## Evaluate

```bash
python -m smart prepare --root data/target --labels --out runs/target/labels
python -m smart evaluate --predictions runs/target/predictions --labels runs/target/labels \
    --out runs/target/scores
```

Evaluation pairs predictions and references by case ID. Use `--cases` with a text file containing one case ID per line to select a subset. The output includes per-case measurements in `cases.csv` and means, valid counts, complete misses and empty-mask counts in `summary.csv`.

| Region | Classes |
| --- | --- |
| Enhancing tumor (ET) | 3 |
| Tumor core (TC) | 1, 3 |
| Whole tumor (WT) | 1, 2, 3 |

[Metrics](smart/metrics.py) are computed per volume and averaged by region. Dice and IoU equal one for two empty masks. Sensitivity is TP / (TP + FN) for nonempty references, including zero for complete misses. HD95 uses the 95th percentile of pooled bidirectional distances between six-neighbor surfaces in grid voxels. Both surfaces must be nonempty.

## Ablations

Use the same source checkpoint, case order, calibration subset and full teacher for all runs. The following Bash loop uses the full student from the preceding example.

```bash
for arm in noCsH noIH noCnH noAug noStyle; do
    out="runs/target/$arm"
    python -m smart adapt --arm "$arm" --source runs/source/unet3d_best.pth \
        --images runs/target/images --out "$out/student.pt"
    python -m smart calibrate --arm "$arm" --student "$out/student.pt" \
        --teacher runs/target/student.pt --images runs/target/images --out "$out/calibration.json"
    python -m smart predict --arm "$arm" --student "$out/student.pt" \
        --calibration "$out/calibration.json" --images runs/target/images --out "$out/predictions"
    python -m smart evaluate --predictions "$out/predictions" --labels runs/target/labels \
        --out "$out/scores"
done
```

| Arm | Change from the full model |
| --- | --- |
| `noCsH` | Remove consistency supervision and freeze the source classifier. |
| `noIH` | Remove integrity supervision and its inference correction. |
| `noCnH` | Remove connectivity supervision and its inference correction. |
| `noAug` | Adapt on the original volume at each step. |
| `noStyle` | Freeze the style encoder and identity projections, and use the single fusion estimate. |

## Tests

```bash
python -m unittest discover -s tests -v
```
