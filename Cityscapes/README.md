# Cityscapes Experiments

This part of the repository handles video semantic segmentation experiments. Most of the code here is from the [original DEQ repo](https://github.com/locuslab/deq). For additional background on MDEQ, see the original DEQ repository.

## Installation

Run all commands below from `Cityscapes/MDEQ-Vision/`.

```shell
cd Cityscapes/MDEQ-Vision
pip install -r requirements.txt
```

## Dataset

The Cityscapes dataset is usually used with single-image training. For video evaluation, we use the sequence split `leftImg8bit_sequence_trainvaltest.zip`. You can download the dataset with [CityscapesScripts](https://github.com/mcordts/cityscapesScripts).

For streaming evaluation, we provide dataset lists in `data/list/cityscapes/` (for example, `val_sequence_5_frame.lst`).

## Usage

1. Download the pretrained MDEQ segmentation model from [here](https://drive.google.com/file/d/1Gu7pJLGvXBbU_sPxNfjiaROJwEwak2Z8/view) and place it at the path set in `TEST.MODEL_FILE` inside each config. The `baseline/` and `IL-StreamDEQ/` configs use this model. The `UR-StreamDEQ/` streaming configs need UR- or SUR-trained weights: their `TEST.MODEL_FILE` is `output/cityscapes/seg_mdeq_XL_unroll_20/best.pth`, the output of the UR training config; point it at your SUR checkpoint to evaluate SUR-StreamDEQ. UR and SUR training start from the ImageNet pretrained MDEQ model of the original MDEQ repository (`MODEL.PRETRAINED`).

2. Configs live under `experiments/cityscapes/` and are organized model-wise into `baseline/`, `IL-StreamDEQ/`, and `UR-StreamDEQ/`. UR- and SUR-StreamDEQ share the `UR-StreamDEQ/` folder since their streaming inference is identical; SUR training configs carry a `_stoch` suffix (for example, `seg_mdeq_XL_unroll_20_stoch.yaml`).

Run IL-StreamDEQ on streaming videos:

```shell
python tools/seg_test.py --cfg experiments/cityscapes/IL-StreamDEQ/seg_mdeq_XL_[NUM_FRAMES]f_[NUM_ITERS]i.yaml
```

Here `[NUM_FRAMES]` is the temporal lookback (matched by `DATASET.TEST_SET`, e.g. `val_sequence_5_frame.lst`) and `[NUM_ITERS]` is the number of solver iterations per frame. Baseline configs use the `sf` (single-frame) naming. UR-StreamDEQ streaming configs are named `seg_mdeq_XL_unroll_[NUM_FRAMES]f_[NUM_ITERS]i.yaml`; there `[NUM_ITERS]` is the number of unroll steps per frame (`DEQ.F_THRES`).

See `scripts/` for additional training and streaming evaluation examples.
