# Reproduction Notes — `SwingJungle/VIP` Fork

> **Attribution.** This is a personal fork of the official [MiSsU-HH/VIP](https://github.com/MiSsU-HH/VIP) repository. The paper, method, original code, prompts, and original README belong to the VIP authors. The reproduction notes, evaluation observations, and code fixes below are my own work as a learner reproducing the released inference pipeline.

## Scope

I reproduced and evaluated the **released final inference path** of *VIP: Visual-guided Prompt Evolution for Efficient Dense Vision-Language Inference* (ICML 2026) on a frozen DINOv3 ViT-L/16 + dino.txt vision-language backbone.

- **Included:** checkpoint loading, released final prompts, preprocessing, sliding-window inference, dataset preparation, mIoU/aAcc/mAcc evaluation, and release-engineering debugging across 12 benchmark configurations.
- **Not included:** training VIP or regenerating its alias pool. The upstream repository provides the final prompts and inference code but does not include the LLM candidate-generation, VG/SC alias-selection, random-walk, or template-evolution pipeline used for the paper's method and Table 3. The numbers below are **reproduction records**, not new official results.

## My Code Changes

Relative to upstream `8f4afc8`, this fork is ahead by four commits touching six files.

| Area | Change |
|---|---|
| DINOv3 backbone loading | Replaced the empty `dinol_16` path with the `DINOV3_VITL16_CKPT` environment variable. |
| dino.txt head/text loading | Replaced the empty `local_path` with `DINOTXT_CKPT` and added the missing `os` import. |
| BPE tokenizer | Made the BPE vocabulary overridable through `DINOTXT_BPE` instead of an empty path. |
| Model initialization | Changed `dinosegmentor.py` to call `dinov3_vitl16_dinotxt_tet1280d20h24l(pretrained=True)`; passing the empty `ckpt_path` string as the Boolean argument had selected random initialization. |
| Environment pin | Changed `opencv-python` from `4.12.0.88` to `4.11.0.86` in `requirements.txt`. |
| Evaluation entry point | Updated `eval_seg.py` with `--data-root`, `--ann-file`, and `--workdir` compatibility; replaced direct field access on dataset configs with `.get(..., None)` so datasets without an `ann_file` field can start normally. |

These are deliberately small, local reproduction fixes. They do not change the published VIP algorithm or final prompt lists.

## Running the Fork

The released code still requires the DINOv3 backbone, dino.txt vision-head/text-encoder checkpoint, and BPE vocabulary. Set paths to your own copies:

```bash
export DINOV3_VITL16_CKPT=/path/to/weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
export DINOTXT_CKPT=/path/to/weights/dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth
export DINOTXT_BPE=/path/to/weights/bpe_simple_vocab_16e6.txt.gz
```

Example single-GPU VOC20 evaluation after preparing the dataset:

```bash
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$PWD
python eval_seg.py --config configs/cfg_voc20.py \
  --data-root /path/to/VOCdevkit/VOC2012 \
  --work-dir /path/to/work_logs/voc20
```

The upstream README refers to `eval.py` in its example, but the actual entry point is `eval_seg.py`. Some data-preparation utilities mentioned by upstream, such as `datasets/cvt_coco_object.py`, are also absent from the original repository; they are not added to this fork yet.

## Reproduction Results

Environment used for the runs: Python 3.9.10, PyTorch 2.0.0+cu117, torchvision 0.15.1+cu117, mmcv 2.0.1, mmengine 0.8.4, mmsegmentation 1.2.2, numpy 1.26.0, and opencv-python 4.11.0.86.

| Dataset | This reproduction (mIoU) | Paper (mIoU) | Difference |
|---|---:|---:|---:|
| VOC20 | 92.46 | 92.5 | -0.04 |
| VOC21 | 73.24 | 73.2 | +0.04 |
| Pascal Context60 | 42.53 | 41.2 | +1.33 |
| Pascal Context59 | 45.75 | 46.5 | -0.75 |
| Cityscapes | 55.71 | 55.7 | +0.01 |
| ADE20K | 29.10 | 29.1 | 0.00 |
| COCO-Stuff | 33.24 | 33.3 | -0.06 |
| COCO-Object | 47.34 | 47.4 | -0.06 |
| VDD | 54.35 | 54.3 | +0.05 |
| Potsdam | 49.81 | 49.8 | +0.01 |
| Vaihingen | 46.99 | 47.0 | -0.01 |
| iSAID (after label fix) | 26.11 | 26.1 | +0.01 |

**Summary.** All twelve benchmark configurations are complete and have valid results. Eight natural-scene datasets average **52.42 mIoU** versus **52.4** in the paper. Ten of the twelve datasets are within **±0.06 mIoU**. The two Pascal Context results differ more (+1.33 and -0.75); I record them as approximate reproductions and have not established the exact cause. The mean absolute difference across all twelve datasets is about **0.197 mIoU**. The four remote-sensing datasets average **44.315 (about 44.32)** versus **44.3** in the paper.

### iSAID Label-Corruption Case and Corrected Result

The first iSAID run exited with code 0, but its mIoU was only 5.50 and 14 foreground classes had no valid ground-truth statistics. A full scan showed that all 11,644 converted masks contained only pixel values `0` and `1`, whereas the original semantic masks map to the full label range.

Root cause: the upstream SegEarth-OV iSAID converter saved palette-less Pillow `P`-mode PNGs. With the installed Pillow 11 behavior, non-zero class indices were collapsed to `1` on save/read-back. This is silent label corruption, not a model-quality result.

I rebuilt the annotations from the original 458 iSAID semantic masks, matching the existing image crops, and saved them as single-channel `L`-mode PNGs. Local full-data verification produced 11,644 unique files containing class IDs `0–15` and ignore `255`, with filenames exactly matching the existing image patches.

**Corrected result (2027-01-01).** I reran iSAID alone with the rebuilt annotations, completing all **11,644 / 11,644** evaluation patches. The corrected mIoU is **26.11** (paper: **26.1**), with aAcc **86.65** and mAcc **58.52**. All 16 classes have normal statistics after the fix. The initial 5.50 result is therefore invalid and excluded from the final summary; the corrected 26.11 result is the one included in the table above.

## Engineering Notes

Findings that mattered during reproduction:

- **Dependency compatibility.** This legacy stack required a full official MMCV wheel (the pure-Python `mmcv-lite` lacks `mmcv._ext`), `numpy==1.26.0`, `setuptools<81`, `yapf==0.40.1` for MMEngine 0.8.4, and an explicit `LD_LIBRARY_PATH` fix in WSL for CUDA libraries. Non-interactive shells must load `conda.sh` before activation.
- **Pascal Context split.** VOC2010 `ImageSets/Segmentation/val.txt` contains 964 images and is not the Pascal Context validation split. The intended `ImageSets/Main/val.txt` contains **5,105** images. Labels also had to be converted from the official `.mat` annotations.
- **Cityscapes label space.** The config expects `*_gtFine_labelTrainIds.png`. The standard helper requires polygon JSON files that were not present in the reduced val-only download, so I generated TrainIds directly from `labelIds` using the official label mapping. All 500 val pairs were checked.
- **COCO label spaces.** COCO-Stuff requires remapped `*_labelTrainIds.png` labels, not merely renamed raw masks. COCO-Object additionally requires `*_instanceTrainIds.png`; the converter named by upstream was missing. I generated and validated both label sets; COCO-Object's predicate mapping was checked pixel-by-pixel against the official mapping on the available validation masks.
- **iSAID silent corruption.** Process exit code 0 and non-zero aAcc were not sufficient validation. I checked class-level statistics, full label-ID coverage, and exact image/annotation filename alignment before treating labels as usable.

## Current Artifact Status

This fork currently contains the upstream inference implementation, my minimal code fixes above, and these reproduction notes. Full dataset-conversion utilities, batch-evaluation scripts, and raw experiment logs are **not** included here; they require cleanup and removal of machine-specific paths before public release.
