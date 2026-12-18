# BUSI + BUS-BRA merged training with U-Net++ -> KMPUNet distillation (Kaggle)

## 0. Copy these into your repo (keep the folder layout) and push to GitHub
    KM_Unet/src/dataset.py                      (replaces the old one: skips images with no mask)
    KM_Unet/scripts/prepare_merged_data.py      (builds the merge from the raw BUSI + BUS-BRA downloads)
    KM_Unet/scripts/prepare_from_merged.py      (converts an ALREADY-merged folder, e.g. your Kaggle dataset)
    KM_Unet/kd_common.py  train_teacher.py  distill_student.py

## 1. Kaggle notebook (GPU on). Add BOTH datasets with "+ Add Input" first.
    !git clone https://github.com/<you>/Breast-Cancer-App.git
    %cd Breast-Cancer-App/KM_Unet
    !pip install -q segmentation-models-pytorch
    !find /kaggle/input -maxdepth 3 -type d          # note the BUSI and BUS-BRA folder paths

## 2a. If you already uploaded a merged folder to Kaggle (images/ + masks/, raw names):
    !python scripts/prepare_from_merged.py --root /kaggle/input/<slug>/merged --out data/busi_busbra
    # (the Kaggle notebook does this for you)

## 2b. Or merge from the raw downloads -> data/busi_busbra
    !python scripts/prepare_merged_data.py --busi_root /kaggle/input/<busi> --busbra_root /kaggle/input/<busbra> --out data/busi_busbra
    # add --skip_empty to also drop images with a blank mask (BUSI "normal"); read the printed summary

## 3. Teacher, baseline student, distilled student
    !python train_teacher.py --dataset busi_busbra --data_dir data --epochs 100 --amp
    !python distill_student.py --dataset busi_busbra --lam_start 0 --name student_baseline --epochs 300
    !python distill_student.py --dataset busi_busbra --teacher_ckpt outputs/teacher_unetpp_resnet34/teacher_best.pth \
        --name student_kd --epochs 300 --kd_epochs 100 --lam_start 1.0 --T 3
    # (use the same --skip_empty_masks flag on all three if you used --skip_empty in step 2)

The training scripts read data/busi_busbra/splits.csv automatically. Checkpoints go in outputs/ (copy them out of
/kaggle/working before the session ends).
