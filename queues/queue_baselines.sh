#!/bin/bash
set -e

echo "=========================================================="
echo "🚀 Memulai Antrean Eksperimen Ablasi Baseline (UNet & Swin-UMamba)"
echo "$(date)"
echo "=========================================================="

# Preflight check: dataset, bobot VMamba-Tiny, dan sisa disk
NPZ_PATH="data/dataset_seg_2ch_224x224_nocrop_ratio_0_5.npz"
VMAMBA_CKPT="weights/external/vmamba_tiny_e292.pth"

if [ ! -f "$NPZ_PATH" ]; then
    echo "❌ Dataset tidak ditemukan: $NPZ_PATH"
    exit 1
fi

if [ ! -f "$VMAMBA_CKPT" ]; then
    echo "❌ Bobot pretrained VMamba-Tiny tidak ditemukan: $VMAMBA_CKPT"
    echo "   Jalankan dulu: python download_vmamba_weights.py --output $VMAMBA_CKPT"
    exit 1
fi

echo "💾 Sisa ruang disk workspace:"
df -h .
echo ""

echo "▶️ [1/2] Menjalankan: Standard UNet (PlainConvUNet - From Scratch)"

python train.py \
    --ablation_preset unet_fs \
    --experiment_code unet-fs \
    --max_epochs 150 \
    --warmup_epochs 15 \
    --no-is_piecewise \
    --min_lesion_pixels 10

echo "✅ [1/2] Selesai: $(date)"
sleep 10

echo ""
echo "▶️ [2/2] Menjalankan: Swin-UMamba (non-dagger - ImageNet-1K VMamba-Tiny, Full FT)"

python train.py \
    --ablation_preset swin_umamba \
    --experiment_code swin-umamba \
    --max_epochs 150 \
    --warmup_epochs 15 \
    --no-is_piecewise \
    --min_lesion_pixels 10

echo "✅ [2/2] Selesai: $(date)"

echo ""
echo "=========================================================="
echo "🎉 Semua antrean eksperimen baseline selesai: $(date)"
echo "=========================================================="
