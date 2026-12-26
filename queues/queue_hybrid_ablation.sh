#!/bin/bash
set -e

echo "=========================================================="
echo "🚀 Memulai Antrean Eksperimen Ablasi Hybrid Dual-Branch PEFT"
echo "$(date)"
echo "=========================================================="

echo ""
echo "▶️ [1/2] Menjalankan: Hybrid DWT (From Scratch) + GL-Mamba UNet (PEFT)"

python train.py --ablation_preset dwt_fs_gl_peft --experiment_code hybrid-dwt-fs-gl-peft

echo "✅ [1/2] Selesai: $(date)"
sleep 10

echo ""
echo "▶️ [2/2] Menjalankan: Hybrid DWT (PEFT) + GL-Mamba UNet (PEFT)"

python train.py --ablation_preset full_peft --experiment_code hybrid-full-peft

echo "✅ [2/2] Selesai: $(date)"

echo ""
echo "=========================================================="
echo "🎉 Semua antrean eksperimen selesai: $(date)"
echo "=========================================================="
