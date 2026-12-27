#!/bin/bash

# Hentikan skrip jika ada satu perintah yang gagal
set -e

echo "🚀 [1/4] Installing system CLI tools..."
apt-get update && apt-get install -y tmux tree libz3-dev

echo "📦 [2/4] Installing Mamba dependencies & pre-compiled wheels..."
pip install --no-deps "triton>=3.5.0" "tilelang==0.1.8" "quack-kernels>=0.3.4" "apache-tvm-ffi<=0.1.9" "monai>=1.6.2"
pip install --no-deps https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0+cu12torch2.6cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
pip install --no-deps https://github.com/state-spaces/mamba/releases/download/v2.3.2.post1/mamba_ssm-2.3.2.post1+cu12torch2.6cxx11abiTRUE-cp311-cp311-linux_x86_64.whl

echo "📚 [3/4] Installing Python dependencies & gdown..."
pip install einops huggingface_hub transformers pandas scikit-learn matplotlib seaborn gdown peft dynamic-network-architectures timm

echo "📂 [4/4] Preparing Dataset & Pretrained Weights..."
mkdir -p data
mkdir -p weights
mkdir -p weights/external

# 1. Download Dataset
if [ ! -f "data/dataset_seg_2ch_224x224_nocrop_ratio_0_5.npz" ]; then
    echo "Downloading dataset Turkey 1-Channel 224x224 Segmentation Without Crop Ratio 0.5..."
    gdown 18_zyvhT_AKGAVPjcUjhWt2_LLJmNOOja -O data/dataset_seg_2ch_224x224_nocrop_ratio_0_5.npz
else
    echo "✅ Dataset Turkey 1-Channel 224x224 Segmentation Without Crop Ratio 0.5 sudah ada, melewati proses unduh."
fi

# 2. Download Pretrained Weights: DWT-Mamba
if [ ! -f "weights/dwt_best.pth" ]; then
    echo "Downloading Classification Merged DWT Weights (weights/dwt_best.pth)..."
    gdown 1L0iEtgaLjb_huJ6HSNwsURM6WQsxn3Vw -O weights/dwt_best.pth
else
    echo "✅ Classification Merged DWT Weights (weights/dwt_best.pth) sudah ada, melewati proses unduh."
fi

# 3. Download Pretrained Weights: GL-Mamba UNet
if [ ! -f "weights/gl_best.pth" ]; then
    echo "Downloading Pretrained GL-Mamba UNet Weights (weights/gl_best.pth)..."
    gdown 1B-0uIVYejNyHsE1JUfoS1Jed-Ix6hm5P -O weights/gl_best.pth
else
    echo "✅ Pretrained GL-Mamba UNet Weights (weights/gl_best.pth) sudah ada, melewati proses unduh."
fi

# 4. Download Pretrained Weights: VMamba-Tiny (ImageNet-1K untuk baseline Swin-UMamba)
if [ ! -f "weights/external/vmamba_tiny_e292.pth" ]; then
    echo "Downloading Pretrained VMamba-Tiny Weights (weights/external/vmamba_tiny_e292.pth)..."
    python download_vmamba_weights.py --output weights/external/vmamba_tiny_e292.pth
else
    echo "✅ Pretrained VMamba-Tiny Weights (weights/external/vmamba_tiny_e292.pth) sudah ada, melewati proses unduh."
fi

echo "================================================="
echo "🎉 Setup Selesai! Environment dan Data Siap."
echo "================================================="
