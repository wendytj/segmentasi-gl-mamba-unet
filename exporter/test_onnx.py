import os
from pathlib import Path
import time
import numpy as np
import onnxruntime as ort

# 1. Hindari Deadlock Thread OpenMP
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# 2. Pastikan path absolut ke file ONNX di folder exporter
CURRENT_DIR = Path(__file__).resolve().parent
onnx_path = CURRENT_DIR / "triase_mamba_unet.onnx"

print(f"🔍 Memeriksa ketersediaan file: {onnx_path}")
if not onnx_path.exists():
    raise FileNotFoundError(
        f"❌ File ONNX belum ada di {onnx_path}! Pastikan export.py sudah"
        " selesai dieksekusi."
    )

dummy_input = np.random.randn(1, 1, 224, 224).astype(np.float32)

# 3. Deteksi Provider
available_providers = ort.get_available_providers()  # type: ignore
print(f"🔍 Provider terinstal di sistem: {available_providers}")

providers = (
    ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if "CUDAExecutionProvider" in available_providers
    else ["CPUExecutionProvider"]
)
print(f"📦 Menggunakan provider: {providers}")

# 4. Inisialisasi Session
sess_options = ort.SessionOptions()  # type: ignore
sess_options.intra_op_num_threads = 1

t0 = time.time()
session = ort.InferenceSession(  # type: ignore
    str(onnx_path), sess_options=sess_options, providers=providers
)
print(f"✅ Model berhasil dimuat dalam: {time.time() - t0:.2f} detik")

# 5. Uji Inferensi
t1 = time.time()
outputs = session.run(None, {"input_ct": dummy_input})
latency_ms = (time.time() - t1) * 1000

print(f"🚀 Inferensi Sukses!")
print(f"   ├─ Output shape : {outputs[0].shape}")  # type: ignore
print(f"   └─ Latensi      : {latency_ms:.2f} ms")
