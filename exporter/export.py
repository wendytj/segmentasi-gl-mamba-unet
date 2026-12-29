import json
import os
from pathlib import Path
import sys
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

# ==============================================================================
# 0. SETUP ENVIRONMENT & PATH
# ==============================================================================
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent

for p in [str(PROJECT_ROOT), str(CURRENT_DIR)]:
  if p not in sys.path:
    sys.path.insert(0, p)

# ==============================================================================
# 1. FIX TRITON COMPATIBILITY & AKTIFKAN PATCHER RESMI
# ==============================================================================
# A. Cegah crash AttributeError pada mamba3 saat import mamba_ssm
try:
  import triton

  if not hasattr(triton, "set_allocator"):
    triton.set_allocator = lambda *args, **kwargs: None # type: ignore
except ImportError:
  pass

# B. Panggil patcher resmi proyek Anda
try:
  from architectures.patcher import apply_mamba_patch

  apply_mamba_patch()
  print("✅ apply_mamba_patch() dari architectures.patcher berhasil dipanggil.")
except ImportError:
  print("⚠️ Warning: architectures.patcher tidak ditemukan.")

# C. Amankan eksekusi Mamba di CPU (Bypass kernel C++ CUDA causal_conv1d & fast_path)
try:
  import mamba_ssm.modules.mamba_simple as ms
  import mamba_ssm.ops.selective_scan_interface as ssi

  ssi.selective_scan_fn = ssi.selective_scan_ref
  if hasattr(ms, "selective_scan_fn"):
    ms.selective_scan_fn = ssi.selective_scan_ref

  # Paksa fallback ke nn.Conv1d standar PyTorch murni
  ms.causal_conv1d_fn = None
  ms.causal_conv1d_update = None
  ms.Mamba.fast_path = False # type: ignore
  print("✅ Global pure-PyTorch bypass (selective_scan_ref & Conv1d) aktif.")
except Exception as e:
  print(f"ℹ️ Info patch mamba_simple: {e}")

from architectures.HybridDWTGLMambaUNet import HybridDWTGLMambaUNet
from fine_tuning.peft_wrapper import apply_peft, merge_peft_and_unload


def disable_all_fast_paths(model: nn.Module):
  """Mematikan fast_path pada seluruh blok Mamba agar tidak menyentuh CUDA kernel."""
  count = 0
  for name, module in model.named_modules():
    if hasattr(module, "fast_path"):
      module.fast_path = False # type: ignore
      count += 1
    if hasattr(module, "use_fast_path"):
      module.use_fast_path = False # type: ignore
  print(
      f"🛠️  Menonaktifkan fast_path pada {count} modul Mamba (Pure PyTorch"
      " Mode)."
  )
  return model


# ==============================================================================
# 2. PIPELINE EKSPOR KE ONNX DENGAN AUTO-DETECT PEFT SHAPE
# ==============================================================================
def export_model_to_onnx():
  print("\n" + "=" * 75)
  print("🚀 PIPELINE EKSPOR ONNX: HYBRID DWT-GL MAMBA U-NET (PURE PYTORCH)")
  print("=" * 75)

  # A. Temukan File Checkpoint .pth di Folder yang Sama
  checkpoint_files = list(CURRENT_DIR.glob("*.pth"))
  if not checkpoint_files:
    raise FileNotFoundError(
        f"❌ Tidak ditemukan file .pth di folder: {CURRENT_DIR}"
    )

  checkpoint_path = None
  for f in checkpoint_files:
    if "best_model_val_dsc" in f.name:
      checkpoint_path = f
      break
  if checkpoint_path is None:
    checkpoint_path = checkpoint_files[0]

  print(f"📦 Checkpoint bobot : {checkpoint_path.name}")

  # B. Muat State Dict Lebih Awal untuk Auto-Detect Parameter PEFT
  checkpoint = torch.load(checkpoint_path, map_location="cpu")
  state_dict = checkpoint.get(
      "model_state", checkpoint.get("state_dict", checkpoint)
  )

  clean_state_dict = {}
  for k, v in state_dict.items():
    clean_key = k.replace("module.", "")
    if "dwt.filters" in clean_key:
      continue
    clean_state_dict[clean_key] = v

  # C. Baca Parameter dari hparams.json jika ada
  hparams_file = CURRENT_DIR / "hparams.json"
  hparams = {}
  if hparams_file.exists():
    print(f"📖 Membaca parameter: {hparams_file.name}")
    with open(hparams_file, "r") as f:
      hparams = json.load(f)

  in_channels = hparams.get("in_channels", 1)
  num_classes = hparams.get("num_classes", 2)
  dwt_embed_dim = hparams.get("dwt_embed_dim", 256)
  peft_method = str(hparams.get("peft_method", "prodial")).lower()

  # D. Auto-Detect r_b dan r_eps Langsung dari Bentuk Matriks Checkpoint
  detected_r_b = None
  detected_r_eps = None

  for k, v in clean_state_dict.items():
    if "D_blocks" in k:
      detected_r_b = max(detected_r_b or 0, v.shape[0])  # Menghasilkan max r_b (mis. 128)
    if (
        any(sub in k for sub in ["E_A", "E_B", "eps_A", "eps_B"])
        and detected_r_eps is None
    ):
      detected_r_eps = min(v.shape[0], v.shape[1])

  peft_r_b = (
      detected_r_b
      if detected_r_b is not None
      else hparams.get("prodial_r_b", hparams.get("r_b", 128))
  )
  peft_r = (
      detected_r_eps
      if detected_r_eps is not None
      else hparams.get(
          "prodial_r_eps", hparams.get("lora_r", hparams.get("r", 32))
      )
  )
  peft_alpha = hparams.get("lora_alpha", hparams.get("alpha", 64))
  peft_dropout = hparams.get("lora_dropout", hparams.get("dropout", 0.0))
  target_modules = hparams.get("target_modules", None)
  use_colora = hparams.get("use_colora_for_conv", True)
  _default_adaptive_raw = hparams.get("adaptive_prodial")
  _default_adaptive = (
      False if _default_adaptive_raw is None else bool(_default_adaptive_raw)
  )
  _adaptive_dwt_raw = hparams.get("adaptive_prodial_dwt")
  adaptive_prodial_dwt = (
      _default_adaptive
      if _adaptive_dwt_raw is None
      else bool(_adaptive_dwt_raw)
  )

  print("\n🔍 Parameter PEFT Terdeteksi:")
  print(
      f"   ├─ Method : {peft_method.upper()} (CoLoRA Conv2d ="
      f" {use_colora}, adaptive_dwt = {adaptive_prodial_dwt})"
  )
  print(f"   ├─ r_b    : {peft_r_b} (Auto-detected dari D_blocks)")
  print(f"   └─ r_eps  : {peft_r} (Auto-detected)")

  # E. Inisialisasi Model Arsitektur
  model = HybridDWTGLMambaUNet(
      in_channels=in_channels,
      num_classes=num_classes,
      dwt_embed_dim=dwt_embed_dim,
  )

  # F. Injeksi PEFT ke dwt_encoder Sesuai Konfigurasi
  if peft_method and peft_method not in ["full", "none"]:
    print(f"\n🛠️  Menyuntikkan PEFT '{peft_method.upper()}' ke model...")
    model.dwt_encoder = apply_peft( # type: ignore
        model=model.dwt_encoder,
        method=peft_method,
        r=peft_r,
        alpha=peft_alpha,
        dropout=peft_dropout,
        r_b=peft_r_b,
        target_modules=target_modules, # type: ignore
        use_colora_for_conv=use_colora,
        adaptive_prodial=adaptive_prodial_dwt,
    )

  # G. Pemuatan Bobot State Dict
  missing_keys, unexpected_keys = model.load_state_dict(
      clean_state_dict, strict=False
  )
  print("✅ Bobot PyTorch berhasil dimuat ke dalam arsitektur!")
  if missing_keys:
    print(f"   ℹ️ Missing keys: {len(missing_keys)}")
  if unexpected_keys:
    print(f"   ℹ️ Unexpected keys: {len(unexpected_keys)}")

  # H. Peleburan Adaptor PEFT ke Bobot Asli
  print(
      "\n🔄 Menjalankan 'merge_peft_and_unload' pada branch model.dwt_encoder..."
  )
  model.eval()
  model.dwt_encoder = merge_peft_and_unload(model.dwt_encoder) # type: ignore
  print(
      "✅ Adaptor PEFT berhasil dilebur! Seluruh layer kembali menjadi Conv2d /"
      " Linear standar."
  )

  # I. Matikan Fast-Path di Seluruh Blok Mamba
  model = disable_all_fast_paths(model)

  # J. Pindahkan Model ke CPU untuk Tracing ONNX Netral
  model = model.float().cpu().eval()
  onnx_output_path = CURRENT_DIR / "triase_mamba_unet.onnx"
  dummy_input = torch.randn(1, in_channels, 224, 224, dtype=torch.float32)

  print(f"\n📦 Mengekspor ke: {onnx_output_path.name}")
  print(f"   ├─ Input shape  : {list(dummy_input.shape)}")
  print(f"   ├─ Opset version: 17")
  print(f"   └─ Dynamic axes : Batch Size")

  # K. Forward Pass Uji Coba PyTorch CPU & Ekspor ONNX
  with torch.no_grad():
    print("  ├─ Menjalankan verifikasi forward pass CPU PyTorch...")
    torch_output = model(dummy_input)
    print("  ├─ Forward pass PyTorch CPU berhasil! Memulai tracing ONNX...")

    torch.onnx.export(
        model,
        dummy_input, # type: ignore
        str(onnx_output_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input_ct"],
        output_names=["output_logits"],
        dynamic_axes={
            "input_ct": {0: "batch_size"},
            "output_logits": {0: "batch_size"},
        },
    )

  # L. Verifikasi Struktur Graf ONNX
  onnx_model = onnx.load(str(onnx_output_path))
  onnx.checker.check_model(onnx_model)
  print("✅ Validasi struktur graf ONNX: VALID.")

  # ============================================================================
  # 3. VALIDASI NUMERIK ONNX RUNTIME (CPU & GPU)
  # ============================================================================
  print("\n" + "=" * 75)
  print("🧪 PENGUJIAN INFERENSI DUAL-PROVIDER (CPU & GPU)")
  print("=" * 75)

  available_providers = ort.get_available_providers()
  test_providers = []
  if "CPUExecutionProvider" in available_providers:
    test_providers.append("CPUExecutionProvider")
  if (
      "CUDAExecutionProvider" in available_providers
      and torch.cuda.is_available()
  ):
    test_providers.append("CUDAExecutionProvider")

  dummy_np = dummy_input.numpy()

  for provider in test_providers:
    print(f"\n▶️ Menguji inferensi pada [{provider}]...")
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    session = ort.InferenceSession(
        str(onnx_output_path),
        sess_options=session_options,
        providers=[provider],
    )

    ort_outputs = session.run(None, {"input_ct": dummy_np})
    ort_logits = ort_outputs[0]

    max_diff = np.max(np.abs(torch_output.numpy() - ort_logits)) 
    print(f"   ├─ Output shape      : {ort_logits.shape}") # type: ignore
    print(f"   ├─ Max Absolute Diff : {max_diff:.6e}")

    if max_diff < 1e-4:
      print(f"   └─ ✅ Sukses: Output identik dengan PyTorch (Diff < 1e-4)")
    else:
      print(f"   └─ ⚠️ Peringatan: Terdapat deviasi numerik ({max_diff:.6e})")

  file_size_mb = os.path.getsize(onnx_output_path) / (1024 * 1024)
  print("\n" + "=" * 75)
  print("🎉 MODEL ONNX BERHASIL DIBUAT SECARA MANDIRI!")
  print("=" * 75)
  print(f"📁 Path file ONNX : {onnx_output_path}")
  print(f"⚖️  Ukuran file    : {file_size_mb:.2f} MB\n")


if __name__ == "__main__":
  export_model_to_onnx()