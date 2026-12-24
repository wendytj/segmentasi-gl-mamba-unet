import copy
import os
import sys
import torch
import torch.nn as nn

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from architectures.DWTMamba import DWTMamba

try:
    from fine_tuning.peft_wrapper import apply_peft
    from fine_tuning.ProDiaL import ProDiaLLinear
    from fine_tuning.CoLoRA import CoLoRAConv2d
except ImportError:
    from peft_wrapper import apply_peft
    from ProDiaL import ProDiaLLinear
    from CoLoRA import CoLoRAConv2d


# ==============================================================================
# 1. FUNGSI MERGE EXACT (FP64) & VERIFIKASI PER-LAYER
# ==============================================================================
@torch.no_grad()
def merge_prodial_exact(layer: ProDiaLLinear) -> nn.Linear:
    """Merge ProDiaLLinear -> nn.Linear dengan akumulasi FP64 (1:1 dengan forward)."""
    orig = layer.original_linear
    target_device = orig.weight.device
    target_dtype = orig.weight.dtype

    W = orig.weight.detach().to(dtype=torch.float64)
    D = layer.D_blocks.detach().to(dtype=torch.float64)
    s = layer.s.detach().to(dtype=torch.float64)
    A = layer.A_eps.detach().to(dtype=torch.float64)
    B = layer.B_eps.detach().to(dtype=torch.float64)

    W_reshaped = W.view(layer.out_features, layer.r_b, layer.block_size)
    W_Db = torch.einsum("o r k, r k m -> o r m", W_reshaped, D).reshape(
        layer.out_features, layer.in_features
    )
    W_merged = s.unsqueeze(1) * W_Db + torch.matmul(B, A)

    merged_linear = nn.Linear(
        in_features=layer.in_features,
        out_features=layer.out_features,
        bias=(orig.bias is not None),
        device=target_device,
        dtype=target_dtype,
    )
    merged_linear.weight.copy_(W_merged.to(dtype=target_dtype))
    if orig.bias is not None:
        merged_linear.bias.copy_(orig.bias.detach().to(dtype=target_dtype))

    return merged_linear


@torch.no_grad()
def merge_colora_exact(layer: CoLoRAConv2d) -> nn.Conv2d:
    """Merge CoLoRAConv2d -> nn.Conv2d dengan akumulasi FP64 (1:1 dengan forward)."""
    orig = layer.original_conv
    if orig.groups != 1:
        raise ValueError(
            f"CoLoRA exact merge hanya valid untuk groups=1, ditemukan groups={orig.groups}"
        )

    target_device = orig.weight.device
    target_dtype = orig.weight.dtype

    W_orig = orig.weight.detach().to(dtype=torch.float64)
    W_p = layer.pointwise.weight.detach().to(dtype=torch.float64)
    W_d = layer.depthwise.weight.detach().to(dtype=torch.float64)

    k_h, k_w = layer.kernel_size
    delta_W = W_p * W_d.view(1, layer.in_channels, k_h, k_w)
    W_merged = W_orig + delta_W

    merged_conv = nn.Conv2d(
        in_channels=orig.in_channels,
        out_channels=orig.out_channels,
        kernel_size=orig.kernel_size, #type: ignore
        stride=orig.stride, #type: ignore
        padding=orig.padding, #type: ignore
        dilation=orig.dilation, #type: ignore
        groups=orig.groups,
        bias=(orig.bias is not None),
        padding_mode=orig.padding_mode,
        device=target_device,
        dtype=target_dtype,
    )
    merged_conv.weight.copy_(W_merged.to(dtype=target_dtype))
    if orig.bias is not None:
        b_merged = orig.bias.detach().to(dtype=torch.float64)
        if layer.pointwise.bias is not None:
            b_merged = b_merged + layer.pointwise.bias.detach().to(dtype=torch.float64)
        merged_conv.bias.copy_(b_merged.to(dtype=target_dtype)) #type: ignore

    return merged_conv


@torch.no_grad()
def merge_and_verify_exact(module: nn.Module, verify: bool = True) -> nn.Module:
    """
    Merge seluruh ProDiaLLinear dan CoLoRAConv2d pada module secara rekursif
    tanpa memodifikasi model asli (returns deep copy), opsional cek 1:1 per layer.
    """
    module = copy.deepcopy(module)
    module.eval()

    max_err_prodial = 0.0
    max_err_colora = 0.0
    n_prodial = 0
    n_colora = 0

    def _recursive_replace(parent: nn.Module, prefix: str = ""):
        nonlocal max_err_prodial, max_err_colora, n_prodial, n_colora
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name

            if isinstance(child, ProDiaLLinear):
                merged = merge_prodial_exact(child)
                if verify:
                    x = torch.randn(
                        2,
                        child.in_features,
                        device=merged.weight.device,
                        dtype=torch.float32,
                    )
                    y_peft = child.float()(x)
                    y_mrg = merged.float()(x)
                    err = (y_peft - y_mrg).abs().max().item()
                    max_err_prodial = max(max_err_prodial, err)
                    if err > 1e-4:
                        print(f"⚠️ [ProDiaL DIFF] {full_name}: max_err={err:.3e}")
                setattr(parent, name, merged)
                n_prodial += 1

            elif isinstance(child, CoLoRAConv2d):
                merged = merge_colora_exact(child)
                if verify:
                    x = torch.randn(
                        2,
                        child.in_channels,
                        16,
                        16,
                        device=merged.weight.device,
                        dtype=torch.float32,
                    )
                    y_peft = child.float()(x)
                    y_mrg = merged.float()(x)
                    err = (y_peft - y_mrg).abs().max().item()
                    max_err_colora = max(max_err_colora, err)
                    if err > 1e-4:
                        print(f"⚠️ [CoLoRA DIFF] {full_name}: max_err={err:.3e}")
                if isinstance(parent, nn.ModuleList):
                    parent[int(name)] = merged
                else:
                    setattr(parent, name, merged)
                n_colora += 1

            else:
                _recursive_replace(child, full_name)

    _recursive_replace(module)
    print(
        f"✅ Merge exact selesai | ProDiaL: {n_prodial} layer (max_err={max_err_prodial:.3e}) "
        f"| CoLoRA: {n_colora} layer (max_err={max_err_colora:.3e})"
    )
    return module


# ==============================================================================
# 2. EKSEKUSI MERGE & SANITY CHECK
# ==============================================================================
if __name__ == "__main__":
    # 1. Path Checkpoint & Output
    PEFT_CHECKPOINT_PATH = "logs-vastai/prodial-sqrt-conv-02/best_model_val_mcc.pth"
    MERGED_OUTPUT_PATH = "fine_tuning/result/classification_merged_best.pth"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 2. Inisialisasi Base Model & Injeksi PEFT
    model = DWTMamba(in_channels=1, num_classes=3)
    model = apply_peft(
        model, method="prodial", r=32, r_b=128, use_colora_for_conv=True
    )
    model = model.to(device)

    # 3. Load Weights PEFT
    checkpoint = torch.load(PEFT_CHECKPOINT_PATH, map_location=device)
    if isinstance(checkpoint, dict):
        if "model_state" in checkpoint:
            state_dict = checkpoint["model_state"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model" in checkpoint:
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.eval()
    print("✅ Weights PEFT Klasifikasi Berhasil Dimuat!")

    # 4. Merge Exact (FP64) & Verifikasi Per-Layer
    model_merged = merge_and_verify_exact(model, verify=True).to(device)
    model_merged.eval()

    # 5. Sanity Check End-to-End (1 Batch Dummy @ FP32)
    with torch.no_grad():
        x_dummy = torch.randn(2, 1, 224, 224, device=device, dtype=torch.float32)
        out_peft = model.float()(x_dummy)
        out_merged = model_merged.float()(x_dummy)
        max_diff = (out_peft - out_merged).abs().max().item()
        mean_diff = (out_peft - out_merged).abs().mean().item()

    print("🔎 [Sanity Check End-to-End @ float32]")
    print(f"   ├─ max  |out_peft - out_merged| : {max_diff:.6e}")
    print(f"   └─ mean |out_peft - out_merged| : {mean_diff:.6e}")

    # 6. Simpan Checkpoint Standalone
    os.makedirs(os.path.dirname(MERGED_OUTPUT_PATH), exist_ok=True)
    torch.save(model_merged.state_dict(), MERGED_OUTPUT_PATH)
    print(f"🎉 Checkpoint Merged Standalone Tersimpan di: {MERGED_OUTPUT_PATH}")