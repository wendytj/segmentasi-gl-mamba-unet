import os
import sys
from typing import Iterable, Optional

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch.nn as nn
from peft import LoraConfig, get_peft_model, PeftModel

try:
    from fine_tuning.ProDiaL import (
        ProDiaLLinear,
        apply_prodial_to_model,
        merge_prodial_weights,
    )
    from fine_tuning.CoLoRA import (
        CoLoRAConv2d,
        apply_colora_to_model,
        merge_colora_weights,
    )
except ImportError:
    from ProDiaL import ProDiaLLinear, apply_prodial_to_model, merge_prodial_weights
    from CoLoRA import apply_colora_to_model, merge_colora_weights, CoLoRAConv2d

# ==============================================================================
# MASTER LIST MODUL TARGET PEFT (KONTEKS DWT-MAMBA & GL-MAMBA UNET)
# ==============================================================================

# 1. Modul Linear Target untuk LoRA / DoRA / ProDiaL
DWT_LINEAR_TARGET_MODULES = [
    "in_proj",  # Proyeksi input Mamba (row_mamba & col_mamba)
    "out_proj",  # Proyeksi output Mamba (row_mamba & col_mamba)
]

GL_LINEAR_TARGET_MODULES = [
    "in_proj",  # Proyeksi input GuidedBiM Mamba (fwd_mamba & bwd_mamba)
    "out_proj",  # Proyeksi output Mamba & GuidedBiM.out_proj
]

# 2. Modul Conv2D Target untuk CoLoRA
DWT_CONV_TARGET_MODULES = [
    "pe_branches",  # Conv2d Patch Embedding (4 cabang subband)
    "pm_branches",  # Conv2d Patch Match (4 cabang subband)
    "conv_branch",  # Conv2d Spasial 3x3 pada SpaSE_SSM
    "mb_gsf.proj",  # Conv2d 1x1 Fusi Subband pada MB_GSF
]

GL_CONV_TARGET_MODULES = [
    "stem.conv",  # Initial feature extraction (3x3 + 1x1 Conv2d)
    "conv_attn",  # Spatial attention modulation 1x1 Conv2d pada GLMBlock
    "down1",  # DownSample Conv2d 2x2 stage 1 -> 2
    "down2",  # DownSample Conv2d 2x2 stage 2 -> 3
    "down3",  # DownSample Conv2d 2x2 stage 3 -> bottleneck
    "up3",  # UpSample Conv2d 3x3 bottleneck -> stage 3
    "up2",  # UpSample Conv2d 3x3 stage 3 -> stage 2
    "up1",  # UpSample Conv2d 3x3 stage 2 -> stage 1
    "dec3",  # Decoder Conv2d 3x3 stage 3
    "dec2",  # Decoder Conv2d 3x3 stage 2
    "dec1",  # Decoder Conv2d 3x3 stage 1
]

# Backward-compatible aliases (dipakai oleh count_param.py / merge.py / legacy scripts)
LINEAR_TARGET_MODULES = DWT_LINEAR_TARGET_MODULES
CONV_TARGET_MODULES = DWT_CONV_TARGET_MODULES


def _has_matching_linear(module: nn.Module, target_modules: list) -> bool:
    for name, child in module.named_modules():
        if isinstance(child, nn.Linear):
            leaf = name.split(".")[-1]
            if any(t in leaf for t in target_modules):
                return True
    return False


def _summarize_peft_injection(
    modules: Iterable[nn.Module],
    method: str,
    r_b: int,
    r_eps: int,
    use_colora_for_conv: bool,
    prefix: str = "",
) -> None:
    """Cetak ringkasan injeksi PEFT dalam tepat 2 baris (Linear PEFT + CoLoRA)."""
    method_lower = method.lower()
    method_labels = {
        "prodial": "ProDiaL",
        "lora": "LoRA",
        "dora": "DoRA",
    }
    method_label = method_labels.get(method_lower, method.upper())
    tag = f"[{prefix}] " if prefix else ""

    lin_count = 0
    adapted_count = 0
    conv_count = 0

    seen_ids = set()
    for root in modules:
        for mod in root.modules():
            mid = id(mod)
            if mid in seen_ids:
                continue
            seen_ids.add(mid)

            if isinstance(mod, CoLoRAConv2d):
                conv_count += 1
            elif method_lower == "prodial" and isinstance(mod, ProDiaLLinear):
                lin_count += 1
                if mod.r_b != r_b or mod.r_eps != r_eps:
                    adapted_count += 1
            elif method_lower in ("lora", "dora") and hasattr(mod, "lora_A"):
                lora_a = getattr(mod, "lora_A", None)
                if isinstance(lora_a, nn.ModuleDict) and len(lora_a) > 0:
                    lin_count += 1

    if lin_count > 0:
        adapt_note = f", {adapted_count} auto-adapted" if adapted_count > 0 else ""
        print(f"  ✅ {tag}{method_label} berhasil disuntik ({lin_count} layer Linear{adapt_note}).")
    else:
        print(f"  ⚠️ {tag}{method_label} gagal / tidak ada layer Linear yang disuntik.")

    if not use_colora_for_conv:
        print(f"  ⏭️ {tag}CoLoRA dilewati (nonaktif).")
    elif conv_count > 0:
        print(f"  ✅ {tag}CoLoRA berhasil disuntik ({conv_count} layer Conv2d).")
    else:
        print(f"  ⚠️ {tag}CoLoRA gagal / tidak ada layer Conv2d yang disuntik.")


def apply_lora(
    model: nn.Module,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
    target_modules: list = LINEAR_TARGET_MODULES,
    verbose: bool = True,
) -> nn.Module:
    config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        target_modules=target_modules,
        lora_dropout=dropout,
        bias="none",
        use_dora=False,
    )  # type: ignore
    peft_model = get_peft_model(model, config)
    if verbose:
        print(f"✅ [LoRA Injected] r={r}, alpha={alpha} pada {target_modules}")
    return peft_model


def apply_dora(
    model: nn.Module,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
    target_modules: list = LINEAR_TARGET_MODULES,
    verbose: bool = True,
) -> nn.Module:
    config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        target_modules=target_modules,
        lora_dropout=dropout,
        bias="none",
        use_dora=True,
    )  # type: ignore
    peft_model = get_peft_model(model, config)

    # 🌟 Proteksi ganda: Konversi lora_magnitude_vector ke FP32 dan clamping
    for name, param in peft_model.named_parameters():
        if "lora_magnitude_vector" in name:
            param.data = param.data.float()
            param.data.clamp_(min=1e-6)

    if verbose:
        print(
            f"✅ [DoRA Injected Safely with FP32 Magnitude] r={r}, alpha={alpha} pada {target_modules}"
        )
    return peft_model


def apply_prodial(
    model: nn.Module,
    r_eps: int = 8,
    r_b: int = 16,
    target_modules: list = LINEAR_TARGET_MODULES,
    adaptive: bool = True,
    freeze_base: bool = True,
    verbose: bool = True,
) -> nn.Module:
    peft_model = apply_prodial_to_model(
        model,
        target_modules=target_modules,
        r_b=r_b,
        r_eps=r_eps,
        adaptive=adaptive,
        freeze_base=freeze_base,
        verbose=verbose,
    )
    if verbose:
        print(
            f"⚡ [ProDiaL Injected] r_b={r_b}, r_eps={r_eps} (adaptive={adaptive}) pada {target_modules}"
        )
    return peft_model


def apply_peft(
    model: nn.Module,
    method: str = "dora",
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
    r_b: int = 16,
    target_modules: Optional[list] = None,
    use_colora_for_conv: bool = True,
    conv_target_modules: Optional[list] = None,
    name_prefix: str = "",
    adaptive_prodial: bool = True,
    verbose: bool = True,
) -> nn.Module:
    if method is None or str(method).lower() in ["full", "none"]:
        if verbose:
            print("🔓 [PEFT Config] Mode Full Fine-Tuning.")
        return model

    method = method.lower()

    # 1. Bekukan seluruh parameter dasar modul target
    for param in model.parameters():
        param.requires_grad = False

    # 2. Track 1: Terapkan CoLoRA pada Layer Konvolusi
    active_conv_targets = (
        CONV_TARGET_MODULES if conv_target_modules is None else conv_target_modules
    )
    if use_colora_for_conv and active_conv_targets:
        model = apply_colora_to_model(
            model,
            target_modules=active_conv_targets,
            name_prefix=name_prefix,
            verbose=False,
        )

    # 3. Track 2: Terapkan Adaptor Linear Pilihan (hanya jika ada Linear target)
    raw_targets = (
        LINEAR_TARGET_MODULES
        if (target_modules is None or len(target_modules) == 0)
        else target_modules
    )

    skipped = [m for m in raw_targets if m in ["dt_proj", "x_proj"]]
    linear_targets = [m for m in raw_targets if m not in ["dt_proj", "x_proj"]]

    if skipped:
        print(
            f"🛡️ [Safety Notice] Modul {skipped} dilewati secara otomatis dari adaptasi PEFT demi stabilitas Mamba SSM."
        )

    if linear_targets and _has_matching_linear(model, linear_targets):
        if method == "lora":
            model = apply_lora(
                model,
                r=r,
                alpha=alpha,
                dropout=dropout,
                target_modules=linear_targets,
                verbose=False,
            )
        elif method == "dora":
            model = apply_dora(
                model,
                r=r,
                alpha=alpha,
                dropout=dropout,
                target_modules=linear_targets,
                verbose=False,
            )
        elif method == "prodial":
            model = apply_prodial(
                model,
                r_eps=r,
                r_b=r_b,
                target_modules=linear_targets,
                adaptive=adaptive_prodial,
                freeze_base=True,
                verbose=False,
            )

    # 4. 🚨 RE-ENABLE CoLoRA (Mencegah ter-freeze ulang oleh get_peft_model / ProDiaL)
    if use_colora_for_conv:
        for m in model.modules():
            if isinstance(m, CoLoRAConv2d):
                for p in m.depthwise.parameters():
                    p.requires_grad = True
                for p in m.pointwise.parameters():
                    p.requires_grad = True

    if verbose:
        _summarize_peft_injection(
            modules=[model],
            method=method,
            r_b=r_b,
            r_eps=r,
            use_colora_for_conv=use_colora_for_conv,
            prefix=name_prefix,
        )

    return model


def apply_peft_to_gl_branch(
    model: nn.Module,
    gl_module_names: Iterable[str],
    method: str = "prodial",
    r: int = 32,
    alpha: int = 64,
    dropout: float = 0.0,
    r_b: int = 128,
    linear_target_modules: Optional[list] = None,
    conv_target_modules: Optional[list] = None,
    use_colora_for_conv: bool = True,
    unfreeze_final_proj: bool = True,
    adaptive_prodial: bool = True,
    verbose: bool = True,
) -> nn.Module:
    """
    Menyuntikkan Dual-Track PEFT (ProDiaL/LoRA/DoRA + CoLoRA) secara presisi
    hanya pada submodul cabang GL-Mamba UNet di dalam HybridDWTGLMambaUNet,
    tanpa menyentuh dwt_encoder maupun fuse_sk1..3.
    """
    lin_targets = (
        GL_LINEAR_TARGET_MODULES
        if (linear_target_modules is None or len(linear_target_modules) == 0)
        else linear_target_modules
    )
    conv_targets = (
        GL_CONV_TARGET_MODULES
        if conv_target_modules is None
        else conv_target_modules
    )

    gl_module_names = tuple(gl_module_names)
    wrapped_modules = []

    for attr_name in gl_module_names:
        if not hasattr(model, attr_name):
            continue
        submod = getattr(model, attr_name)

        # final_proj (Conv2d 1x1 32->2, 66 params): biarkan terbuka sebagai task head
        # atau suntik CoLoRA jika secara eksplisit masuk conv_targets & unfreeze_final_proj=False
        if attr_name == "final_proj":
            for p in submod.parameters():
                p.requires_grad = bool(unfreeze_final_proj)
            if (
                not unfreeze_final_proj
                and use_colora_for_conv
                and isinstance(submod, nn.Conv2d)
                and any(t in "final_proj" for t in conv_targets)
            ):
                submod = CoLoRAConv2d(submod)
                setattr(model, attr_name, submod)
            wrapped_modules.append(submod)
            continue

        wrapped = apply_peft(
            model=submod,
            method=method,
            r=r,
            alpha=alpha,
            dropout=dropout,
            r_b=r_b,
            target_modules=lin_targets,
            use_colora_for_conv=use_colora_for_conv,
            conv_target_modules=conv_targets,
            name_prefix=attr_name,
            adaptive_prodial=adaptive_prodial,
            verbose=False,
        )
        setattr(model, attr_name, wrapped)
        wrapped_modules.append(wrapped)

    if verbose:
        _summarize_peft_injection(
            modules=wrapped_modules,
            method=method,
            r_b=r_b,
            r_eps=r,
            use_colora_for_conv=use_colora_for_conv,
            prefix="GL-Mamba UNet",
        )

    return model


def get_dora_magnitude_params(model: nn.Module) -> list:
    """Mengambil seluruh tensor lora_magnitude_vector DoRA untuk di-clamp di training loop."""
    return [
        param
        for name, param in model.named_parameters()
        if "lora_magnitude_vector" in name and param.requires_grad
    ]


def merge_peft_and_unload(model: nn.Module) -> nn.Module:
    # 🌟 1. Paksa model ke FP32 sebelum merge agar pembagian norma DoRA aman dari underflow
    if isinstance(model, PeftModel):
        model = model.float()
        model = model.merge_and_unload()
    else:
        for name, child in list(model.named_children()):
            if isinstance(child, PeftModel):
                setattr(model, name, child.float().merge_and_unload())
            else:
                merge_peft_and_unload(child)

    # 2. Unload CoLoRA
    if any(isinstance(m, CoLoRAConv2d) for m in model.modules()):
        model = merge_colora_weights(model)

    # 3. Unload ProDiaL
    if hasattr(model, "is_prodial") or any(
        isinstance(m, ProDiaLLinear) or "ProDiaLLinear" in m.__class__.__name__
        for m in model.modules()
    ):
        model = merge_prodial_weights(model)

    return model
