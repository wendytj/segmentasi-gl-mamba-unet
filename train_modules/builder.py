from architectures.HybridDWTGLMambaUNet import HybridDWTGLMambaUNet
from fine_tuning.peft_wrapper import (
    DWT_CONV_TARGET_MODULES,
    GL_CONV_TARGET_MODULES,
    apply_peft,
    apply_peft_to_gl_branch,
    get_dora_magnitude_params,
)


def _count_module_params(modules):
    trainable = sum(
        p.numel() for m in modules for p in m.parameters() if p.requires_grad
    )
    total = sum(p.numel() for m in modules for p in m.parameters())
    return trainable, total


def configure_hybrid_fine_tuning(model, config):
    arch = str(config.get("arch", "hybrid_dwt_glmamba_unet")).lower()

    # --------------------------------------------------------------------------
    # Jalur khusus arsitektur tunggal / From Scratch (tanpa dwt_encoder)
    # --------------------------------------------------------------------------
    if arch in ("gl_mamba_unet", "standard_unet", "swin_umamba", "swin_unetr") or not hasattr(model, "dwt_encoder"):
        for param in model.parameters():
            param.requires_grad = True
        total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        if arch == "standard_unet":
            label = "Standard UNet (PlainConvUNet)"
            mode_str = "FROM SCRATCH - Seluruh Parameter Aktif"
            tag_short = "FS"
        elif arch == "swin_umamba":
            is_fs = bool(config.get("from_scratch", False))
            label = "Swin-UMamba (non-dagger)"
            mode_str = (
                "FROM SCRATCH - Seluruh Parameter Aktif"
                if is_fs
                else "IMAGENET-1K PRETRAINED - Full Fine-Tuning (Uniform Global LR)"
            )
            tag_short = "FS" if is_fs else "PRETRAINED FT"
        elif arch == "swin_unetr":
            label = "SwinUNETR (MONAI)"
            mode_str = "FROM SCRATCH - Seluruh Parameter Aktif"
            tag_short = "FS"
        else:
            label = "GL-Mamba UNet"
            mode_str = "FROM SCRATCH - Seluruh Parameter Aktif"
            tag_short = "FS"
        print(f"\n[Training Mode] {label} ({mode_str})")
        print(" 📊 [Parameter Breakdown Summary]")
        if arch == "swin_umamba" and hasattr(model, "vssm_encoder"):
            enc_tr, enc_tot = _count_module_params([model.vssm_encoder])
            other_tr = total_trainable - enc_tr
            other_tot = total_params - enc_tot
            enc_pct = (enc_tr / enc_tot * 100.0) if enc_tot > 0 else 0.0
            other_pct = (other_tr / other_tot * 100.0) if other_tot > 0 else 0.0
            print(
                f"  ├─ VMamba Encoder (VSSMEnc) : {enc_tr:>10,} / {enc_tot:>10,}"
                f" params trainable ({enc_pct:6.2f}%)"
            )
            print(
                f"  ├─ Stem/Skip/CNN Decoder    : {other_tr:>10,} / {other_tot:>10,}"
                f" params trainable ({other_pct:6.2f}%)"
            )
        elif arch == "swin_unetr" and hasattr(model, "model") and hasattr(model.model, "swinViT"):
            enc_tr, enc_tot = _count_module_params([model.model.swinViT])
            other_tr = total_trainable - enc_tr
            other_tot = total_params - enc_tot
            enc_pct = (enc_tr / enc_tot * 100.0) if enc_tot > 0 else 0.0
            other_pct = (other_tr / other_tot * 100.0) if other_tot > 0 else 0.0
            print(
                f"  ├─ Swin Transformer (ViT)   : {enc_tr:>10,} / {enc_tot:>10,}"
                f" params trainable ({enc_pct:6.2f}%)"
            )
            print(
                f"  ├─ CNN Enc/Skip/Decoder     : {other_tr:>10,} / {other_tot:>10,}"
                f" params trainable ({other_pct:6.2f}%)"
            )
        print(
            f"  └─ TOTAL MODEL ({label} {tag_short}): {total_trainable:>10,} /"
            f" {total_params:>10,} params trainable (100.00%)\n"
        )
        return model, []

    from_scratch = bool(config.get("from_scratch", False))
    dwt_strategy = (
        "scratch"
        if from_scratch
        else str(
            config.get("dwt_finetune_strategy", config.get("finetune_strategy", "peft"))
        ).lower()
    )
    gl_strategy = (
        "scratch"
        if from_scratch
        else str(config.get("gl_finetune_strategy", "scratch")).lower()
    )
    peft_method = (
        "none"
        if (dwt_strategy != "peft" and gl_strategy != "peft")
        else str(config.get("peft_method", "prodial")).lower()
    )
    use_colora = bool(config.get("use_colora_for_conv", True))
    default_adaptive = bool(config.get("adaptive_prodial", True))
    adaptive_prodial_dwt = (
        default_adaptive
        if config.get("adaptive_prodial_dwt") is None
        else bool(config["adaptive_prodial_dwt"])
    )
    adaptive_prodial_gl = (
        default_adaptive
        if config.get("adaptive_prodial_gl") is None
        else bool(config["adaptive_prodial_gl"])
    )
    unfreeze_final_proj = bool(config.get("unfreeze_final_proj", True))
    active_r = (
        config["prodial_r_eps"] if peft_method == "prodial" else config["lora_r"]
    )
    preset_tag = str(config.get("ablation_preset", "custom")).upper()

    print(
        f"\n[Ablation Strategy | Preset: {preset_tag}] "
        f"DWT=[{dwt_strategy.upper()}] | GL=[{gl_strategy.upper()}] | "
        f"FUSION=[SCRATCH] | PEFT=[{peft_method.upper()}]"
    )

    # ==========================================================================
    # 1. KONFIGURASI CABANG DWT ENCODER
    # ==========================================================================
    if dwt_strategy == "frozen":
        for param in model.dwt_encoder.parameters():
            param.requires_grad = False
        print("  ├─ [DWT Encoder] Seluruh parameter DWT-Mamba DIBEKUKAN (Frozen).")
    elif dwt_strategy in ("scratch", "full"):
        for param in model.dwt_encoder.parameters():
            param.requires_grad = True
        tag = "FROM SCRATCH" if dwt_strategy == "scratch" else "FULL FINE-TUNING"
        print(f"  ├─ [DWT Encoder] Seluruh parameter DWT-Mamba DIBUKA ({tag}).")
    elif dwt_strategy == "selective":
        for param in model.dwt_encoder.parameters():
            param.requires_grad = False
        for module in (model.dwt_encoder.pm_branches, model.dwt_encoder.mb_gsf):
            for param in module.parameters():
                param.requires_grad = True
        print("  ├─ [DWT Encoder] Fine-tuning Selektif aktif pada (pm_branches, mb_gsf).")
    elif dwt_strategy == "peft":
        for param in model.dwt_encoder.parameters():
            param.requires_grad = False
        model.dwt_encoder = apply_peft(
            model.dwt_encoder,
            method=peft_method,
            r=active_r,
            alpha=config["lora_alpha"],
            dropout=config["lora_dropout"],
            r_b=config["prodial_r_b"],
            target_modules=config.get("target_modules"),
            use_colora_for_conv=use_colora,
            conv_target_modules=DWT_CONV_TARGET_MODULES,
            name_prefix="dwt_encoder",
            adaptive_prodial=adaptive_prodial_dwt,
        )
        print(
            f"  ├─ [DWT Encoder] Dual-Track PEFT aktif: {peft_method.upper()} (Linear, adaptive={adaptive_prodial_dwt})"
            f" + {'CoLoRA (Conv2d)' if use_colora else 'Frozen Conv2d'}."
        )
    else:
        raise ValueError(f"dwt_finetune_strategy tidak dikenal: {dwt_strategy}")

    # ==========================================================================
    # 2. KONFIGURASI CABANG GL-MAMBA UNET
    # ==========================================================================
    gl_modules = [
        getattr(model, name)
        for name in HybridDWTGLMambaUNet.GL_MODULE_NAMES
        if hasattr(model, name)
    ]

    if gl_strategy == "frozen":
        for m in gl_modules:
            for param in m.parameters():
                param.requires_grad = False
        print("  ├─ [GL-Mamba UNet] Seluruh parameter GL-Mamba UNet DIBEKUKAN (Frozen).")
    elif gl_strategy in ("scratch", "full"):
        for m in gl_modules:
            for param in m.parameters():
                param.requires_grad = True
        tag = "FROM SCRATCH" if gl_strategy == "scratch" else "FULL FINE-TUNING"
        print(f"  ├─ [GL-Mamba UNet] Seluruh parameter GL-Mamba UNet DIBUKA ({tag}).")
    elif gl_strategy == "peft":
        model = apply_peft_to_gl_branch(
            model=model,
            gl_module_names=HybridDWTGLMambaUNet.GL_MODULE_NAMES,
            method=peft_method,
            r=active_r,
            alpha=config["lora_alpha"],
            dropout=config["lora_dropout"],
            r_b=config["prodial_r_b"],
            linear_target_modules=config.get(
                "gl_target_modules", config.get("target_modules")
            ),
            conv_target_modules=GL_CONV_TARGET_MODULES,
            use_colora_for_conv=use_colora,
            unfreeze_final_proj=unfreeze_final_proj,
            adaptive_prodial=adaptive_prodial_gl,
        )
        head_note = "final_proj=UNFROZEN" if unfreeze_final_proj else "final_proj=FROZEN/PEFT"
        print(
            f"  ├─ [GL-Mamba UNet] Dual-Track PEFT aktif: {peft_method.upper()} (Linear, adaptive={adaptive_prodial_gl})"
            f" + {'CoLoRA (Conv2d)' if use_colora else 'Frozen Conv2d'} ({head_note})."
        )
    else:
        raise ValueError(f"gl_finetune_strategy tidak dikenal: {gl_strategy}")

    # ==========================================================================
    # 3. KONFIGURASI FUSION BRIDGE (SELALU FROM SCRATCH)
    # ==========================================================================
    fusion_modules = [
        getattr(model, name)
        for name in HybridDWTGLMambaUNet.FUSION_MODULE_NAMES
        if hasattr(model, name)
    ]
    for m in fusion_modules:
        for param in m.parameters():
            param.requires_grad = True
    print("  └─ [Fusion Bridge] fuse_sk1..3 selalu AKTIF (FROM SCRATCH - 100.00%).")

    # ==========================================================================
    # 4. EKSTRAKSI DORA MAGNITUDE PARAMS (KHUSUS DORA)
    # ==========================================================================
    dora_magnitude_params = (
        get_dora_magnitude_params(model)
        if peft_method == "dora" and (dwt_strategy == "peft" or gl_strategy == "peft")
        else []
    )

    # ==========================================================================
    # 5. REKAPITULASI PRESISI PARAMETER PER CABANG
    # ==========================================================================
    # Refresh gl_modules setelah kemungkinan wrapping PEFT
    gl_modules = [
        getattr(model, name)
        for name in HybridDWTGLMambaUNet.GL_MODULE_NAMES
        if hasattr(model, name)
    ]
    dwt_trainable, dwt_total = _count_module_params([model.dwt_encoder])
    gl_trainable, gl_total = _count_module_params(gl_modules)
    fuse_trainable, fuse_total = _count_module_params(fusion_modules)

    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    pct_dwt = (dwt_trainable / dwt_total * 100.0) if dwt_total > 0 else 0.0
    pct_gl = (gl_trainable / gl_total * 100.0) if gl_total > 0 else 0.0
    pct_fuse = (fuse_trainable / fuse_total * 100.0) if fuse_total > 0 else 0.0
    pct_model = (total_trainable / total_params * 100.0) if total_params > 0 else 0.0

    print(" 📊 [Parameter Breakdown Summary]")
    print(
        f"  ├─ DWT Encoder   [{dwt_strategy.upper():<9s}] : {dwt_trainable:>10,} / {dwt_total:>10,}"
        f" params trainable ({pct_dwt:6.2f}%)"
    )
    print(
        f"  ├─ GL-Mamba UNet [{gl_strategy.upper():<9s}] : {gl_trainable:>10,} / {gl_total:>10,}"
        f" params trainable ({pct_gl:6.2f}%)"
    )
    print(
        f"  ├─ Fusion Bridge [{'SCRATCH':<9s}] : {fuse_trainable:>10,} / {fuse_total:>10,}"
        f" params trainable ({pct_fuse:6.2f}%)"
    )
    print(
        f"  └─ TOTAL HYBRID MODEL        : {total_trainable:>10,} / {total_params:>10,}"
        f" params trainable ({pct_model:6.2f}%)\n"
    )

    return model, dora_magnitude_params
