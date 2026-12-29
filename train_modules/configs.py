import argparse

# ==============================================================================
# PRESET MENU ABLASI ARSITEKTUR & FINE-TUNING
# ==============================================================================
ABLATION_PRESETS = {
    "unet_fs": {
        "arch": "standard_unet",
        "from_scratch": True,
        "dwt_finetune_strategy": "none",
        "gl_finetune_strategy": "none",
        "finetune_strategy": "full",
        "peft_method": "none",
    },
    "swin_umamba": {
        "arch": "swin_umamba",
        "from_scratch": False,
        "dwt_finetune_strategy": "none",
        "gl_finetune_strategy": "none",
        "finetune_strategy": "full",
        "peft_method": "none",
    },
    "swin_unetr_fs": {
        "arch": "swin_unetr",
        "from_scratch": True,
        "dwt_finetune_strategy": "none",
        "gl_finetune_strategy": "none",
        "finetune_strategy": "full",
        "peft_method": "none",
    },
    "gl_fs": {
        "arch": "gl_mamba_unet",
        "from_scratch": True,
        "dwt_finetune_strategy": "none",
        "gl_finetune_strategy": "scratch",
        "finetune_strategy": "full",
        "peft_method": "none",
    },
    "hybrid_all_fs": {
        "arch": "hybrid_dwt_glmamba_unet",
        "from_scratch": True,
        "dwt_finetune_strategy": "scratch",
        "gl_finetune_strategy": "scratch",
        "finetune_strategy": "full",
        "peft_method": "none",
    },
    "dwt_peft_gl_fs": {
        "arch": "hybrid_dwt_glmamba_unet",
        "from_scratch": False,
        "dwt_finetune_strategy": "peft",
        "gl_finetune_strategy": "scratch",
        "finetune_strategy": "peft",
    },
    "dwt_fs_gl_peft": {
        "arch": "hybrid_dwt_glmamba_unet",
        "from_scratch": False,
        "dwt_finetune_strategy": "scratch",
        "gl_finetune_strategy": "peft",
        "finetune_strategy": "peft",
    },
    "full_peft": {
        "arch": "hybrid_dwt_glmamba_unet",
        "from_scratch": False,
        "dwt_finetune_strategy": "peft",
        "gl_finetune_strategy": "peft",
        "finetune_strategy": "peft",
    },
}

# ==============================================================================
# DEFAULT CONFIGURATION DICTIONARY
# ==============================================================================
CONFIG = {
    # --------------------------------------------------------------------------
    # 1. Eksperimen & System Config
    # --------------------------------------------------------------------------
    "experiment_code": "mock-run-hybrid-ablation",
    "split_config": "split_80_10_10",
    "seed": 42,
    "num_classes": 2,
    "npz_path": "data/dataset_seg_2ch_224x224_nocrop_ratio_0_5.npz",
    "dwt_pretrained_path": "weights/dwt_best.pth",
    "gl_pretrained_path": "weights/gl_best.pth",
    "vmamba_pretrained_path": "weights/external/vmamba_tiny_e292.pth",
    "pretrained_path": "weights/dwt_best.pth",  # Alias backward-compatible untuk DWT
    "batch_size": 16,
    "eval_batch_size": 16,
    "accumulation_steps": 4,
    "num_workers": 0,
    "img_size": 224,
    "aug_trial": "trial3",  # 'trial1', 'trial2', 'trial3', atau 'trial4'
    # --------------------------------------------------------------------------
    # 2. Menu Ablasi & Fine-Tuning Stage 2 (Per-Cabang)
    # --------------------------------------------------------------------------
    # Pilihan ablation_preset:
    #   - "unet_fs"        : Standard UNet / PlainConvUNet (From Scratch)
    #   - "swin_umamba"    : Swin-UMamba non-dagger (ImageNet-1K VMamba-Tiny, Full FT, global hparams)
    #   - "swin_unetr_fs"  : SwinUNETR MONAI 2D (From Scratch, global hparams)
    #   - "gl_fs"          : GL-Mamba UNet murni (From Scratch)
    #   - "hybrid_all_fs"  : Hybrid DWT-GL-Mamba UNet (All From Scratch)
    #   - "dwt_peft_gl_fs" : DWT (PEFT) + GL (Scratch) + Fusi (Scratch)
    #   - "dwt_fs_gl_peft" : DWT (Scratch) + GL (PEFT) + Fusi (Scratch)
    #   - "full_peft"      : DWT (PEFT) + GL (PEFT) + Fusi (Scratch)
    #   - "custom"         : Setelan manual arch / dwt_finetune_strategy / gl_finetune_strategy
    "ablation_preset": "full_peft",
    "arch": "hybrid_dwt_glmamba_unet",  # 'hybrid_dwt_glmamba_unet', 'gl_mamba_unet', 'standard_unet', 'swin_umamba', atau 'swin_unetr'
    "from_scratch": False,  # True -> semua cabang acak & 1 uniform base_lr group
    "dwt_finetune_strategy": "peft",  # 'scratch', 'peft', 'full', 'selective', 'frozen', 'none'
    "gl_finetune_strategy": "peft",  # 'scratch', 'peft', 'full', 'frozen'
    "finetune_strategy": "peft",  # Legacy mirror untuk kompatibilitas skrip lama
    "unfreeze_final_proj": True,  # Saat GL PEFT: buka final_proj (66 params) di grup 0.20x LR
    "encoder_lr_ratio": 0.2,  # Rasio LR grup Pretrained/PEFT Linear+Head terhadap Effective LR (0.20x)
    "min_lesion_pixels": 10,  # Threshold piksel lesi minimum untuk klasifikasi slice 3-kelas
    # --------------------------------------------------------------------------
    # 3. Arsitektur DWT-Mamba Backbone
    # --------------------------------------------------------------------------
    "in_channels": 1,
    "embed_dim": 256,
    "depth": 3,
    "mamba_d_state": 16,
    "mamba_d_conv": 4,
    "mamba_expand": 2,
    "se_reduction": 16,
    "mb_gsf_reduction": 4,
    "latent_dim": 128,
    "proj_dim": 256,
    # --------------------------------------------------------------------------
    # 4. Konfigurasi PEFT (ProDiaL / LoRA / DoRA / CoLoRA)
    # --------------------------------------------------------------------------
    "peft_method": "prodial",  # 'lora', 'dora', 'prodial', 'colora', 'full', atau 'none'
    "use_colora_for_conv": True,  # Dual-Track PEFT: aktifkan CoLoRA pada Conv2d cabang PEFT
    "adaptive_prodial": True,  # Fallback global/legacy jika flag per-cabang tidak disetel
    "adaptive_prodial_dwt": False,  # DWT seragam (128/256) -> statis r_b=128, r_eps=32
    "adaptive_prodial_gl": True,  # GL hierarkis (32/64/128/256) -> adaptif wajib
    "target_modules": ["in_proj", "out_proj"],
    "gl_target_modules": ["in_proj", "out_proj"],
    "lora_r": 32,
    "lora_alpha": 64,
    "lora_dropout": 0.0,
    "prodial_r_eps": 32,
    "prodial_r_b": 128,
    # --------------------------------------------------------------------------
    # 5. Konfigurasi Loss Function (Dinamis)
    # --------------------------------------------------------------------------
    "loss_type": "tversky+ce",  # 'dice+ce', 'tversky+ce', 'tversky+focal', 'dice+gsl', 'tversky+gsl'
    "is_generalized": True,
    "is_piecewise": False,  # Toggle piecewise masking channel/slice kosong (default False = pertahankan ablasi lama)
    "use_class_weights": False,  # Pembobotan kelas piksel statis
    "weight_mode": "median",  # Pilihan: ['dbce', 'cdw', 'raw', 'median', 'cui_cb']
    "weight_beta": 0.9999,  # Effective Number of Samples (Cui et al., 2019)
    "tversky_alpha": 0.2,  # Hyperparameter Tversky Loss
    "tversky_beta": 0.8,
    "focal_gamma": 2.0,  # Hyperparameter Focal Loss (Lin et al., 2017)
    "compound_weight_a": 1.0,  # Bobot komponen loss pertama
    "compound_weight_b": 1.0,  # Bobot komponen loss kedua
    # --------------------------------------------------------------------------
    # 6. Konfigurasi Optimizer & Pelatihan
    # --------------------------------------------------------------------------
    "optimizer": "AdamW",
    "learning_rate": 5e-4,
    "effective_lr": 5e-4,
    "lr_conv_ratio": 0.2,  # Rasio LR layer Conv CoLoRA terhadap grup PEFT Linear (0.20 * 0.20 = 0.04x)
    "weight_decay": 1e-3,
    "max_epochs": 150,
    "warmup_epochs": 15,
    "early_stop_patience": 25,
    "early_stop_delta": 0.000,
}


def resolve_ablation_config(config: dict, cli_args=None) -> dict:
    """
    Menyelaraskan `ablation_preset`, strategi per-cabang (DWT & GL),
    flag backward-compatible (`--arch`, `--from_scratch`, `--finetune_strategy`,
    `--pretrained_path`), serta konsistensi rasio LR.
    """
    cli_dict = vars(cli_args) if cli_args is not None else {}

    # 1. Terapkan override non-preset dari CLI terlebih dahulu
    preset_controlled_keys = {
        "ablation_preset",
        "arch",
        "from_scratch",
        "dwt_finetune_strategy",
        "gl_finetune_strategy",
        "finetune_strategy",
    }
    for key, value in cli_dict.items():
        if value is not None and key not in preset_controlled_keys:
            config[key] = value

    # Sinkronisasi fallback --adaptive_prodial ke flag per-cabang bila tidak di-override eksplisit
    if cli_dict.get("adaptive_prodial") is not None:
        if cli_dict.get("adaptive_prodial_dwt") is None:
            config["adaptive_prodial_dwt"] = cli_dict["adaptive_prodial"]
        if cli_dict.get("adaptive_prodial_gl") is None:
            config["adaptive_prodial_gl"] = cli_dict["adaptive_prodial"]

    # Sinkronisasi alias pretrained_path -> dwt_pretrained_path bila CLI mengisi pretrained_path
    if cli_dict.get("pretrained_path") is not None and cli_dict.get("dwt_pretrained_path") is None:
        config["dwt_pretrained_path"] = cli_dict["pretrained_path"]
    elif cli_dict.get("dwt_pretrained_path") is not None:
        config["pretrained_path"] = cli_dict["dwt_pretrained_path"]

    # 2. Tentukan apakah user memanggil preset eksplisit atau override manual/legacy
    cli_preset = cli_dict.get("ablation_preset")
    has_manual_branch_cli = any(
        cli_dict.get(k) is not None
        for k in ("arch", "from_scratch", "dwt_finetune_strategy", "gl_finetune_strategy", "finetune_strategy")
    )

    if cli_preset is not None:
        active_preset = str(cli_preset).lower()
    elif has_manual_branch_cli:
        active_preset = "custom"
    else:
        active_preset = str(config.get("ablation_preset") or "custom").lower()

    if active_preset != "custom":
        if active_preset not in ABLATION_PRESETS:
            raise ValueError(
                f"ablation_preset '{active_preset}' tidak dikenal. "
                f"Pilihan valid: {list(ABLATION_PRESETS.keys()) + ['custom']}"
            )
        preset_vals = ABLATION_PRESETS[active_preset]
        for k, v in preset_vals.items():
            # Jangan menimpa --peft_method eksplisit bila preset tidak memaksa 'none'
            if k == "peft_method" and cli_dict.get("peft_method") is not None and v != "none":
                continue
            config[k] = v
        config["ablation_preset"] = active_preset

        # Izinkan fine-grained override jika user tetap meneruskan argumen cabang bersama preset
        for k in ("arch", "from_scratch", "dwt_finetune_strategy", "gl_finetune_strategy", "finetune_strategy"):
            if cli_dict.get(k) is not None:
                config[k] = cli_dict[k]
    else:
        config["ablation_preset"] = "custom"
        for k in ("arch", "from_scratch", "dwt_finetune_strategy", "gl_finetune_strategy", "finetune_strategy"):
            if cli_dict.get(k) is not None:
                config[k] = cli_dict[k]

        # Jika legacy CLI memakai --finetune_strategy tanpa --dwt_finetune_strategy
        if cli_dict.get("finetune_strategy") is not None and cli_dict.get("dwt_finetune_strategy") is None:
            config["dwt_finetune_strategy"] = str(cli_dict["finetune_strategy"]).lower()
            if cli_dict.get("gl_finetune_strategy") is None:
                config["gl_finetune_strategy"] = "scratch"

    # 3. Normalisasi konsistensi arsitektur & flag cabang
    arch = str(config.get("arch", "hybrid_dwt_glmamba_unet")).lower()
    config["arch"] = arch

    if arch == "swin_umamba":
        config["dwt_finetune_strategy"] = "none"
        config["gl_finetune_strategy"] = "none"
        config["finetune_strategy"] = "full"
        config["peft_method"] = "none"
        config["dwt_pretrained_path"] = None
        config["gl_pretrained_path"] = None
        config["pretrained_path"] = None
        config["encoder_lr_ratio"] = 1.0
        config["lr_conv_ratio"] = 1.0
        if bool(config.get("from_scratch", False)):
            config["from_scratch"] = True
            config["vmamba_pretrained_path"] = None
        else:
            config["from_scratch"] = False
            config["vmamba_pretrained_path"] = (
                config.get("vmamba_pretrained_path")
                or "weights/external/vmamba_tiny_e292.pth"
            )
        return config

    if arch in ("gl_mamba_unet", "standard_unet", "swin_unetr"):
        config["from_scratch"] = True
        config["dwt_finetune_strategy"] = "none"
        config["gl_finetune_strategy"] = "scratch" if arch == "gl_mamba_unet" else "none"
        config["finetune_strategy"] = "full"
        config["peft_method"] = "none"
        config["dwt_pretrained_path"] = None
        config["gl_pretrained_path"] = None
        config["pretrained_path"] = None
        config["encoder_lr_ratio"] = 1.0
        config["lr_conv_ratio"] = 1.0
        return config

    if bool(config.get("from_scratch", False)):
        config["dwt_finetune_strategy"] = "scratch"
        config["gl_finetune_strategy"] = "scratch"
        config["finetune_strategy"] = "full"
        config["peft_method"] = "none"
        config["dwt_pretrained_path"] = None
        config["gl_pretrained_path"] = None
        config["pretrained_path"] = None
        config["encoder_lr_ratio"] = 1.0
        config["lr_conv_ratio"] = 1.0
        return config

    dwt_strat = str(config.get("dwt_finetune_strategy", "peft")).lower()
    gl_strat = str(config.get("gl_finetune_strategy", "scratch")).lower()
    config["dwt_finetune_strategy"] = dwt_strat
    config["gl_finetune_strategy"] = gl_strat

    if dwt_strat == "scratch" and gl_strat == "scratch":
        config["from_scratch"] = True
        config["finetune_strategy"] = "full"
        config["peft_method"] = "none"
        config["dwt_pretrained_path"] = None
        config["gl_pretrained_path"] = None
        config["pretrained_path"] = None
        config["encoder_lr_ratio"] = 1.0
        config["lr_conv_ratio"] = 1.0
    else:
        config["from_scratch"] = False
        if dwt_strat == "peft" or gl_strat == "peft":
            config["finetune_strategy"] = "peft"
            if str(config.get("peft_method", "none")).lower() in ("", "none", "full"):
                config["peft_method"] = "prodial"
        else:
            config["finetune_strategy"] = dwt_strat if dwt_strat != "scratch" else gl_strat

        if dwt_strat == "scratch":
            config["dwt_pretrained_path"] = None
            config["pretrained_path"] = None
        else:
            config["pretrained_path"] = config.get("dwt_pretrained_path")

        if gl_strat == "scratch":
            config["gl_pretrained_path"] = None

    return config


# ==============================================================================
# ARGPARSE CLI PARSER
# ==============================================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Stage 2 Hybrid DWT-GLMamba UNet Segmentation & Dual-Branch PEFT Ablation Pipeline"
        )
    )

    # 1. Dataset & System Arguments
    parser.add_argument(
        "--experiment_code", type=str, default=None
    )
    parser.add_argument(
        "--split_config",
        type=str,
        default=None,
        help="Skema dataset split (misal: split_80_10_10, split_70_15_15)",
    )
    parser.add_argument("--npz_path", type=str, default=None)
    parser.add_argument(
        "--pretrained_path",
        type=str,
        default=None,
        help="Alias legacy untuk --dwt_pretrained_path",
    )
    parser.add_argument(
        "--dwt_pretrained_path",
        type=str,
        default=None,
        help="Path checkpoint pretrained DWT-Mamba (default: weights/dwt_best.pth)",
    )
    parser.add_argument(
        "--gl_pretrained_path",
        type=str,
        default=None,
        help="Path checkpoint pretrained GL-Mamba UNet (default: weights/gl_best.pth)",
    )
    parser.add_argument(
        "--vmamba_pretrained_path",
        type=str,
        default=None,
        help="Path checkpoint pretrained VMamba-Tiny untuk Swin-UMamba (default: weights/external/vmamba_tiny_e292.pth)",
    )
    parser.add_argument(
        "--in_channels",
        type=int,
        default=None,
        choices=[1, 3],
    )
    parser.add_argument(
        "--img_size",
        type=int,
        default=None,
        help="Ukuran resolusi citra input (224, 384, 512)",
    )
    parser.add_argument(
        "--aug_trial",
        type=str,
        default=None,
        choices=["trial1", "trial2", "trial3", "trial4"],
        help="Skema matriks augmentasi (Trial 1 = legacy, Trial 2-4 = fixed)",
    )

    # 2. Menu Ablasi & Strategi Per-Cabang
    parser.add_argument(
        "--ablation_preset",
        type=str,
        default=None,
        choices=list(ABLATION_PRESETS.keys()) + ["custom"],
        help=(
            "Menu cepat ablasi: unet_fs | swin_umamba | swin_unetr_fs | gl_fs | hybrid_all_fs | "
            "dwt_peft_gl_fs | dwt_fs_gl_peft | full_peft | custom"
        ),
    )
    parser.add_argument(
        "--arch",
        type=str,
        default=None,
        choices=["hybrid_dwt_glmamba_unet", "gl_mamba_unet", "standard_unet", "swin_umamba", "swin_unetr"],
        help="Pilihan arsitektur segmentasi: hybrid_dwt_glmamba_unet, gl_mamba_unet, standard_unet, swin_umamba, atau swin_unetr",
    )
    parser.add_argument(
        "--from_scratch",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Latih seluruh parameter dari acak (tanpa bobot pretrained & 1 group base_lr seragam)",
    )
    parser.add_argument(
        "--finetune_strategy",
        type=str,
        default=None,
        choices=["full", "selective", "peft", "frozen"],
        help="Alias legacy strategi fine-tuning pada DWT Encoder",
    )
    parser.add_argument(
        "--dwt_finetune_strategy",
        type=str,
        default=None,
        choices=["scratch", "peft", "full", "selective", "frozen", "none"],
        help="Strategi pelatihan cabang DWT Encoder",
    )
    parser.add_argument(
        "--gl_finetune_strategy",
        type=str,
        default=None,
        choices=["scratch", "peft", "full", "frozen"],
        help="Strategi pelatihan cabang GL-Mamba UNet",
    )
    parser.add_argument(
        "--unfreeze_final_proj",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Saat GL PEFT aktif: buka layer final_proj (1x1 head) agar ikut beradaptasi",
    )
    parser.add_argument(
        "--encoder_lr_ratio",
        type=float,
        default=None,
        help="Rasio Learning Rate grup Pretrained/PEFT Linear+Head terhadap Effective LR",
    )
    parser.add_argument(
        "--min_lesion_pixels",
        type=int,
        default=None,
        help="Threshold piksel lesi minimum untuk klaim slice positif lesi",
    )

    # 3. Training & Batch Size Arguments
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument("--accumulation_steps", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--max_epochs", type=int, default=None)
    parser.add_argument("--warmup_epochs", type=int, default=None)
    parser.add_argument(
        "--early_stop_patience",
        type=int,
        default=None,
        help="Patience counter untuk early stopping berbasis val_mean_dsc",
    )
    parser.add_argument(
        "--early_stop_delta",
        type=float,
        default=None,
        help="Ambang batas minimum perbaikan val_mean_dsc",
    )

    # 4. Hyperparameters Optimization
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument(
        "--lr_conv_ratio",
        type=float,
        default=None,
        help="Rasio Learning Rate layer Conv CoLoRA terhadap grup PEFT Linear",
    )
    parser.add_argument("--weight_decay", type=float, default=None)

    # 5. PEFT Arguments
    parser.add_argument(
        "--peft_method",
        type=str,
        default=None,
        choices=["lora", "dora", "prodial", "colora", "full", "none"],
    )
    parser.add_argument(
        "--use_colora_for_conv",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Aktifkan Track CoLoRA untuk Conv2d pada cabang PEFT",
    )
    parser.add_argument(
        "--adaptive_prodial",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Fallback global adaptive ProDiaL (di-override oleh flag per-cabang jika diisi)",
    )
    parser.add_argument(
        "--adaptive_prodial_dwt",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Mode adaptif ProDiaL khusus cabang DWT-Mamba (default config: False)",
    )
    parser.add_argument(
        "--adaptive_prodial_gl",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Mode adaptif ProDiaL khusus cabang GL-Mamba UNet (default config: True)",
    )
    parser.add_argument("--lora_r", type=int, default=None)
    parser.add_argument("--lora_alpha", type=int, default=None)
    parser.add_argument("--lora_dropout", type=float, default=None)
    parser.add_argument("--prodial_r_eps", type=int, default=None)
    parser.add_argument("--prodial_r_b", type=int, default=None)
    parser.add_argument("--target_modules", nargs="+", default=None)
    parser.add_argument("--gl_target_modules", nargs="+", default=None)

    # 6. Loss Function Arguments
    parser.add_argument(
        "--loss_type",
        type=str,
        default=None,
        help=(
            "Fungsi loss (misal: dice+ce, dice+wce, tversky+ce, tversky+focal,"
            " dice+gsl)"
        ),
    )
    parser.add_argument(
        "--use_class_weights",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Gunakan pembobotan kelas piksel statis",
    )
    parser.add_argument(
        "--is_generalized",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Gunakan Generalized Dice/Tversky Loss berbasis volume",
    )
    parser.add_argument(
        "--is_piecewise",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Aktifkan skema piecewise (masking channel/slice kosong) pada Generalized Dice/Tversky Loss",
    )
    parser.add_argument(
        "--weight_mode",
        type=str,
        default=None,
        choices=["median", "cui_cb", "cdw", "dbce"],
        help="Skema pembobotan piksel berdasarkan 4 literatur utama",
    )
    parser.add_argument("--weight_beta", type=float, default=None)
    parser.add_argument("--tversky_alpha", type=float, default=None)
    parser.add_argument("--tversky_beta", type=float, default=None)
    parser.add_argument("--focal_gamma", type=float, default=None)
    parser.add_argument("--compound_weight_a", type=float, default=None)
    parser.add_argument("--compound_weight_b", type=float, default=None)

    # Mode Sanity Check
    parser.add_argument("--dry_run", action="store_true")

    return parser.parse_args()
