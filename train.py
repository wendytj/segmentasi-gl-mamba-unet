import gc
import os
import random
import warnings
import numpy as np
import torch
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch._dynamo.config.suppress_errors = True  # type: ignore

# Patch Mamba / Triton
from architectures.patcher import apply_mamba_patch

apply_mamba_patch()

# Import Arsitektur & Loaders
from architectures.ablation.StandardUNet import StandardUNet
from architectures.GLMambaUNet import GLMambaUNet
from architectures.HybridDWTGLMambaUNet import HybridDWTGLMambaUNet
from loaders.LessionSegLoader import get_stroke_segmentation_dataloaders
from loggers.experiment_logger import ExperimentLogger

# Import Modul Pipeline Internal
from train_modules.builder import configure_hybrid_fine_tuning
from train_modules.configs import CONFIG, parse_args, resolve_ablation_config
from train_modules.pipeline import run_training_pipeline
from train_modules.utils import (
    extract_pixel_spacings,
    run_mock_test,
    sanitize_all_hparams,
)


def main():
    args = parse_args()

    # Resolusi Preset Ablasi & Override CLI (Backward-Compatible)
    resolve_ablation_config(CONFIG, cli_args=args)

    if "3channel" in CONFIG["npz_path"] and CONFIG["in_channels"] == 1:
        CONFIG["in_channels"] = 3
        print("💡 Auto-detected 3-channel dataset! Mengubah in_channels=3.")

    # Hitung Effective LR berdasarkan Batch Size
    effective_bs = CONFIG["batch_size"] * CONFIG["accumulation_steps"]
    CONFIG["effective_lr"] = CONFIG["learning_rate"] * (effective_bs / 16) ** 0.5

    # Seed Reproducibility
    torch.manual_seed(CONFIG["seed"])
    torch.cuda.manual_seed_all(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])
    random.seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Memulai Eksekusi pada Perangkat: {device}")
    print(
        f"🧠 Preset: {CONFIG['ablation_preset']} | Arch: {CONFIG['arch']} | "
        f"DWT: {CONFIG['dwt_finetune_strategy']} | GL: {CONFIG['gl_finetune_strategy']} | "
        f"PEFT: {CONFIG['peft_method']}"
    )
    print(
        f"💡 Base LR: {CONFIG['learning_rate']} | Effective LR (Effective Batch Size"
        f" {effective_bs}): {CONFIG['effective_lr']:.6f} | PEFT Lin Ratio:"
        f" {CONFIG['encoder_lr_ratio']}x | PEFT Conv Ratio:"
        f" {CONFIG['encoder_lr_ratio'] * CONFIG['lr_conv_ratio']:.2f}x"
    )
    print(
        f"⏱️  Epochs: {CONFIG['max_epochs']} | Warmup: {CONFIG['warmup_epochs']} | "
        f"Patience: {CONFIG['early_stop_patience']} | Loss: {CONFIG['loss_type']}"
    )

    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16)  # type: ignore

    # 1. Load Data Loaders
    loader_output = get_stroke_segmentation_dataloaders(
        npz_path=CONFIG["npz_path"],
        config=CONFIG.get("split_config", "split_80_10_10"),
        batch_size=CONFIG["batch_size"],
        eval_batch_size=CONFIG["eval_batch_size"],
        num_workers=CONFIG["num_workers"],
        loss_type=CONFIG["loss_type"],
        aug_trial=CONFIG["aug_trial"],
    )

    (
        train_loader,
        val_loader,
        test_loader,
        gpu_train_transform,
        gpu_eval_transform,
    ) = loader_output

    train_eval_loader = DataLoader(
        train_loader.dataset,
        batch_size=CONFIG["eval_batch_size"],
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        pin_memory=True,
    )

    class_names = ["Ischemia", "Bleeding"]

    # 2. Inisialisasi Arsitektur & Pemuatan Bobot Pretrained Per-Cabang
    if CONFIG["arch"] == "gl_mamba_unet":
        model = GLMambaUNet(
            in_channels=CONFIG["in_channels"],
            num_classes=CONFIG["num_classes"],
            d_state=CONFIG["mamba_d_state"],
            d_conv=CONFIG["mamba_d_conv"],
            expand=CONFIG["mamba_expand"],
        ).to(device)
        print("🔓 [From Scratch] Menggunakan GL-Mamba UNet murni (tanpa DWT Encoder).")
    elif CONFIG["arch"] == "standard_unet":
        model = StandardUNet(
            in_channels=CONFIG["in_channels"],
            num_classes=CONFIG["num_classes"],
        ).to(device)
        print("🔓 [From Scratch] Menggunakan Standard UNet (PlainConvUNet).")
    elif CONFIG["arch"] == "swin_umamba":
        from architectures.ablation.SwinUMamba import (
            SwinUMamba,
            load_pretrained_ckpt,
        )

        model = SwinUMamba(
            in_chans=CONFIG["in_channels"],
            out_chans=CONFIG["num_classes"],
            feat_size=[48, 96, 192, 384, 768],
            hidden_size=768,
            drop_path_rate=0.2,
            deep_supervision=False,
        ).to(device)
        if bool(CONFIG.get("from_scratch", False)):
            print(
                "🔓 [From Scratch] Menggunakan Swin-UMamba (non-dagger, tanpa bobot VMamba)."
            )
        else:
            vmamba_ckpt = CONFIG.get("vmamba_pretrained_path")
            if not vmamba_ckpt or not os.path.exists(vmamba_ckpt):
                raise FileNotFoundError(
                    f"❌ Bobot pretrained VMamba-Tiny tidak ditemukan: {vmamba_ckpt}\n"
                    "   Jalankan: python download_vmamba_weights.py --output weights/external/vmamba_tiny_e292.pth"
                )
            model = load_pretrained_ckpt(model, ckpt_path=vmamba_ckpt)
            model = model.to(device)
            print(
                f"🔓 [ImageNet-1K Pretrained] Menggunakan Swin-UMamba (non-dagger) + {vmamba_ckpt}."
            )
    elif CONFIG["arch"] == "swin_unetr":
        from architectures.ablation.SwinUNETR import SwinUNETR

        model = SwinUNETR(
            in_channels=CONFIG["in_channels"],
            num_classes=CONFIG["num_classes"],
        ).to(device)
        print("🔓 [From Scratch] Menggunakan SwinUNETR (MONAI 2D).")
    else:
        model = HybridDWTGLMambaUNet(
            in_channels=CONFIG["in_channels"],
            num_classes=CONFIG["num_classes"],
            dwt_embed_dim=CONFIG["embed_dim"],
            d_state=CONFIG["mamba_d_state"],
            d_conv=CONFIG["mamba_d_conv"],
            expand=CONFIG["mamba_expand"],
        ).to(device)

        dwt_strat = CONFIG["dwt_finetune_strategy"]
        gl_strat = CONFIG["gl_finetune_strategy"]

        # Cabang DWT
        if dwt_strat != "scratch":
            dwt_ckpt = CONFIG.get("dwt_pretrained_path") or CONFIG.get("pretrained_path")
            if not dwt_ckpt or not os.path.exists(dwt_ckpt):
                raise FileNotFoundError(
                    f"❌ Bobot pretrained DWT tidak ditemukan: {dwt_ckpt}"
                )
            model.load_dwt_pretrained(dwt_ckpt)
        else:
            print("🔓 [DWT Encoder] Diinisialisasi acak (From Scratch).")

        # Cabang GL-Mamba UNet
        if gl_strat != "scratch":
            gl_ckpt = CONFIG.get("gl_pretrained_path")
            if not gl_ckpt or not os.path.exists(gl_ckpt):
                raise FileNotFoundError(
                    f"❌ Bobot pretrained GL-Mamba UNet tidak ditemukan: {gl_ckpt}"
                )
            model.load_gl_pretrained(gl_ckpt, load_final_proj=True)
        else:
            print("🔓 [GL-Mamba UNet] Diinisialisasi acak (From Scratch).")

        print("🔓 [Fusion Bridge] fuse_sk1..3 diinisialisasi acak (From Scratch).")

    # 3. Konfigurasi Freeze / Dual-Track PEFT Per-Cabang
    model, dora_magnitude_params = configure_hybrid_fine_tuning(model, CONFIG)
    model = model.to(device).to(memory_format=torch.channels_last)

    raw_model = model

    clean_hparams = sanitize_all_hparams(CONFIG)
    logger = ExperimentLogger(
        save_dir=f"./logs/{CONFIG['experiment_code']}",
        class_names=class_names,
        hparams=clean_hparams,
    )

    # 4. Sanity Check / Mock Test Forward Pass
    run_mock_test(model, train_loader, device, gpu_eval_transform)

    if args.dry_run:
        from train_modules.pipeline import build_optimizer_and_scheduler

        print("🔎 [Dry-Run] Memverifikasi pembentukan Optimizer & Scheduler...")
        build_optimizer_and_scheduler(model, CONFIG, dora_magnitude_params)
        print("💡 Mode --dry_run selesai. Model, Optimizer, dan Scheduler terverifikasi!")
        return

    gc.collect()
    torch.cuda.empty_cache()

    loaders = (train_loader, val_loader, test_loader)
    transforms = (gpu_train_transform, gpu_eval_transform)
    amp_params = (amp_dtype, use_bf16, scaler)

    pixel_spacings = extract_pixel_spacings(
        npz_path=CONFIG["npz_path"],
        split_config=CONFIG.get("split_config", "split_80_10_10"),
        fold_idx=0,
    )

    # 5. Eksekusi Training Pipeline Stage 2
    run_training_pipeline(
        model=model,
        raw_model=raw_model,
        loaders=loaders,
        transforms=transforms,
        amp_params=amp_params,
        logger=logger,
        device=device,
        train_eval_loader=train_eval_loader,
        dora_magnitude_params=dora_magnitude_params,
        pixel_spacings=pixel_spacings,
    )


if __name__ == "__main__":
    main()
