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
from architectures.GLMambaUNet import GLMambaUNet
from architectures.HybridDWTGLMambaUNet import HybridDWTGLMambaUNet
from loaders.LessionSegLoader import get_stroke_segmentation_dataloaders
from loggers.experiment_logger import ExperimentLogger

# Import Modul Pipeline Internal
from train_modules.builder import configure_hybrid_fine_tuning
from train_modules.configs import CONFIG, parse_args
from train_modules.pipeline import run_training_pipeline
from train_modules.utils import extract_pixel_spacings, run_mock_test, sanitize_all_hparams


def main():
    args = parse_args()

    # Override Config dari Argparse CLI
    for key, value in vars(args).items():
        if value is not None:
            CONFIG[key] = value

    if args.target_modules:
        CONFIG["target_modules"] = args.target_modules

    if "3channel" in CONFIG["npz_path"] and CONFIG["in_channels"] == 1:
        CONFIG["in_channels"] = 3
        print("💡 Auto-detected 3-channel dataset! Mengubah in_channels=3.")

    arch = str(CONFIG.get("arch", "hybrid_dwt_glmamba_unet")).lower()
    CONFIG["arch"] = arch
    if arch == "gl_mamba_unet":
        CONFIG["from_scratch"] = True

    if CONFIG.get("from_scratch", False):
        CONFIG["finetune_strategy"] = "full"
        CONFIG["peft_method"] = "none"
        CONFIG["encoder_lr_ratio"] = 1.0
        CONFIG["lr_conv_ratio"] = 1.0
        CONFIG["pretrained_path"] = None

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
        f"🧠 Arch: {CONFIG['arch']} | From Scratch: {CONFIG['from_scratch']} | "
        f"Strategy: {CONFIG['finetune_strategy']} | PEFT: {CONFIG['peft_method']}"
    )
    print(
        f"💡 Base LR: {CONFIG['learning_rate']} | Effective LR (Effective Batch Size"
        f" {effective_bs}): {CONFIG['effective_lr']:.6f} | Encoder LR"
        f" Ratio: {CONFIG['encoder_lr_ratio']}x"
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

    if CONFIG["arch"] == "gl_mamba_unet":
        model = GLMambaUNet(
            in_channels=CONFIG["in_channels"],
            num_classes=CONFIG["num_classes"],
            d_state=CONFIG["mamba_d_state"],
            d_conv=CONFIG["mamba_d_conv"],
            expand=CONFIG["mamba_expand"],
        ).to(device)
        print("🔓 [From Scratch] Menggunakan GL-Mamba UNet murni (tanpa DWT Encoder).")
    else:
        model = HybridDWTGLMambaUNet(
            in_channels=CONFIG["in_channels"],
            num_classes=CONFIG["num_classes"],
            dwt_embed_dim=CONFIG["embed_dim"],
            d_state=CONFIG["mamba_d_state"],
            d_conv=CONFIG["mamba_d_conv"],
            expand=CONFIG["mamba_expand"],
        ).to(device)
        if not CONFIG["from_scratch"]:
            model.load_dwt_pretrained(CONFIG["pretrained_path"])
        else:
            print(
                "🔓 [From Scratch] Melewati load_dwt_pretrained(); "
                "seluruh parameter diinisialisasi acak."
            )

    model, dora_magnitude_params = configure_hybrid_fine_tuning(model, CONFIG)
    model = model.to(device).to(memory_format=torch.channels_last)

    raw_model = model

    clean_hparams = sanitize_all_hparams(CONFIG)
    logger = ExperimentLogger(
        save_dir=f"./logs/{CONFIG['experiment_code']}",
        class_names=class_names,
        hparams=clean_hparams,
    )

    # 6. Sanity Check / Mock Test Forward Pass
    run_mock_test(model, train_loader, device, gpu_eval_transform)

    if args.dry_run:
        print("💡 Mode --dry_run selesai. Program keluar tanpa melakukan pelatihan.")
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

    # 7. Eksekusi Training Pipeline Stage 2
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
