import gc
import json
import os
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from architectures.HybridDWTGLMambaUNet import HybridDWTGLMambaUNet
from fine_tuning.CoLoRA import CoLoRAConv2d
from fine_tuning.peft_wrapper import DWT_CONV_TARGET_MODULES, GL_CONV_TARGET_MODULES
from train_modules.configs import CONFIG
from train_modules.loss import build_loss_criterion, compute_class_weights
from train_modules.trainer import evaluate, train_one_epoch
from train_modules.utils import safe_atomic_save


def _collect_colora_param_ids(module) -> set:
    """Mengumpulkan id seluruh parameter aktif milik CoLoRAConv2d (depthwise & pointwise)."""
    ids = set()
    for m in module.modules():
        if isinstance(m, CoLoRAConv2d):
            for p in m.depthwise.parameters():
                ids.add(id(p))
            for p in m.pointwise.parameters():
                ids.add(id(p))
    return ids


def _build_scheduler_option_a(optimizer, base_lr: float, warmup_epochs: int, max_epochs: int):
    """
    Opsi A (Scheduler-Identical dengan final-run):
    LinearLR warmup (0.1x -> 1.0x) + CosineAnnealingLR (eta_min = base_lr * 0.01).
    """
    t_max = max(1, int(max_epochs) - int(warmup_epochs))
    if warmup_epochs <= 0:
        return CosineAnnealingLR(optimizer, T_max=max(1, int(max_epochs)), eta_min=base_lr * 0.01)

    scheduler_warmup = LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
    )
    scheduler_decay = CosineAnnealingLR(
        optimizer, T_max=t_max, eta_min=base_lr * 0.01
    )
    return SequentialLR(
        optimizer,
        schedulers=[scheduler_warmup, scheduler_decay],
        milestones=[warmup_epochs],
    )


def build_optimizer_and_scheduler(
    model, config, dora_magnitude_params=None
):
    """
    Membentuk AdamW Optimizer & Scheduler (Opsi A):
    - Mode All From Scratch (GL-FS / Hybrid All-FS): 1 group seragam (base_lr 1.00x).
    - Mode Hybrid Pretrained/PEFT (DWT-PEFT+GL-FS, DWT-FS+GL-PEFT, Full-PEFT):
        * Group 1 (1.00x) : Seluruh modul From Scratch (selalu mencakup fuse_sk1..3
                            + cabang yang bertipe 'scratch').
        * Group 2 (0.20x) : Adaptor PEFT Linear/SSM (ProDiaL/LoRA/DoRA) + head aktif
                            (final_proj bila dibuka) pada cabang Pretrained.
        * Group 3 (0.04x) : Adaptor PEFT Conv2d (CoLoRA) / Conv pretrained pada cabang Pretrained.
        * Group 4 (0.20x, WD=0.0) : DoRA magnitude vector (khusus metode DoRA).
    """
    base_lr = float(config["effective_lr"])
    encoder_lr_ratio = float(config["encoder_lr_ratio"])
    lr_conv_ratio = float(config["lr_conv_ratio"])
    weight_decay = float(config["weight_decay"])
    arch = str(config.get("arch", "hybrid_dwt_glmamba_unet")).lower()
    from_scratch = bool(config.get("from_scratch", False)) or arch in ("gl_mamba_unet", "standard_unet", "swin_unetr")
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
    peft_method = str(config.get("peft_method", "none")).upper()
    warmup_epochs = int(config["warmup_epochs"])
    max_epochs = int(config["max_epochs"])

    # ==========================================================================
    # MODE ALL FROM SCRATCH (1 Uniform Parameter Group)
    # ==========================================================================
    if (
        from_scratch
        or not hasattr(model, "dwt_encoder")
        or (dwt_strategy == "scratch" and gl_strategy == "scratch")
    ):
        all_params = [p for p in model.parameters() if p.requires_grad]
        all_count = sum(p.numel() for p in all_params)
        optimizer_grouped_parameters = [
            {
                "params": all_params,
                "lr": base_lr,
                "weight_decay": weight_decay,
                "name": "all_from_scratch",
            }
        ]
        optimizer = optim.AdamW(optimizer_grouped_parameters, eps=1e-6)
        if arch == "swin_umamba" and not from_scratch:
            print("⚙️ [Swin-UMamba Full Fine-Tuning AdamW Optimizer Setup]")
            grp_label = "All Parameters (Full FT, Uniform)"
        else:
            print("⚙️ [From Scratch AdamW Optimizer Setup]")
            grp_label = "All Parameters (From Scratch)"
        print(
            " 🎯 Total Parameter Dilatih (Optimized):"
            f" {all_count:,} params across 1 uniform group"
        )
        print(
            f" └─ 1. {grp_label:<33s}: {len(all_params):>3d} tensors |"
            f" {all_count:>10,} params | LR: {base_lr:.6f} (1.00x)"
        )
        scheduler = _build_scheduler_option_a(
            optimizer, base_lr=base_lr, warmup_epochs=warmup_epochs, max_epochs=max_epochs
        )
        return optimizer, scheduler

    # ==========================================================================
    # MODE DIFFERENTIAL LR (DWT-PEFT+GL-FS | DWT-FS+GL-PEFT | FULL-PEFT)
    # ==========================================================================
    peft_linear_lr = base_lr * encoder_lr_ratio
    peft_conv_lr = peft_linear_lr * lr_conv_ratio

    dora_mag_list = list(dora_magnitude_params) if dora_magnitude_params else []
    dora_mag_ids = {id(p) for p in dora_mag_list}
    colora_param_ids = _collect_colora_param_ids(model)

    scratch_params = []
    peft_linear_params = []
    peft_conv_params = []
    seen_ids = set(dora_mag_ids)

    def _add_unique(bucket, param):
        pid = id(param)
        if pid in seen_ids:
            return
        seen_ids.add(pid)
        bucket.append(param)

    # 1. FUSION BRIDGE (SELALU FROM SCRATCH -> 1.00x)
    scratch_parts = ["Fusion"]
    for attr_name in HybridDWTGLMambaUNet.FUSION_MODULE_NAMES:
        if not hasattr(model, attr_name):
            continue
        for param in getattr(model, attr_name).parameters():
            if param.requires_grad:
                _add_unique(scratch_params, param)

    # 2. CABANG DWT ENCODER
    peft_branches = []
    if dwt_strategy == "scratch":
        scratch_parts.insert(0, "DWT")
        for param in model.dwt_encoder.parameters():
            if param.requires_grad:
                _add_unique(scratch_params, param)
    elif dwt_strategy != "frozen":
        peft_branches.append("DWT")
        for name, param in model.dwt_encoder.named_parameters():
            if not param.requires_grad or id(param) in dora_mag_ids:
                continue
            is_conv = (id(param) in colora_param_ids) or (
                dwt_strategy != "peft"
                and any(k in name for k in DWT_CONV_TARGET_MODULES)
            )
            if is_conv:
                _add_unique(peft_conv_params, param)
            else:
                _add_unique(peft_linear_params, param)

    # 3. CABANG GL-MAMBA UNET
    if gl_strategy == "scratch":
        scratch_parts.insert(0, "GL+UNet")
        for attr_name in HybridDWTGLMambaUNet.GL_MODULE_NAMES:
            if not hasattr(model, attr_name):
                continue
            for param in getattr(model, attr_name).parameters():
                if param.requires_grad:
                    _add_unique(scratch_params, param)
    elif gl_strategy != "frozen":
        peft_branches.append("GL")
        for attr_name in HybridDWTGLMambaUNet.GL_MODULE_NAMES:
            if not hasattr(model, attr_name):
                continue
            submod = getattr(model, attr_name)
            for name, param in submod.named_parameters():
                if not param.requires_grad or id(param) in dora_mag_ids:
                    continue
                full_name = f"{attr_name}.{name}" if name else attr_name
                if attr_name == "final_proj":
                    # Jika final_proj dibungkus CoLoRA -> grup Conv (0.04x); jika unfrozen head -> grup Linear/Head (0.20x)
                    if id(param) in colora_param_ids:
                        _add_unique(peft_conv_params, param)
                    else:
                        _add_unique(peft_linear_params, param)
                    continue
                is_conv = (id(param) in colora_param_ids) or (
                    gl_strategy != "peft"
                    and any(k in full_name for k in GL_CONV_TARGET_MODULES)
                )
                if is_conv:
                    _add_unique(peft_conv_params, param)
                else:
                    _add_unique(peft_linear_params, param)

    # 4. VALIDASI INTEGRITAS: PASTIKAN 100% PARAMETER AKTIF MASUK OPTIMIZER
    expected_trainable_ids = {
        id(p) for p in model.parameters() if p.requires_grad
    }
    missing_from_opt = expected_trainable_ids - seen_ids
    if missing_from_opt:
        missing_names = [
            n for n, p in model.named_parameters() if id(p) in missing_from_opt
        ]
        raise RuntimeError(
            f"🚨 Terdapat {len(missing_from_opt)} tensor trainable yang tidak masuk optimizer: "
            f"{missing_names[:5]}"
        )

    # 5. PEMBENTUKAN PARAMETER GROUPS ADAMW
    optimizer_grouped_parameters = []
    group_summary = []
    branch_tag = "+".join(peft_branches) if peft_branches else "NONE"
    scratch_tag = " + ".join(scratch_parts)

    # Group 1: Scratch Components (1.00x LR)
    if scratch_params:
        scratch_count = sum(p.numel() for p in scratch_params)
        optimizer_grouped_parameters.append(
            {
                "params": scratch_params,
                "lr": base_lr,
                "weight_decay": weight_decay,
                "name": "scratch_components",
            }
        )
        group_summary.append(
            (
                f"1. Scratch ({scratch_tag})",
                len(scratch_params),
                scratch_count,
                base_lr,
                "1.00x",
            )
        )

    # Group 2: Pretrained / PEFT Linear + Head (0.20x LR)
    if peft_linear_params:
        g2_count = sum(p.numel() for p in peft_linear_params)
        has_head = (gl_strategy == "peft" and bool(config.get("unfreeze_final_proj", True)))
        g2_suffix = "Linear+Head" if has_head else "Linear/SSM"
        g2_mode = peft_method if (dwt_strategy == "peft" or gl_strategy == "peft") else "FT"
        optimizer_grouped_parameters.append(
            {
                "params": peft_linear_params,
                "lr": peft_linear_lr,
                "weight_decay": weight_decay,
                "name": "pretrained_peft_linear",
            }
        )
        group_summary.append(
            (
                f"2. [{branch_tag}] PEFT {g2_suffix} ({g2_mode})",
                len(peft_linear_params),
                g2_count,
                peft_linear_lr,
                f"{encoder_lr_ratio:.2f}x",
            )
        )

    # Group 3: Pretrained / PEFT Conv2d / CoLoRA (0.04x LR)
    if peft_conv_params:
        g3_count = sum(p.numel() for p in peft_conv_params)
        g3_mode = "CoLoRA" if (dwt_strategy == "peft" or gl_strategy == "peft") else "FT"
        optimizer_grouped_parameters.append(
            {
                "params": peft_conv_params,
                "lr": peft_conv_lr,
                "weight_decay": weight_decay,
                "name": "pretrained_peft_conv",
            }
        )
        group_summary.append(
            (
                f"3. [{branch_tag}] Conv2d ({g3_mode})",
                len(peft_conv_params),
                g3_count,
                peft_conv_lr,
                f"{(encoder_lr_ratio * lr_conv_ratio):.2f}x",
            )
        )

    # Group 4: DoRA Magnitude Vector (0.20x LR, WD = 0.0)
    if dora_mag_list:
        dora_count = sum(p.numel() for p in dora_mag_list)
        optimizer_grouped_parameters.append(
            {
                "params": dora_mag_list,
                "lr": peft_linear_lr,
                "weight_decay": 0.0,
                "name": "dora_magnitude",
            }
        )
        group_summary.append(
            (
                "4. DoRA Magnitude Vector (WD = 0.0)",
                len(dora_mag_list),
                dora_count,
                peft_linear_lr,
                f"{encoder_lr_ratio:.2f}x",
            )
        )

    optimizer = optim.AdamW(optimizer_grouped_parameters, eps=1e-6)
    opt_total_params = sum(
        sum(p.numel() for p in g["params"]) for g in optimizer_grouped_parameters
    )

    print("⚙️ [Stage 2 AdamW Optimizer Grouping Setup]")
    print(
        " 🎯 Total Parameter Dilatih (Optimized):"
        f" {opt_total_params:,} params across"
        f" {len(optimizer_grouped_parameters)} groups"
    )
    for idx, (label, tensor_len, param_count, lr_val, lr_ratio) in enumerate(
        group_summary
    ):
        prefix = " └─" if idx == len(group_summary) - 1 else " ├─"
        print(
            f"{prefix} {label:<40s} : {tensor_len:>3d} tensors |"
            f" {param_count:>10,} params | LR: {lr_val:.6f} ({lr_ratio})"
        )

    # 6. SCHEDULER (OPSI A: WARMUP + COSINE ANNEALING IDENTIK FINAL-RUN)
    scheduler = _build_scheduler_option_a(
        optimizer, base_lr=base_lr, warmup_epochs=warmup_epochs, max_epochs=max_epochs
    )

    return optimizer, scheduler

def evaluate_best_checkpoints(
    model,
    logger,
    device,
    criterion,
    pixel_counts,
    class_weights,
    best_dsc_epoch,
    best_mcc_epoch,
    best_loss_epoch,
    best_val_dsc,
    best_val_mcc,
    best_val_loss,
    path_best_val_dsc,
    path_best_val_mcc,
    path_best_val_loss,
    train_eval_loader,
    val_loader,
    test_loader,
    gpu_eval_transform,
    amp_dtype,
    evaluate_fn=None,
    pixel_spacings=None,
):
    has_any_spacing = bool(
        pixel_spacings and any(v is not None for v in pixel_spacings.values())
    )
    hd95_unit = "mm" if has_any_spacing else "px"
    print(
        "\n🧪 Mengevaluasi Performance (Train, Val, Test Set) untuk Ketiga"
        f" Model Best Checkpoint (DSC, MCC, Loss | LCCA + HD95 {hd95_unit})..."
    )

    eval_func = evaluate_fn if evaluate_fn is not None else evaluate
    spacings_map = pixel_spacings or {"train": None, "val": None, "test": None}

    def _extract_loader_labels(loader):
        if loader is None or not hasattr(loader, "dataset"):
            return None
        lbls = getattr(loader.dataset, "labels", None)
        if lbls is None:
            return None
        return lbls.cpu().numpy() if hasattr(lbls, "cpu") else lbls

    def wrap_eval_results(eval_tuple, split_spacings=None, split_labels=None):
        if eval_tuple is None or eval_tuple[0] is None:
            return None, None
        if split_spacings is not None:
            assert len(split_spacings) == len(eval_tuple[0]), (
                f"Jumlah sampel ({len(eval_tuple[0])}) tidak cocok dengan "
                f"pixel_spacing ({len(split_spacings)})"
            )
        if split_labels is not None:
            assert len(split_labels) == len(eval_tuple[0]), (
                f"Jumlah sampel ({len(eval_tuple[0])}) tidak cocok dengan "
                f"labels ({len(split_labels)})"
            )
        metrics_dict, cm = logger.compute_metrics(
            *eval_tuple,
            y_true_labels=split_labels,
            compute_hd95=True,
            pixel_spacings=split_spacings,
            use_lcca=True,
        )
        res_dict = {
            "confusion_matrix": cm.tolist() if hasattr(cm, "tolist") else cm,
            "global_metrics": metrics_dict["global_metrics"],
            "per_class_metrics": metrics_dict["per_class_metrics"],
        }
        return res_dict, cm

    def eval_single_checkpoint(ckpt_path, desc_tag):
        if not os.path.exists(ckpt_path):
            print(f"⚠️ Checkpoint tidak ditemukan: {ckpt_path}")
            return None, None, None, None, None

        print(f"   --> Evaluasi Model '{desc_tag}'...")
        gc.collect()
        torch.cuda.empty_cache()

        checkpoint = torch.load(ckpt_path, map_location=device)
        if isinstance(checkpoint, dict) and "model_state" in checkpoint:
            model_state = checkpoint["model_state"]
            ckpt_weights = checkpoint.get("class_weights", None)
        else:
            model_state = checkpoint
            ckpt_weights = None

        model.load_state_dict(model_state)

        if ckpt_weights is not None:
            if hasattr(criterion, "weight"):
                setattr(criterion, "weight", ckpt_weights.to(device))
            elif hasattr(criterion, "loss_fn") and hasattr(
                getattr(criterion, "loss_fn"), "weight"
            ):
                setattr(criterion.loss_fn, "weight", ckpt_weights.to(device))

        model.eval()

        with torch.no_grad():
            tr_eval = eval_func(
                model,
                train_eval_loader,
                criterion,
                device,
                gpu_eval_transform,
                amp_dtype,
                desc=f"Eval Train ({desc_tag})",
            )
            va_eval = eval_func(
                model,
                val_loader,
                criterion,
                device,
                gpu_eval_transform,
                amp_dtype,
                desc=f"Eval Val ({desc_tag})",
            )

            te_eval = None
            if test_loader is not None:
                te_eval = eval_func(
                    model,
                    test_loader,
                    criterion,
                    device,
                    gpu_eval_transform,
                    amp_dtype,
                    desc=f"Testing ({desc_tag})",
                )

        def extract_raw_tuple(res):
            if res is None:
                return None
            if isinstance(res, tuple) and len(res) == 2:
                return res[1]
            return res[2] if len(res) == 3 else res

        tr_raw = extract_raw_tuple(tr_eval)
        va_raw = extract_raw_tuple(va_eval)
        te_raw = extract_raw_tuple(te_eval)

        tr_res, _ = wrap_eval_results(
            tr_raw, spacings_map.get("train"), _extract_loader_labels(train_eval_loader)
        )
        va_res, _ = wrap_eval_results(
            va_raw, spacings_map.get("val"), _extract_loader_labels(val_loader)
        )
        te_res, cm_te = wrap_eval_results(
            te_raw, spacings_map.get("test"), _extract_loader_labels(test_loader)
        )

        del tr_raw, va_raw, te_raw, tr_eval, va_eval, te_eval, checkpoint, model_state
        gc.collect()

        return tr_res, va_res, te_res, cm_te

    # 1. Evaluasi Best DSC Checkpoint
    tr_dsc_res, va_dsc_res, te_dsc_res, cm_dsc = eval_single_checkpoint(
        path_best_val_dsc, f"Best DSC (Ep {best_dsc_epoch})"
    )

    gc.collect()
    torch.cuda.empty_cache()

    # 2. Evaluasi Best MCC Checkpoint (Reuse jika epoch sama dengan Best DSC)
    if best_mcc_epoch == best_dsc_epoch:
        print(
            f"   ℹ️ Best MCC berada pada epoch yang sama dengan Best DSC (Ep {best_mcc_epoch}), mereuse hasil evaluasi..."
        )
        tr_mcc_res, va_mcc_res, te_mcc_res, cm_mcc = (
            tr_dsc_res,
            va_dsc_res,
            te_dsc_res,
            cm_dsc,
        )
    else:
        tr_mcc_res, va_mcc_res, te_mcc_res, cm_mcc = eval_single_checkpoint(
            path_best_val_mcc, f"Best MCC (Ep {best_mcc_epoch})"
        )

    gc.collect()
    torch.cuda.empty_cache()

    # 3. Evaluasi Best Loss Checkpoint (Reuse jika epoch sama dengan Best DSC/MCC)
    if best_loss_epoch == best_dsc_epoch:
        print(
            f"   ℹ️ Best Loss berada pada epoch yang sama dengan Best DSC (Ep {best_loss_epoch}), mereuse hasil evaluasi..."
        )
        tr_loss_res, va_loss_res, te_loss_res, cm_loss = (
            tr_dsc_res,
            va_dsc_res,
            te_dsc_res,
            cm_dsc,
        )
    elif best_loss_epoch == best_mcc_epoch:
        print(
            f"   ℹ️ Best Loss berada pada epoch yang sama dengan Best MCC (Ep {best_loss_epoch}), mereuse hasil evaluasi..."
        )
        tr_loss_res, va_loss_res, te_loss_res, cm_loss = (
            tr_mcc_res,
            va_mcc_res,
            te_mcc_res,
            cm_mcc,
        )
    else:
        tr_loss_res, va_loss_res, te_loss_res, cm_loss = eval_single_checkpoint(
            path_best_val_loss, f"Best Loss (Ep {best_loss_epoch})"
        )

    # Export Logging & Visualisasi Dashboard
    logger.export_csv()
    if te_dsc_res is not None:
        logger.plot_learning_curves(
            test_res=te_dsc_res, filename="training_dashboard.png"
        )

    summary_json_path = os.path.join(logger.save_dir, "best_model_metrics.json")

    pc_list = (
        pixel_counts.cpu().tolist()
        if hasattr(pixel_counts, "cpu")
        else list(pixel_counts)
    )
    cw_list = (
        class_weights.cpu().tolist()
        if hasattr(class_weights, "cpu")
        else list(class_weights)
    )

    # Simpan Ringkasan Evaluasi 3 Model di JSON
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_info": {
                    "num_channels": 2,
                    "channel_labels": ["Ischemia", "Bleeding"],
                    "train_pixel_counts_matrix": pc_list,
                    "pos_weights": cw_list,
                    "hd95_unit": hd95_unit,
                },
                "hyperparameters": getattr(logger, "hparams", {}),
                "model_by_val_dsc": {
                    "criterion": "best_val_dsc",
                    "best_epoch": int(best_dsc_epoch),
                    "best_metric_value": round(float(best_val_dsc), 4),
                    "train_results": tr_dsc_res,
                    "val_results": va_dsc_res,
                    "test_results": te_dsc_res,
                },
                "model_by_val_mcc": {
                    "criterion": "best_val_mcc",
                    "best_epoch": int(best_mcc_epoch),
                    "best_metric_value": round(float(best_val_mcc), 4),
                    "train_results": tr_mcc_res,
                    "val_results": va_mcc_res,
                    "test_results": te_mcc_res,
                },
                "model_by_val_loss": {
                    "criterion": "best_val_loss",
                    "best_epoch": int(best_loss_epoch),
                    "best_metric_value": round(float(best_val_loss), 4),
                    "train_results": tr_loss_res,
                    "val_results": va_loss_res,
                    "test_results": te_loss_res,
                },
            },
            f,
            indent=4,
        )

    # Plot Confusion Matrix Masing-Masing Checkpoint di Test Set
    if cm_dsc is not None:
        logger.plot_confusion_matrix(
            cm_dsc, filename="test_confusion_matrix_by_dsc.png"
        )
    if cm_mcc is not None:
        logger.plot_confusion_matrix(
            cm_mcc, filename="test_confusion_matrix_by_mcc.png"
        )
    if cm_loss is not None:
        logger.plot_confusion_matrix(
            cm_loss, filename="test_confusion_matrix_by_loss.png"
        )

    print(
        f"✨ Eksperimen Selesai! Seluruh metrik dari 3 model disimpan di: {summary_json_path}"
    )


# def register_nan_hooks(model):
#     """Memasang forward hook dengan Full Module Path untuk pelacakan spesifik 100% presisi."""
#     nan_detected = [False]

#     def create_hook(full_module_path):
#         def nan_hook(module, input, output):
#             if nan_detected[0]:
#                 return

#             outputs = (
#                 [output]
#                 if isinstance(output, torch.Tensor)
#                 else (output if isinstance(output, (tuple, list)) else [])
#             )

#             for out in outputs:
#                 if isinstance(out, torch.Tensor) and torch.isnan(out).any():
#                     nan_detected[0] = True
#                     print("\n💥 [NaN DETECTED AT EXACT MODULE PATH]")
#                     print(f" ├─ Full Path   : {full_module_path}")
#                     print(f" ├─ Class Type  : {module.__class__.__name__}")
#                     print(f" └─ Output Shape: {out.shape}")
#                     break

#         return nan_hook

#     handles = []
#     for name, module in model.named_modules():
#         # Hanya pasang pada leaf-modules dan kirim full path (misal: 'bottleneck.bim_local.out_proj')
#         if len(list(module.children())) == 0:
#             handles.append(module.register_forward_hook(create_hook(name)))

#     print(
#         f"🛡️ [NaN Guard] High-Precision Hooks aktif pada {len(handles)}"
#         " leaf-modules."
#     )
#     return handles


def run_training_pipeline(
    model,
    raw_model,
    loaders,
    transforms,
    amp_params,
    logger,
    device,
    train_eval_loader,
    dora_magnitude_params,
    pixel_spacings=None,
):
    train_loader, val_loader, test_loader = loaders
    gpu_train_transform, gpu_eval_transform = transforms
    amp_dtype, use_bf16, scaler = amp_params

    # 1. Hitung Class Weights
    class_weights, pixel_counts = compute_class_weights(
        train_loader=train_loader,
        num_classes=CONFIG["num_classes"],
        device=device,
        use_class_weights=CONFIG["use_class_weights"],
        weight_mode=CONFIG["weight_mode"],
        beta=CONFIG["weight_beta"],
    )
    criterion = build_loss_criterion(CONFIG, class_weights=class_weights)

    # 2. Setup Optimizer & Scheduler
    optimizer, scheduler = build_optimizer_and_scheduler(
        model, CONFIG, dora_magnitude_params
    )

    # 3. Setup Checkpoint Paths & Metric State Variables
    start_epoch = 1
    best_val_dsc = -1.0
    best_val_mcc = -1.0
    best_val_loss = float("inf")

    best_dsc_epoch = -1
    best_mcc_epoch = -1
    best_loss_epoch = -1
    patience_counter = 0

    checkpoint_path = os.path.join(logger.save_dir, "last_checkpoint.pth")
    path_best_val_dsc = os.path.join(logger.save_dir, "best_model_val_dsc.pth")
    path_best_val_mcc = os.path.join(logger.save_dir, "best_model_val_mcc.pth")
    path_best_val_loss = os.path.join(logger.save_dir, "best_model_val_loss.pth")

    # 4. Auto-Resume Logic
    if os.path.exists(checkpoint_path):
        print(
            f"🔄 Checkpoint terputus ditemukan! Memuat state dari:"
            f" {checkpoint_path}"
        )
        checkpoint = torch.load(checkpoint_path, map_location=device)
        missing, unexpected = raw_model.load_state_dict(
            checkpoint["model_state"], strict=False
        )
        print(
            f"  ├─ State dict loaded (Missing: {len(missing)} [LayerNorm baru] |"
            f" Unexpected: {len(unexpected)})"
        )

        # Warn jika ada unexpected keys (biar langsung ngeh kalau ada key nyangkut)
        if unexpected:
            print(f"  ⚠️ Warning! Key tidak terduga ditemukan: {unexpected}")

        # 🌟 SAFE LOAD OPTIMIZER (Mencegah KeyError jika restored dari Best Model)
        if "optimizer_state" in checkpoint and checkpoint["optimizer_state"]:
            try:
                optimizer.load_state_dict(checkpoint["optimizer_state"])
                print("  ├─ Optimizer state berhasil dimuat.")
            except Exception as opt_err:
                print(
                    "  ├─ ⚠️ Optimizer state di-reset (Perubahan struktur"
                    f" parameter): {opt_err}"
                )

        if "scheduler_state" in checkpoint and checkpoint["scheduler_state"]:
            scheduler.load_state_dict(checkpoint["scheduler_state"])

        if scaler and checkpoint.get("scaler_state"):
            scaler.load_state_dict(checkpoint["scaler_state"])

        start_epoch = checkpoint.get("epoch", 1) + 1
        best_val_dsc = checkpoint.get("best_val_dsc", -1.0)
        best_val_mcc = checkpoint.get("best_val_mcc", -1.0)
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        best_dsc_epoch = checkpoint.get("best_dsc_epoch", -1)
        best_mcc_epoch = checkpoint.get("best_mcc_epoch", -1)
        best_loss_epoch = checkpoint.get("best_loss_epoch", -1)
        patience_counter = checkpoint.get("patience_counter", 0)

        logger.load_history_from_csv()
        print(f"✅ Auto-resume sukses! Melanjutkan dari Epoch {start_epoch}")

    # target_base_lr = 0.001
    # lr_ratios = [1.0, 0.1, 0.02]  # Ratio per group: [Scratch, DWT Linear, DWT Conv]

    # for group, ratio in zip(optimizer.param_groups, lr_ratios):
    #     group["lr"] = target_base_lr * ratio

    # scheduler.last_epoch = start_epoch - 1
    # print(
    #     f"⚡ [Hardcoded LR Applied] Base LR dipaksa melompat ke {target_base_lr}"
    #     f" (Scheduler Last Epoch: {scheduler.last_epoch})"
    # )

    # nan_hook_handles = register_nan_hooks(raw_model)

    # 5. Training Loop Utama
    try:
        arch_name = str(CONFIG.get("arch", "hybrid_dwt_glmamba_unet")).lower()
        dwt_st = str(CONFIG.get("dwt_finetune_strategy", "peft")).lower()
        gl_st = str(CONFIG.get("gl_finetune_strategy", "scratch")).lower()
        preset_nm = str(CONFIG.get("ablation_preset", "custom")).lower()
        if arch_name == "gl_mamba_unet":
            run_title = "GL-Mamba UNet (From Scratch)"
        elif arch_name == "standard_unet":
            run_title = "Standard UNet (PlainConvUNet - From Scratch)"
        elif arch_name == "swin_umamba":
            if bool(CONFIG.get("from_scratch", False)):
                run_title = "Swin-UMamba (non-dagger - From Scratch)"
            else:
                run_title = "Swin-UMamba (non-dagger - ImageNet-1K Pretrained | Full FT)"
        elif arch_name == "swin_unetr":
            run_title = "SwinUNETR (MONAI - From Scratch)"
        elif bool(CONFIG.get("from_scratch", False)) or (dwt_st == "scratch" and gl_st == "scratch"):
            run_title = "Hybrid DWT GL-Mamba UNet (All From Scratch)"
        else:
            run_title = (
                f"Hybrid DWT GL-Mamba UNet "
                f"[preset={preset_nm} | DWT={dwt_st.upper()} | GL={gl_st.upper()} | FUSE=SCRATCH]"
            )
        print(
            f"🔥 Memulai Pelatihan Aktif Segmentasi {run_title} (2-Channel)..."
        )
        for epoch in range(start_epoch, CONFIG["max_epochs"] + 1):
            train_loss, train_dsc = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                gpu_train_transform,
                amp_dtype,
                use_bf16,
                scaler,
                dora_magnitude_params,
                accumulation_steps=CONFIG["accumulation_steps"],
            )

            val_loss, val_eval = evaluate(
                model,
                val_loader,
                criterion,
                device,
                gpu_eval_transform,
                amp_dtype=amp_dtype,  # Pass amp_dtype konsisten
                desc="Validation",
            )

            scheduler.step()

            val_labels_attr = getattr(val_loader.dataset, "labels", None)
            val_metrics, _ = logger.compute_metrics(
                *val_eval,
                y_true_labels=val_labels_attr,
                compute_hd95=False,
            )
            g_metrics = val_metrics["global_metrics"]

            val_dsc = g_metrics["mean_lesion_dsc"]
            val_iou = g_metrics["mean_lesion_iou"]
            val_cls_f1 = g_metrics["slice_cls_f1"]
            val_cls_mcc = g_metrics["slice_cls_mcc"]

            current_lr = optimizer.param_groups[0]["lr"]

            # Evaluasi Peningkatan Metrik
            is_dsc_improved = val_dsc > (best_val_dsc + CONFIG["early_stop_delta"])
            is_mcc_improved = val_cls_mcc > (best_val_mcc + CONFIG["early_stop_delta"])
            is_loss_improved = val_loss < (best_val_loss - CONFIG["early_stop_delta"])

            status_notes = []

            # 1) Save Best Val DSC Model (Primary Metric)
            if is_dsc_improved:
                best_val_dsc, best_dsc_epoch = val_dsc, epoch
                safe_atomic_save(
                    {
                        "model_state": raw_model.state_dict(),
                        "class_weights": class_weights,
                        "epoch": epoch,
                        "val_dsc": val_dsc,
                    },
                    path_best_val_dsc,
                )
                status_notes.append(f"🎯 Best Val DSC Saved ({val_dsc:.4f})")

            # 2) Save Best Val MCC Model
            if is_mcc_improved:
                best_val_mcc, best_mcc_epoch = val_cls_mcc, epoch
                safe_atomic_save(
                    {
                        "model_state": raw_model.state_dict(),
                        "class_weights": class_weights,
                        "epoch": epoch,
                        "val_mcc": val_cls_mcc,
                    },
                    path_best_val_mcc,
                )
                status_notes.append(f"🧩 Best Val MCC Saved ({val_cls_mcc:.4f})")

            # 3) Save Best Val Loss Model
            if is_loss_improved:
                best_val_loss, best_loss_epoch = val_loss, epoch
                safe_atomic_save(
                    {
                        "model_state": raw_model.state_dict(),
                        "class_weights": class_weights,
                        "epoch": epoch,
                        "val_loss": val_loss,
                    },
                    path_best_val_loss,
                )
                status_notes.append(f"📉 Best Val Loss Saved ({val_loss:.4f})")

            if is_dsc_improved or is_loss_improved or is_mcc_improved:
                patience_counter = 0
            else:
                patience_counter += 1

            if status_notes:
                status_msg = "  --> " + " | ".join(status_notes)
            else:
                status_msg = (
                    "  --> ⏳ Patience:"
                    f" [{patience_counter}/{CONFIG['early_stop_patience']}]"
                )

            logger.log_epoch(
                epoch,
                train_loss,
                val_loss,
                train_dsc,
                val_dsc,
                val_iou,
                val_cls_f1,
                val_cls_mcc,
                current_lr,
                patience_counter,
            )
            logger.export_csv()

            print(
                f"Epoch [{epoch:03d}/{CONFIG['max_epochs']}] | LR:"
                f" {current_lr:.6f} | Train Loss: {train_loss:.4f} - DSC:"
                f" {train_dsc:.4f} | Val Loss: {val_loss:.4f} - DSC:"
                f" {val_dsc:.4f} - IoU: {val_iou:.4f} - Slice MCC:"
                f" {val_cls_mcc:.4f}{status_msg}"
            )

            # Save Last Checkpoint for Auto-Resume
            safe_atomic_save(
                {
                    "epoch": epoch,
                    "model_state": raw_model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "scaler_state": scaler.state_dict() if scaler else None,
                    "class_weights": class_weights,
                    "best_val_dsc": best_val_dsc,
                    "best_val_mcc": best_val_mcc,
                    "best_val_loss": best_val_loss,
                    "best_dsc_epoch": best_dsc_epoch,
                    "best_mcc_epoch": best_mcc_epoch,
                    "best_loss_epoch": best_loss_epoch,
                    "patience_counter": patience_counter,
                },
                checkpoint_path,
            )

            if patience_counter >= CONFIG["early_stop_patience"]:
                print(f"\n🛑 Early stopping dipicu pada epoch {epoch}.")
                break

    except KeyboardInterrupt:
        print("\n⚠️ Pelatihan dihentikan secara manual (Ctrl + C)!")
        logger.log_error(
            "Pelatihan dihentikan paksa oleh user (KeyboardInterrupt).",
            context="USER_INTERRUPT",
        )
        logger.export_csv()
        logger.plot_learning_curves()
        return

    except Exception as e:
        print(f"\n🚨 Pelatihan mengalami crash/error: {e}")
        logger.log_error(e, context="TRAINING_CRASH")
        logger.export_csv()
        logger.plot_learning_curves()
        raise e
    # finally:
    #     for handle in nan_hook_handles:
    #         handle.remove()
    #     print("🧹 [NaN Guard] Forward hooks berhasil dibersihkan.")

    gc.collect()
    torch.cuda.empty_cache()

    # Evaluasi Akhir untuk Ketiga Best Checkpoints
    evaluate_best_checkpoints(
        model=model,
        logger=logger,
        device=device,
        criterion=criterion,
        pixel_counts=pixel_counts,
        class_weights=class_weights,
        best_dsc_epoch=best_dsc_epoch,
        best_mcc_epoch=best_mcc_epoch,
        best_loss_epoch=best_loss_epoch,
        best_val_dsc=best_val_dsc,
        best_val_mcc=best_val_mcc,
        best_val_loss=best_val_loss,
        path_best_val_dsc=path_best_val_dsc,
        path_best_val_mcc=path_best_val_mcc,
        path_best_val_loss=path_best_val_loss,
        train_eval_loader=train_eval_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        gpu_eval_transform=gpu_eval_transform,
        amp_dtype=amp_dtype,
        evaluate_fn=evaluate,
        pixel_spacings=pixel_spacings,
    )
