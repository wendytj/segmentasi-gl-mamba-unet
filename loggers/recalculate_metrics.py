import gc
import json
import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# Pastikan root project selalu terdaftar di sys.path saat dijalankan dari root
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

try:
    from architectures.patcher import apply_mamba_patch

    apply_mamba_patch()
except ImportError:
    pass

from inference.inference import load_my_hybrid_unet_model
from loaders.LessionSegLoader import (
    get_stroke_segmentation_dataloaders as get_dataloaders,
)
from loaders.debugger import unpack_split_info
from loggers.experiment_logger import ExperimentLogger

# ==============================================================================
# KONFIGURASI GLOBAL & PEMINDAIAN OTOMATIS BERBASIS hparams.json
# ==============================================================================
LOGS_BASE_DIR = "logs-vastai"
DATA_BASE_DIR = "data"
REVISED_JSON_FILENAME = "best_model_metrics_revised_jajaja.json"

# Isi dengan nama folder eksperimen untuk uji coba cepat, misal: ["frozen"] atau ["frozen", "full"]
# Kosongkan ([]) jika ingin memproses seluruh eksperimen di logs-vastai/
TARGET_EXPERIMENTS = ["frozen"]

# Set True  : Lewati eksperimen yang sudah memiliki best_model_metrics_revised.json
# Set False : Hapus best_model_metrics_revised.json (khusus target) lalu hitung ulang
skip_revised_metrics = True

# Tambahkan nama folder manual di sini jika ada eksperimen lain yang ingin dilewati
MANUAL_EXCLUDE_EXPERIMENTS = set()


def _normalize_target_experiments(raw_targets) -> set[str]:
    """Normalisasi input target eksperimen (CLI / string / list) menjadi set nama folder."""
    # Jika user mengirim nama eksperimen lewat terminal, prioritaskan argumen CLI
    if len(sys.argv) > 1:
        return {arg.strip() for arg in sys.argv[1:] if arg.strip()}

    if not raw_targets:
        return set()
    if isinstance(raw_targets, str):
        return {raw_targets.strip()} if raw_targets.strip() else set()
    return {str(item).strip() for item in raw_targets if str(item).strip()}


def _to_json_serializable(obj):
    """Konversi rekursif tipe NumPy ke tipe bawaan Python agar aman saat json.dump."""
    if isinstance(obj, dict):
        return {k: _to_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_serializable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def get_logger_instance(save_dir: str) -> ExperimentLogger:
    """Inisialisasi ExperimentLogger tanpa membuat log training baru."""
    try:
        logger = ExperimentLogger()
    except TypeError:
        logger = ExperimentLogger.__new__(ExperimentLogger)
    logger.save_dir = save_dir
    return logger


def cleanup_existing_revised_metrics(
    logs_base_dir: str, target_set: set[str] | None = None
) -> list[str]:
    """
    Menghapus file best_model_metrics_revised.json.
    Jika target_set diisi, hanya menghapus file di dalam folder target tersebut.
    """
    deleted_files = []
    if not os.path.isdir(logs_base_dir):
        return deleted_files

    for folder_name in sorted(os.listdir(logs_base_dir)):
        if target_set and folder_name not in target_set:
            continue

        folder_path = os.path.join(logs_base_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue
        revised_file = os.path.join(folder_path, REVISED_JSON_FILENAME)
        if os.path.exists(revised_file):
            os.remove(revised_file)
            deleted_files.append(folder_name)

    return deleted_files


def discover_experiments(
    logs_base_dir: str,
    data_base_dir: str,
    skip_revised: bool,
    target_set: set[str] | None = None,
):
    """
    Memindai folder eksperimen, membaca hparams.json, mencocokkan file .npz di data/,
    dan mengelompokkan target berdasarkan (npz_path, split_config, aug_trial).
    """
    grouped_targets = {}  # {(npz_path, split_config, aug_trial): [exp_info, ...]}
    excluded_experiments = {}  # {nama_folder: alasan_exclude}

    if not os.path.isdir(logs_base_dir):
        return grouped_targets, excluded_experiments

    all_folders = sorted(os.listdir(logs_base_dir))

    # Peringatan jika ada nama folder di TARGET_EXPERIMENTS yang tidak ditemukan
    if target_set:
        existing_set = set(all_folders)
        for missing_target in sorted(target_set - existing_set):
            excluded_experiments[missing_target] = (
                f"Folder tidak ditemukan di {logs_base_dir}/"
            )

    for folder_name in all_folders:
        if target_set and folder_name not in target_set:
            continue

        folder_path = os.path.join(logs_base_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue

        if folder_name in MANUAL_EXCLUDE_EXPERIMENTS:
            excluded_experiments[folder_name] = "Manual exclude"
            continue

        ckpt_file = os.path.join(folder_path, "best_model_val_dsc.pth")
        if not os.path.exists(ckpt_file):
            excluded_experiments[folder_name] = "best_model_val_dsc.pth tidak ada"
            continue

        hparams_file = os.path.join(folder_path, "hparams.json")
        if not os.path.exists(hparams_file):
            excluded_experiments[folder_name] = "hparams.json tidak ada"
            continue

        with open(hparams_file, "r", encoding="utf-8") as hf:
            hp_data = json.load(hf)

        raw_npz = str(hp_data.get("npz_path", "")).strip()
        npz_basename = os.path.basename(raw_npz.replace("\\", "/"))
        if not npz_basename:
            excluded_experiments[folder_name] = "Key 'npz_path' kosong di hparams.json"
            continue

        resolved_npz_path = os.path.join(data_base_dir, npz_basename)
        if not os.path.exists(resolved_npz_path):
            excluded_experiments[folder_name] = (
                f"Dataset tidak ditemukan di {resolved_npz_path}"
            )
            continue

        revised_file = os.path.join(folder_path, REVISED_JSON_FILENAME)
        if skip_revised and os.path.exists(revised_file):
            excluded_experiments[folder_name] = (
                f"{REVISED_JSON_FILENAME} sudah ada (skip_revised_metrics=True)"
            )
            continue

        split_config = str(hp_data.get("split_config", "split_80_10_10"))
        aug_trial = str(hp_data.get("aug_trial", "trial3"))
        in_channels = int(hp_data.get("in_channels", 1))
        num_classes = int(hp_data.get("num_classes", 2))

        group_key = (resolved_npz_path, split_config, aug_trial)
        grouped_targets.setdefault(group_key, []).append(
            {
                "exp_name": folder_name,
                "exp_dir": folder_path,
                "ckpt_path": ckpt_file,
                "hparams": hp_data,
                "in_channels": in_channels,
                "num_classes": num_classes,
            }
        )

    return grouped_targets, excluded_experiments


def run_split_inference(model, loader, device, gpu_eval_transform, desc="Eval"):
    """Menjalankan inferensi satu lintasan pada satu split loader (Train/Val/Test)."""
    all_true_masks = []
    all_pred_masks = []
    all_pred_probs = []
    use_amp = device.type == "cuda"

    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"      {desc}", leave=False):
            inputs = batch[0].to(device, non_blocking=True)
            targets = batch[1].to(device, non_blocking=True).float()

            if targets.ndim == 4 and targets.shape[-1] == 2:
                targets = targets.permute(0, 3, 1, 2)

            if gpu_eval_transform is not None:
                try:
                    trans_out = gpu_eval_transform(inputs, targets)
                    if isinstance(trans_out, (tuple, list)):
                        inputs, targets = trans_out[0], trans_out[1]
                    else:
                        inputs = trans_out
                except TypeError:
                    inputs = gpu_eval_transform(inputs)
                    if isinstance(inputs, (tuple, list)):
                        inputs = inputs[0]

            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_amp,
            ):
                outputs = model(inputs)

            probs = torch.sigmoid(outputs.float())
            preds = (probs > 0.5).to(torch.uint8)

            all_true_masks.append(targets.cpu().numpy().astype(np.uint8))
            all_pred_masks.append(preds.cpu().numpy().astype(np.uint8))
            all_pred_probs.append(probs.cpu().numpy().astype(np.float32))

    y_true = np.concatenate(all_true_masks, axis=0)
    y_preds = np.concatenate(all_pred_masks, axis=0)
    y_probs = np.concatenate(all_pred_probs, axis=0)
    return y_true, y_preds, y_probs


def recalculate_all_experiments():
    batch_size = 16
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target_set = _normalize_target_experiments(TARGET_EXPERIMENTS)

    print("=" * 75)
    print("🔄 RE-EVALUASI BEST VAL DSC (TRAIN, VAL, TEST) -> LCCA & HD95 (MM)")
    print("=" * 75)
    print(f"📦 Batch Size     : {batch_size}")
    print(f"⚡ Device         : {device}")
    print(f"⏭️  Skip Revised   : {skip_revised_metrics}")
    print(
        f"🎯 Filter Mode    : {sorted(target_set) if target_set else 'SEMUA EKSPERIMEN'}"
    )

    # Jika skip_revised_metrics = False, hapus file revised JSON lama (khusus target_set jika diisi)
    if not skip_revised_metrics:
        deleted_folders = cleanup_existing_revised_metrics(
            LOGS_BASE_DIR, target_set=target_set
        )
        print(
            f"🗑️  Cleanup        : {len(deleted_folders)} file "
            f"{REVISED_JSON_FILENAME} lama dihapus -> {deleted_folders}"
        )

    grouped_targets, excluded_experiments = discover_experiments(
        logs_base_dir=LOGS_BASE_DIR,
        data_base_dir=DATA_BASE_DIR,
        skip_revised=skip_revised_metrics,
        target_set=target_set,
    )

    total_target_exps = sum(len(v) for v in grouped_targets.values())
    print(
        f"📋 Target         : {total_target_exps} eksperimen "
        f"dalam {len(grouped_targets)} grup dataset/trial"
    )
    for (npz_p, split_cfg, trial_m), exp_items in grouped_targets.items():
        names = [item["exp_name"] for item in exp_items]
        print(f"   ├─ [{os.path.basename(npz_p)} | {split_cfg} | {trial_m}] -> {names}")

    if excluded_experiments:
        print(f"🚫 Excluded       : {len(excluded_experiments)} folder dilewati:")
        for exc_name, reason in excluded_experiments.items():
            print(f"   ├─ {exc_name} : {reason}")
    print()

    if total_target_exps == 0:
        print("✅ Tidak ada eksperimen yang perlu dievaluasi. Selesai.")
        return

    def wrap_eval_results(logger, y_true, y_preds, y_probs, spacings, labels=None):
        if y_true is None:
            return None, None
        if spacings is not None:
            assert len(spacings) == len(y_true), (
                f"Jumlah sampel ({len(y_true)}) tidak cocok dengan "
                f"pixel_spacing ({len(spacings)})"
            )
        if labels is not None:
            assert len(labels) == len(y_true), (
                f"Jumlah sampel ({len(y_true)}) tidak cocok dengan "
                f"labels ({len(labels)})"
            )
        metrics_dict, cm = logger.compute_metrics(
            y_true_masks=y_true,
            y_pred_masks=y_preds,
            y_pred_probs=y_probs,
            y_true_labels=labels,
            compute_hd95=True,
            pixel_spacings=spacings,
            use_lcca=True,
        )
        res_dict = {
            "confusion_matrix": cm.tolist() if hasattr(cm, "tolist") else cm,
            "global_metrics": metrics_dict["global_metrics"],
            "per_class_metrics": metrics_dict["per_class_metrics"],
        }
        return res_dict, cm

    global_idx = 0

    # Iterasi per kelompok (npz_path, split_config, aug_trial) agar DataLoader efisien
    for (npz_path, config_split, aug_trial), exp_items in grouped_targets.items():
        print("=" * 75)
        print(f"📂 Memuat Dataset : {npz_path}")
        print(f"⚙️  Konfigurasi    : split={config_split} | aug_trial={aug_trial}")
        print("=" * 75)

        # 1. Ekstrak pixel_spacing (mm/px) dan ground-truth labels sesuai indeks split loader
        spacings_by_split = {"train": None, "val": None, "test": None}
        labels_by_split = {"train": None, "val": None, "test": None}
        with np.load(npz_path, allow_pickle=True) as npz_data:
            split_key = (
                config_split
                if config_split in npz_data
                else ("splits" if "splits" in npz_data else config_split)
            )
            split_info = unpack_split_info(npz_data[split_key], fold_idx=0)
            if "pixel_spacing" in npz_data:
                for part in ["train", "val", "test"]:
                    part_idx = split_info[part]  # type: ignore
                    if part_idx is not None and len(part_idx) > 0:
                        spacings_by_split[part] = npz_data["pixel_spacing"][part_idx]
            else:
                print(
                    "⚠️ Kunci 'pixel_spacing' tidak ditemukan di NPZ; HD95 fallback ke piksel."
                )
            if "labels" in npz_data:
                for part in ["train", "val", "test"]:
                    part_idx = split_info[part]  # type: ignore
                    if part_idx is not None and len(part_idx) > 0:
                        labels_by_split[part] = npz_data["labels"][part_idx]

        # 2. Siapkan DataLoader dari LessionSegLoader.py (use_dtm_override=False untuk evaluasi)
        train_loader, val_loader, test_loader, _, gpu_eval_transform = get_dataloaders(
            npz_path=npz_path,
            config=config_split,
            batch_size=batch_size,
            eval_batch_size=batch_size,
            num_workers=0,
            aug_trial=aug_trial,
            use_dtm_override=False,
        )

        train_eval_loader = DataLoader(
            train_loader.dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )

        # 3. Evaluasi tiap eksperimen di dalam grup ini
        for exp_item in exp_items:
            global_idx += 1
            exp_name = exp_item["exp_name"]
            exp_dir = exp_item["exp_dir"]
            ckpt_path = exp_item["ckpt_path"]
            hparams_data = exp_item["hparams"]
            in_channels = exp_item["in_channels"]
            num_classes = exp_item["num_classes"]

            old_json_path = os.path.join(exp_dir, "best_model_metrics.json")
            summary_json_path = os.path.join(exp_dir, REVISED_JSON_FILENAME)

            print("-" * 75)
            print(
                f"🧪 [{global_idx}/{total_target_exps}] Memproses Eksperimen: "
                f"{exp_name} (trial={aug_trial})"
            )

            logger = get_logger_instance(exp_dir)

            old_data = {}
            if os.path.exists(old_json_path):
                with open(old_json_path, "r", encoding="utf-8") as f:
                    old_data = json.load(f)

            old_dsc_block = old_data.get("model_by_val_dsc", {})
            best_dsc_epoch = old_dsc_block.get("best_epoch", -1)
            best_val_dsc = old_dsc_block.get("best_metric_value", 0.0)

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            raw_ckpt = torch.load(ckpt_path, map_location="cpu")
            ckpt_meta = raw_ckpt if isinstance(raw_ckpt, dict) else {}
            del raw_ckpt

            model = load_my_hybrid_unet_model(
                checkpoint_path=ckpt_path,
                in_channels=in_channels,
                num_classes=num_classes,
                device=device,  # type: ignore
                strict=False,
            )

            arch = str(hparams_data.get("arch", "hybrid_dwt_glmamba_unet")).lower()
            from_scratch = bool(hparams_data.get("from_scratch", False)) or arch in ("gl_mamba_unet", "standard_unet", "swin_unetr")
            strategy = (
                "full"
                if (from_scratch or arch == "swin_umamba")
                else str(hparams_data.get("finetune_strategy", "peft")).lower()
            )
            has_pe_branch_wrapper = any(
                "original_conv" in k for k in model.state_dict().keys()
            )
            if strategy != "peft" and has_pe_branch_wrapper:
                raise RuntimeError(
                    f"Bug Injeksi PEFT: {exp_name} memakai strategy='{strategy}', "
                    f"tetapi model terbungkus CoLoRA/ProDiaL!"
                )

            model.eval()

            desc_tag = f"Best DSC ({exp_name})"
            print(f"   --> Evaluasi Model '{desc_tag}'...")

            tr_true, tr_preds, tr_probs = run_split_inference(
                model,
                train_eval_loader,
                device,
                gpu_eval_transform,
                desc=f"Eval Train ({desc_tag})",
            )
            tr_dsc_res, _ = wrap_eval_results(
                logger,
                tr_true,
                tr_preds,
                tr_probs,
                spacings_by_split["train"],
                labels_by_split["train"],
            )
            del tr_true, tr_preds, tr_probs
            gc.collect()

            va_true, va_preds, va_probs = run_split_inference(
                model,
                val_loader,
                device,
                gpu_eval_transform,
                desc=f"Eval Val ({desc_tag})",
            )
            va_dsc_res, _ = wrap_eval_results(
                logger,
                va_true,
                va_preds,
                va_probs,
                spacings_by_split["val"],
                labels_by_split["val"],
            )
            del va_true, va_preds, va_probs
            gc.collect()

            te_dsc_res = None
            if test_loader is not None:
                te_true, te_preds, te_probs = run_split_inference(
                    model,
                    test_loader,
                    device,
                    gpu_eval_transform,
                    desc=f"Testing ({desc_tag})",
                )
                te_dsc_res, _ = wrap_eval_results(
                    logger,
                    te_true,
                    te_preds,
                    te_probs,
                    spacings_by_split["test"],
                    labels_by_split["test"],
                )
                del te_true, te_preds, te_probs

            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if best_dsc_epoch == -1 and "epoch" in ckpt_meta:
                best_dsc_epoch = int(ckpt_meta["epoch"])
            if best_val_dsc == 0.0 and va_dsc_res is not None:
                best_val_dsc = va_dsc_res["global_metrics"]["mean_lesion_dsc"]

            dataset_info = old_data.get(
                "dataset_info",
                {
                    "num_channels": 2,
                    "channel_labels": ["Ischemia", "Bleeding"],
                },
            )
            hyperparameters = old_data.get("hyperparameters") or hparams_data

            payload = {
                "dataset_info": dataset_info,
                "hyperparameters": hyperparameters,
                "model_by_val_dsc": {
                    "criterion": "best_val_dsc",
                    "best_epoch": int(best_dsc_epoch),
                    "best_metric_value": round(float(best_val_dsc), 4),
                    "train_results": tr_dsc_res,
                    "val_results": va_dsc_res,
                    "test_results": te_dsc_res,
                },
            }

            with open(summary_json_path, "w", encoding="utf-8") as f:
                json.dump(_to_json_serializable(payload), f, indent=4)

            if te_dsc_res is not None:
                gm = te_dsc_res["global_metrics"]
                print(
                    f"   ✅ Tersimpan : {summary_json_path}\n"
                    f"   📊 Test Set  : DSC={gm['mean_lesion_dsc']:.4f} | "
                    f"IoU={gm['mean_lesion_iou']:.4f} | "
                    f"HD95={gm['mean_lesion_hd95']} mm | "
                    f"Slice MCC={gm['slice_cls_mcc']:.4f} | "
                    f"NLL={gm['slice_cls_nll']:.4f} | "
                    f"ECE={gm['slice_cls_ece']:.4f}"
                )

        # Bersihkan memori DataLoader grup sebelum lanjut ke grup dataset berikutnya
        del train_loader, val_loader, test_loader, train_eval_loader, spacings_by_split, labels_by_split
        gc.collect()

    print("\n" + "=" * 75)
    print("🎉 Seluruh re-evaluasi (Train, Val, Test) selesai.")
    print("=" * 75)


if __name__ == "__main__":
    recalculate_all_experiments()