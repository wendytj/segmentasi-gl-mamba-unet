import argparse
import json
import os
import shutil
import sys
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from loggers.experiment_logger import ExperimentLogger

REQUIRED_HISTORY_COLUMNS = [
    "epoch",
    "lr",
    "train_loss",
    "val_loss",
    "train_dsc",
    "val_dsc",
    "val_iou",
    "val_cls_f1",
    "val_cls_mcc",
    "patience",
]

REQUIRED_TEST_GLOBAL_KEYS = [
    "mean_lesion_dsc",
    "mean_lesion_iou",
    "mean_lesion_hd95",
    "slice_cls_accuracy",
    "slice_cls_mcc",
    "slice_cls_auc",
]


def resolve_target_dirs(targets, base_dir, scan_all=False, csv_name="training_history.csv"):
    """Resolusi daftar folder eksperimen dari argumen CLI atau hasil pemindaian --all."""
    resolved = []
    seen = set()

    def _add_if_new(path):
        abs_path = os.path.abspath(path)
        if abs_path not in seen:
            seen.add(abs_path)
            resolved.append(abs_path)

    if scan_all:
        abs_base = os.path.abspath(base_dir)
        if not os.path.isdir(abs_base):
            print(f"❌ Direktori base tidak ditemukan: {abs_base}")
            return []
        for root, dirs, files in os.walk(abs_base):
            dirs.sort()
            if csv_name in files:
                _add_if_new(root)
        return resolved

    for raw_target in targets:
        target = raw_target.strip()
        if not target:
            continue
        if os.path.isdir(target):
            _add_if_new(target)
            continue
        candidate = os.path.join(base_dir, target)
        if os.path.isdir(candidate):
            _add_if_new(candidate)
            continue
        print(f"⚠️ Folder eksperimen tidak ditemukan, dilewati: {target} (juga cek {candidate})")

    return resolved


def load_fresh_history(csv_path, dedup=False):
    """Membaca training_history.csv langsung dari disk dan memvalidasi kolom wajib."""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"File CSV tidak ditemukan: {csv_path}")

    df = pd.read_csv(csv_path)
    df = df.dropna(how="all")
    if df.empty:
        raise ValueError(f"File CSV kosong (tidak ada baris epoch): {csv_path}")

    missing_cols = [col for col in REQUIRED_HISTORY_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Kolom wajib hilang di {csv_path}: {missing_cols} | Kolom tersedia: {list(df.columns)}"
        )

    dup_mask = df.duplicated(subset=["epoch"], keep=False)
    if dup_mask.any():
        dup_epochs = sorted(df.loc[dup_mask, "epoch"].unique().tolist())
        extra_rows = int(df.duplicated(subset=["epoch"], keep="last").sum())
        if dedup:
            print(
                f"ℹ️ Epoch duplikat terdeteksi {dup_epochs} ({extra_rows} baris berlebih) — "
                "dideduplikasi di RAM (baris terbaru dipertahankan; file CSV tidak diubah)."
            )
            df = df.drop_duplicates(subset=["epoch"], keep="last").reset_index(drop=True)
        else:
            print(
                f"⚠️ Peringatan: epoch duplikat terdeteksi di CSV {dup_epochs} "
                f"({extra_rows} baris berlebih). Gunakan --dedup jika ingin menyaring di RAM."
            )

    return {col: df[col].tolist() for col in REQUIRED_HISTORY_COLUMNS}


def load_hparams_and_test_res(exp_dir, metrics_json="best_model_metrics.json", no_test_res=False):
    """Memuat hparams.json & snapshot test_results (by DSC) tanpa mengubah file di disk."""
    hparams = {}
    hparams_path = os.path.join(exp_dir, "hparams.json")
    if os.path.isfile(hparams_path):
        try:
            with open(hparams_path, "r", encoding="utf-8") as f:
                loaded_hp = json.load(f)
            if isinstance(loaded_hp, dict):
                hparams = loaded_hp
        except Exception as e:
            print(f"⚠️ Gagal membaca hparams.json ({hparams_path}): {e}")
    else:
        print(f"ℹ️ hparams.json tidak ditemukan di {exp_dir}, memakai fallback jika tersedia.")

    test_res = None
    metrics_path = os.path.join(exp_dir, metrics_json)
    if os.path.isfile(metrics_path):
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                metrics_data = json.load(f)
            if isinstance(metrics_data, dict):
                if not hparams and isinstance(metrics_data.get("hyperparameters"), dict):
                    hparams = metrics_data["hyperparameters"]
                if not no_test_res:
                    candidate = metrics_data.get("model_by_val_dsc", {}).get("test_results")
                    if isinstance(candidate, dict):
                        global_m = candidate.get("global_metrics", candidate)
                        if isinstance(global_m, dict) and all(
                            k in global_m for k in REQUIRED_TEST_GLOBAL_KEYS
                        ):
                            test_res = candidate
                        else:
                            print(
                                f"ℹ️ global_metrics di {metrics_json} belum lengkap, "
                                "summary card dibuat tanpa blok Final Test Benchmark."
                            )
        except Exception as e:
            print(f"⚠️ Gagal membaca {metrics_json} ({metrics_path}): {e}")
    elif not no_test_res:
        print(
            f"ℹ️ {metrics_json} tidak ditemukan di {exp_dir}, "
            "summary card dibuat tanpa blok Final Test Benchmark."
        )

    return hparams, test_res


def reset_plots_dir(plots_dir):
    """Menghapus folder plots lama (jika ada) lalu membuat folder plots baru yang kosong."""
    if os.path.islink(plots_dir) or os.path.isfile(plots_dir):
        os.unlink(plots_dir)
    elif os.path.isdir(plots_dir):
        shutil.rmtree(plots_dir)
    os.makedirs(plots_dir, exist_ok=True)


def replot_experiment(
    exp_dir,
    csv_name="training_history.csv",
    metrics_json="best_model_metrics.json",
    dashboard_name="training_dashboard.png",
    no_test_res=False,
    dedup=False,
):
    """Generate ulang training_dashboard.png dan isi folder plots/ dari CSV fresh di disk."""
    csv_path = os.path.join(exp_dir, csv_name)
    print("=" * 72)
    print(f"📂 Eksperimen : {exp_dir}")
    print(f"📄 Sumber CSV : {csv_path}")

    # 1. Baca & validasi CSV terlebih dahulu sebelum menghapus folder plots lama
    history = load_fresh_history(csv_path, dedup=dedup)
    epochs = history["epoch"]
    print(
        f"✅ CSV terbaca: {len(epochs)} baris "
        f"(epoch {min(epochs)} s/d {max(epochs)})"
    )

    # 2. Baca hparams & optional test_res tanpa menulis ulang hparams.json
    hparams, test_res = load_hparams_and_test_res(
        exp_dir, metrics_json=metrics_json, no_test_res=no_test_res
    )

    # 3. Hapus folder plots lama, buat folder baru
    plots_dir = os.path.join(exp_dir, "plots")
    existed = os.path.exists(plots_dir) or os.path.islink(plots_dir)
    reset_plots_dir(plots_dir)
    if existed:
        print(f"🗑️ Folder plots lama dihapus & dibuat ulang: {plots_dir}")
    else:
        print(f"📁 Folder plots baru dibuat: {plots_dir}")

    # 4. Isi ulang folder plots & dashboard memakai ExperimentLogger resmi repo
    logger = ExperimentLogger(save_dir=exp_dir, hparams=None)
    logger.hparams = hparams
    logger.history = history
    logger.plot_learning_curves(
        test_res=test_res,
        filename=dashboard_name,
        save_individual=True,
    )

    generated = sorted(f for f in os.listdir(plots_dir) if f.lower().endswith(".png"))
    print(f"✨ File di plots/ ({len(generated)} PNG): {', '.join(generated)}")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate ulang folder plots/ (hapus lama, buat baru, isi ulang) "
            "dan training_dashboard.png langsung dari training_history.csv di disk."
        )
    )
    parser.add_argument(
        "targets",
        nargs="*",
        help=(
            "Path folder eksperimen (mis. logs/swin-unetr-fs) atau nama folder "
            "di dalam --base_dir (mis. swin-unetr-fs)."
        ),
    )
    parser.add_argument(
        "--base_dir",
        type=str,
        default="logs",
        help="Direktori induk default saat target berupa nama folder atau memakai --all (default: logs).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Proses semua subfolder di dalam --base_dir yang memiliki file CSV target.",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="training_history.csv",
        help="Nama file CSV riwayat pelatihan di dalam folder eksperimen (default: training_history.csv).",
    )
    parser.add_argument(
        "--metrics_json",
        type=str,
        default="best_model_metrics.json",
        help="Nama file JSON hasil evaluasi untuk blok Final Test Benchmark (default: best_model_metrics.json).",
    )
    parser.add_argument(
        "--dashboard",
        type=str,
        default="training_dashboard.png",
        help="Nama file dashboard 6-in-1 di dalam folder eksperimen (default: training_dashboard.png).",
    )
    parser.add_argument(
        "--no_test_res",
        action="store_true",
        help="Jangan muat blok Final Test Benchmark dari best_model_metrics.json.",
    )
    parser.add_argument(
        "--dedup",
        action="store_true",
        help="Saring baris epoch duplikat di RAM (simpan baris terbaru) tanpa mengubah file CSV di disk.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.all and not args.targets:
        print(
            "❌ Berikan minimal satu folder eksperimen atau gunakan flag --all.\n"
            "Contoh:\n"
            "  python replot.py logs/swin-unetr-fs\n"
            "  python replot.py swin-unetr-fs\n"
            "  python replot.py --base_dir logs-vastai --all"
        )
        sys.exit(2)

    exp_dirs = resolve_target_dirs(
        targets=args.targets,
        base_dir=args.base_dir,
        scan_all=args.all,
        csv_name=args.csv,
    )
    if not exp_dirs:
        print("❌ Tidak ada folder eksperimen valid yang ditemukan.")
        sys.exit(1)

    success = 0
    failed = 0
    for exp_dir in exp_dirs:
        try:
            replot_experiment(
                exp_dir=exp_dir,
                csv_name=args.csv,
                metrics_json=args.metrics_json,
                dashboard_name=args.dashboard,
                no_test_res=args.no_test_res,
                dedup=args.dedup,
            )
            success += 1
        except Exception as e:
            failed += 1
            print(f"❌ Gagal replot {exp_dir}: {e}")

    print("=" * 72)
    print(f"🏁 Selesai | Berhasil: {success} | Gagal: {failed}")
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
