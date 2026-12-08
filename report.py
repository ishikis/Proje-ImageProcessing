from __future__ import annotations

import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from pipeline import (
    PipelineConfig,
    discover_sequences,
    evaluate_predictions,
    process_image,
    read_tiff,
    run_frames,
)


def _package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "kurulu değil"


def _sequence_code(value: Any) -> str:
    return str(value).zfill(2)


def _write_flowchart(path: Path, config: PipelineConfig) -> None:
    intensity = (
        f"Percentile contrast p{config.low_percentile:g}–p{config.high_percentile:g}"
        if config.contrast_enabled
        else "Orijinal yoğunluk ölçeği"
    )
    if config.intensity_transform == "equalize":
        intensity += " + histogram eşitleme"
    elif config.intensity_transform == "clahe":
        intensity += " + CLAHE"
    filter_labels = {
        "none": "Filtre yok",
        "gaussian3": "Gaussian 3 × 3",
        "gaussian5": "Gaussian 5 × 5",
        "median3": "Median 3 × 3",
        "sharpen": "Keskinleştirme 3 × 3",
    }
    morphology_labels = {
        "none": "Morfoloji yok",
        "erode": "Erosion",
        "dilate": "Dilation",
        "open": "Opening",
        "close": "Closing",
        "open_then_close": "Opening → Closing",
        "close_then_open": "Closing → Opening",
    }
    fig, axis = plt.subplots(figsize=(8.27, 11.69))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    steps = [
        ("Gri-seviye TIFF", "1024 × 1024 · uint8"),
        (intensity, f"gamma={config.gamma:g}"),
        (filter_labels[config.filter_method], "uzamsal filtre"),
        (f"{config.threshold_method} eşikleme", f"{config.foreground} ön plan"),
        (
            morphology_labels[config.morphology],
            f"eliptik {config.kernel_size} × {config.kernel_size} · {config.morphology_iterations} iterasyon",
        ),
        ("Bağlı bileşen + alan filtresi", f"min_area = {config.min_area} piksel"),
        ("Hücre sayısı ve görselleştirme", "8-bağlantılı bileşen sayısı"),
    ]
    y_positions = np.linspace(0.91, 0.12, len(steps))
    for index, ((title, detail), y) in enumerate(zip(steps, y_positions)):
        axis.text(
            0.5,
            y,
            f"{title}\n{detail}",
            ha="center",
            va="center",
            fontsize=11,
            bbox={"boxstyle": "round,pad=0.6", "facecolor": "#eaf2f8", "edgecolor": "#2874a6"},
        )
        if index < len(steps) - 1:
            axis.annotate(
                "",
                xy=(0.5, y_positions[index + 1] + 0.055),
                xytext=(0.5, y - 0.055),
                arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "#34495e"},
            )
    fig.suptitle("Şekil 1. Nihai görüntü işleme pipeline’ı", fontsize=15, y=0.97)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _make_intensity_and_morphology_figure(image: np.ndarray, path: Path) -> None:
    configs = [
        ("Orijinal 8-bit", PipelineConfig(contrast_enabled=False)),
        ("Percentile contrast", PipelineConfig()),
        (
            "Histogram eşitleme",
            PipelineConfig(contrast_enabled=False, intensity_transform="equalize"),
        ),
        ("CLAHE", PipelineConfig(contrast_enabled=False, intensity_transform="clahe")),
    ]
    fig = plt.figure(figsize=(8.27, 11.69))
    grid = fig.add_gridspec(4, 4, left=0.08, right=0.97, top=0.94, bottom=0.04, hspace=0.52)
    fig.suptitle("Şekil 2–3. Yoğunluk dönüşümü, histogram ve morfoloji karşılaştırmaları", fontsize=13)
    for column, (label, config) in enumerate(configs):
        output = process_image(image, config)
        img_axis = fig.add_subplot(grid[0, column])
        img_axis.imshow(output["processed"], cmap="gray", vmin=0, vmax=255)
        img_axis.set_title(label, fontsize=8)
        img_axis.axis("off")
        hist_axis = fig.add_subplot(grid[1, column])
        hist_axis.hist(output["processed"].ravel(), bins=32, range=(0, 256), color="#2874a6")
        hist_axis.set_title("Histogram", fontsize=7)
        hist_axis.tick_params(labelsize=6)

    morphology_configs = [
        ("Ham Otsu maskesi", "none", 3),
        ("Erosion 3×3", "erode", 3),
        ("Dilation 3×3", "dilate", 3),
        ("Opening 3×3", "open", 3),
        ("Closing 3×3", "close", 3),
        ("Closing 5×5", "close", 5),
    ]
    for index, (label, morphology, size) in enumerate(morphology_configs):
        row, column = 2 + index // 3, index % 3
        axis = fig.add_subplot(grid[row, column])
        output = process_image(
            image,
            PipelineConfig(morphology=morphology, kernel_size=size),
        )
        axis.imshow(output["mask"], cmap="gray", vmin=0, vmax=255)
        axis.set_title(f"{label} · sayım={output['count']}", fontsize=8)
        axis.axis("off")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _make_pipeline_figure(
    image: np.ndarray, config: PipelineConfig, path: Path, filename: str
) -> None:
    output = process_image(image, config)
    fig, axes = plt.subplots(1, 4, figsize=(11.69, 4.5))
    panels = [
        (image, "Orijinal TIFF", "gray"),
        (output["processed"], "Ön işlenmiş", "gray"),
        (output["mask"], "Segmentasyon maskesi", "gray"),
        (output["overlay"], "Bileşenler", None),
    ]
    for axis, (panel, title, cmap) in zip(axes, panels):
        axis.imshow(panel, cmap=cmap)
        axis.set_title(title, fontsize=9)
        axis.axis("off")
    fig.suptitle(f"Şekil 4. Nihai pipeline aşamaları · {filename} · hücre sayımı={output['count']}")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _make_temporal_figure(test_rows: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(8.27, 9.5), sharey=False)
    for axis, (block, rows) in zip(axes, test_rows.groupby("test_block", sort=True)):
        rows = rows.sort_values("frame")
        axis.plot(rows["frame"], rows["reference_count"], marker="o", label="Gerçek")
        axis.plot(
            rows["frame"],
            rows["baseline_predicted_count"],
            marker="s",
            label="Baseline",
        )
        axis.plot(
            rows["frame"],
            rows["final_predicted_count"],
            marker="^",
            label="Nihai pipeline",
        )
        axis.set_title(f"Test bloğu {block}")
        axis.set_xlabel("Kare")
        axis.set_ylabel("Hücre sayısı")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8, ncol=3)
    fig.suptitle("Şekil 5. Test bloklarında zamansal hücre sayımı", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _make_error_examples(
    dataset_dir: Path,
    test_rows: pd.DataFrame,
    final_config: PipelineConfig,
    path: Path,
) -> None:
    test_rows = test_rows.copy()
    test_rows["relative_gain"] = (
        test_rows["baseline_absolute_error"] - test_rows["final_absolute_error"]
    )
    best_gain = test_rows.sort_values("relative_gain", ascending=False).iloc[0]
    hardest = test_rows.sort_values("final_absolute_error").iloc[-1]
    baseline_wins = test_rows[test_rows["relative_gain"] < 0]
    if not baseline_wins.empty:
        baseline_example = baseline_wins.sort_values("relative_gain").iloc[0]
        baseline_label = "Baseline daha iyi · zorlayıcı örnek"
    else:
        baseline_example = test_rows.sort_values("final_absolute_error").iloc[-2]
        baseline_label = "İkinci yüksek hata · zorlayıcı örnek"
    examples = [
        ("Baseline’a göre en iyi iyileşme · exact değil", best_gain),
        ("Nihai pipeline’da en yüksek hata", hardest),
        (baseline_label, baseline_example),
    ]
    baseline_config = PipelineConfig(contrast_enabled=False, threshold_method="otsu")
    fig, axes = plt.subplots(3, 3, figsize=(11.69, 10.5))
    for row_index, (label, record) in enumerate(examples):
        image_path = dataset_dir / _sequence_code(record["sequence"]) / str(record["filename"])
        image = read_tiff(image_path)
        final_output = process_image(image, final_config)
        baseline_output = process_image(image, baseline_config)
        axes[row_index, 0].imshow(image, cmap="gray")
        axes[row_index, 0].set_title(f"{label}\n{record['filename']}", fontsize=9)
        axes[row_index, 1].imshow(baseline_output["overlay"])
        axes[row_index, 1].set_title(
            f"Baseline: {int(record['baseline_predicted_count'])}"
            f" · gerçek: {int(record['reference_count'])}",
            fontsize=8,
        )
        axes[row_index, 2].imshow(final_output["overlay"])
        axes[row_index, 2].set_title(
            f"Nihai: {int(record['final_predicted_count'])}"
            f" · |hata|={int(record['final_absolute_error'])}",
            fontsize=8,
        )
        for axis in axes[row_index]:
            axis.axis("off")
    fig.suptitle(
        "Şekil 6. Göreli iyileşme, yüksek hata ve zorlayıcı sayım örnekleri",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _add_cover_dataset_page(
    pdf: PdfPages,
    title: str,
    paragraphs: list[str],
    columns: list[str],
    rows: list[list[Any]],
) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.07, 0.96, title, fontsize=16, weight="bold", va="top")
    y = 0.89
    for paragraph in paragraphs:
        fig.text(0.07, y, paragraph, fontsize=8.5, va="top", wrap=True)
        y -= 0.09 if len(paragraph) < 280 else 0.11
    fig.text(
        0.07,
        0.54,
        "Tablo 1. Geliştirme, doğrulama ve test kareleri",
        fontsize=9,
        weight="bold",
    )
    axis = fig.add_axes([0.06, 0.04, 0.88, 0.48])
    axis.axis("off")
    table = axis.table(cellText=rows, colLabels=columns, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(6.8)
    table.scale(1, 1.0)
    for (row, _), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#d6eaf8")
            cell.set_text_props(weight="bold")
    pdf.savefig(fig)
    plt.close(fig)


def _add_table_page(
    pdf: PdfPages,
    title: str,
    columns: list[str],
    rows: list[list[Any]],
    font_size: float = 7,
    row_scale: float = 1.0,
    note: str = "",
) -> None:
    fig, axis = plt.subplots(figsize=(8.27, 11.69))
    axis.axis("off")
    fig.suptitle(title, fontsize=15, y=0.97)
    table = axis.table(
        cellText=rows,
        colLabels=columns,
        cellLoc="center",
        loc="center",
        bbox=[0.02, 0.1, 0.96, 0.8],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1, row_scale)
    for (row, _), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#d6eaf8")
            cell.set_text_props(weight="bold")
    if note:
        fig.text(0.07, 0.05, note, fontsize=8, va="bottom", wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


def _add_figure_page(pdf: PdfPages, title: str, image_path: Path, note: str = "") -> None:
    fig, axis = plt.subplots(figsize=(8.27, 11.69))
    axis.axis("off")
    image = plt.imread(image_path)
    axis.imshow(image)
    fig.suptitle(title, fontsize=14, y=0.97)
    if note:
        fig.text(0.07, 0.035, note, fontsize=8, wrap=True)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def create_report(dataset_dir: str | Path, output_dir: str | Path) -> Path:
    dataset_root = Path(dataset_dir)
    output_root = Path(output_dir)
    required = (
        "selected_frames.csv",
        "experiments.csv",
        "validation_results.csv",
        "final_pipeline.json",
        "test_predictions_locked.csv",
        "test_results.csv",
        "test_metrics.csv",
    )
    for name in required:
        if not (output_root / name).is_file():
            raise FileNotFoundError(f"Rapor girdisi bulunamadı: {output_root / name}")

    selected_for_analysis = pd.read_csv(
        output_root / "selected_frames.csv", dtype={"sequence": str}
    )
    development = [
        {**row, "frame": int(row["frame"])}
        for row in selected_for_analysis.to_dict("records")
        if row["split"] == "development"
    ]
    density_path = output_root / "density_transform_comparison.csv"
    if not density_path.is_file():
        density_configs = [
            ("identity_uint8", PipelineConfig(contrast_enabled=False)),
            (
                "histogram_equalization_raw",
                PipelineConfig(contrast_enabled=False, intensity_transform="equalize"),
            ),
            (
                "clahe_raw",
                PipelineConfig(contrast_enabled=False, intensity_transform="clahe"),
            ),
            ("percentile_contrast", PipelineConfig()),
        ]
        density_rows = []
        for name, config in density_configs:
            frame_rows = run_frames(
                dataset_root, development, config, include_reference=True
            )
            density_rows.append(
                {
                    "experiment": name,
                    **evaluate_predictions(frame_rows),
                    "config_json": json.dumps(config.__dict__, ensure_ascii=False),
                }
            )
        pd.DataFrame(density_rows).to_csv(
            density_path, index=False, encoding="utf-8-sig"
        )

    kernel_path = output_root / "morphology_kernel_comparison.csv"
    if not kernel_path.is_file():
        kernel_rows = []
        for morphology in ("open", "close"):
            for size in (3, 5):
                config = PipelineConfig(morphology=morphology, kernel_size=size)
                frame_rows = run_frames(
                    dataset_root, development, config, include_reference=True
                )
                kernel_rows.append(
                    {
                        "experiment": f"otsu_{morphology}_{size}",
                        "morphology": morphology,
                        "kernel_size": size,
                        **evaluate_predictions(frame_rows),
                        "config_json": json.dumps(config.__dict__, ensure_ascii=False),
                    }
                )
        pd.DataFrame(kernel_rows).to_csv(
            kernel_path, index=False, encoding="utf-8-sig"
        )

    characteristics_path = output_root / "dataset_characteristics.csv"
    if not characteristics_path.is_file():
        characteristics = []
        for sequence, paths in discover_sequences(dataset_root).items():
            for index in sorted(set((0, len(paths) // 2, len(paths) - 1))):
                sample_path = paths[index]
                image = read_tiff(sample_path)
                characteristics.append(
                    {
                        "sequence": sequence,
                        "filename": sample_path.name,
                        "height": image.shape[0],
                        "width": image.shape[1],
                        "dtype": str(image.dtype),
                        "minimum": int(image.min()),
                        "maximum": int(image.max()),
                        "mean": float(image.mean()),
                        "p01": float(np.percentile(image, 1)),
                        "p50": float(np.percentile(image, 50)),
                        "p99": float(np.percentile(image, 99)),
                        "nonzero_fraction": float(np.count_nonzero(image) / image.size),
                    }
                )
        pd.DataFrame(characteristics).to_csv(
            characteristics_path, index=False, encoding="utf-8-sig"
        )

    figures_dir = output_root / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    selected = pd.read_csv(output_root / "selected_frames.csv", dtype={"sequence": str})
    experiments = pd.read_csv(output_root / "experiments.csv")
    experiments = experiments[~experiments["name"].str.startswith("validation_")]
    density_results = pd.read_csv(density_path)
    validation = pd.read_csv(output_root / "validation_results.csv")
    final_pipeline = json.loads((output_root / "final_pipeline.json").read_text(encoding="utf-8"))
    test_rows = pd.read_csv(output_root / "test_results.csv", dtype={"sequence": str})
    test_metrics = pd.read_csv(output_root / "test_metrics.csv")
    kernel_results = pd.read_csv(output_root / "morphology_kernel_comparison.csv")
    characteristics = pd.read_csv(output_root / "dataset_characteristics.csv", dtype={"sequence": str})
    final_config = PipelineConfig(**final_pipeline["config"])

    development = selected[selected["split"] == "development"].sort_values("frame")
    representative = development.iloc[0]
    original = read_tiff(dataset_root / str(representative["sequence"]) / str(representative["filename"]))
    intensity_figure = figures_dir / "figure2_3_intensity_morphology.png"
    _make_intensity_and_morphology_figure(original, intensity_figure)

    validation_example = selected[selected["split"] == "validation"].iloc[0]
    validation_image = read_tiff(
        dataset_root / str(validation_example["sequence"]) / str(validation_example["filename"])
    )
    pipeline_figure = figures_dir / "figure4_final_pipeline.png"
    _make_pipeline_figure(
        validation_image,
        final_config,
        pipeline_figure,
        str(validation_example["filename"]),
    )

    temporal_figure = figures_dir / "figure5_temporal_counts.png"
    _make_temporal_figure(test_rows, temporal_figure)
    error_figure = figures_dir / "figure6_counting_examples.png"
    _make_error_examples(dataset_root, test_rows, final_config, error_figure)
    flowchart_figure = figures_dir / "figure1_pipeline.png"
    _write_flowchart(flowchart_figure, final_config)

    report_path = output_root / "technical_report.pdf"
    validation_frames = ", ".join(selected[selected["split"] == "validation"]["filename"].astype(str))
    block_text = []
    for block, rows in selected[selected["split"] == "test"].groupby("test_block", sort=True):
        names = ", ".join(rows.sort_values("frame")["filename"].astype(str))
        block_text.append(f"Test bloğu {block}: {names}")
    split_labels = {
        "development": "Geliştirme",
        "validation": "Doğrulama",
        "test": "Test",
    }
    data_rows = []
    for row in selected.sort_values(["split", "sequence", "frame"]).itertuples():
        block = "-" if pd.isna(row.test_block) else str(int(row.test_block))
        data_rows.append(
            [
                str(row.sequence),
                str(int(row.frame)),
                str(row.filename),
                split_labels[row.split],
                block,
            ]
        )
    profile_text = []
    for sequence, rows in characteristics.groupby("sequence", sort=True):
        profile_text.append(
            f"{sequence}: {int(rows.iloc[0]['width'])}×{int(rows.iloc[0]['height'])} "
            f"{rows.iloc[0]['dtype']}, temsilî p99 aralığı "
            f"{rows['p99'].min():.1f}–{rows['p99'].max():.1f}"
        )
    selection_text = (
        f"Seed = {final_pipeline['seed']} (öğrenci numarasının son 5 hanesi + 2026). "
        f"Sequence 01’den {len(development)} geliştirme ve "
        f"{len(validation_frames.split(', '))} doğrulama karesi; Sequence 02’den "
        f"üç adet beş karelik test bloğu seçildi. " + " ".join(block_text)
    )
    versions = (
        f"Python {platform.python_version()}; OpenCV {_package_version('opencv-python-headless')}; "
        f"NumPy {_package_version('numpy')}; tifffile {_package_version('tifffile')}; "
        f"Matplotlib {_package_version('matplotlib')}; pandas {_package_version('pandas')}."
    )
    baseline = test_metrics[test_metrics["method"] == "baseline"].iloc[0]
    final_metrics = test_metrics[test_metrics["method"] == "final"].iloc[0]
    mae_gain = 100 * (baseline["mae"] - final_metrics["mae"]) / baseline["mae"]
    best_dev = experiments.loc[experiments["mae"].idxmin()]
    adaptive_dev = experiments[experiments["name"] == "adaptive_threshold"].iloc[0]
    equalize_dev = experiments[experiments["name"] == "histogram_equalization"].iloc[0]

    experiment_table = []
    for row in experiments.itertuples():
        config = json.loads(row.config_json)
        intensity = "percentile" if config["contrast_enabled"] else "none"
        if config["intensity_transform"] != "none":
            intensity += f"+{config['intensity_transform']}"
        experiment_table.append(
            [
                row.name,
                intensity,
                config["filter_method"],
                config["threshold_method"],
                f"{config['morphology']} {config['kernel_size']}×{config['kernel_size']}",
                f"{row.mae:.2f}",
                f"{row.rmse:.2f}",
            ]
        )
    supplementary_kernel_rows = []
    for row in kernel_results.itertuples():
        if (row.morphology, int(row.kernel_size)) not in {("open", 5), ("close", 3)}:
            continue
        supplementary_kernel_rows.append(
            [
                f"kernel_{row.morphology}_{int(row.kernel_size)}",
                "percentile",
                "none",
                "otsu",
                f"{row.morphology} {int(row.kernel_size)}×{int(row.kernel_size)}",
                f"{row.mae:.2f}",
                f"{row.rmse:.2f}",
            ]
        )
    experiment_table.extend(supplementary_kernel_rows)
    for row in density_results.itertuples():
        if row.experiment in {"identity_uint8", "percentile_contrast"}:
            continue
        config = json.loads(row.config_json)
        experiment_table.append(
            [
                row.experiment,
                config["intensity_transform"]
                if config["intensity_transform"] != "none"
                else "percentile",
                config["filter_method"],
                config["threshold_method"],
                f"{config['morphology']} {config['kernel_size']}×{config['kernel_size']}",
                f"{row.mae:.2f}",
                f"{row.rmse:.2f}",
            ]
        )

    validation_table = [
        [
            str(row.pipeline),
            f"{row.mae:.2f}",
            f"{row.rmse:.2f}",
            f"{row.mean_seconds:.4f}",
            "Seçildi" if row.pipeline == final_pipeline["selected_pipeline"] else "",
        ]
        for row in validation.itertuples()
    ]
    test_table = [
        [
            str(row.filename),
            str(int(row.reference_count)),
            str(int(row.baseline_predicted_count)),
            str(int(row.final_predicted_count)),
            str(int(row.baseline_absolute_error)),
            str(int(row.final_absolute_error)),
        ]
        for row in test_rows.sort_values(["test_block", "frame"]).itertuples()
    ]
    metric_table = [
        [
            str(row.method),
            f"{row.mae:.2f}",
            f"{row.rmse:.2f}",
            f"{row.bias:+.2f}",
            f"{row.exact_accuracy:.1%}",
            f"{row.mean_seconds:.4f}",
        ]
        for row in test_metrics.itertuples()
    ]
    kernel_table = [
        [
            str(row.morphology),
            f"{int(row.kernel_size)}×{int(row.kernel_size)}",
            f"{row.mae:.2f}",
            f"{row.rmse:.2f}",
        ]
        for row in kernel_results.itertuples()
    ]

    with PdfPages(report_path) as pdf:
        _add_cover_dataset_page(
            pdf,
            "Klasik Görüntü İşleme ile Hücre Sayımı",
            [
                "Teknik proje raporu · Cell Tracking Challenge Fluo-N2DH-GOWT1. Amaç, klasik görüntü işleme yöntemlerini deneysel olarak karşılaştırıp hücre sayımı için pipeline seçmektir.",
                "Yoğunluk dönüşümü, filtreleme, eşikleme ve morfoloji seçenekleri kontrollü deneylerle karşılaştırıldı; nihai pipeline doğrulamayla seçilip kör testte baseline ile kıyaslandı.",
                "01 ve 02 sekansları etiketli eğitim arşivindendir. Referans sayısı TRA etiketlerindeki pozitif kimliklerden elde edilir; bağlı bileşen sayısıyla aynı olmak zorunda değildir.",
                selection_text,
                "Temsilî görüntüler: " + "; ".join(profile_text) + f". Yazılım sürümleri: {versions}",
            ],
            ["Sekans", "Kare", "Dosya", "Veri grubu", "Test bloğu"],
            data_rows,
        )

        flow_fig = plt.imread(flowchart_figure)
        fig, axis = plt.subplots(figsize=(8.27, 11.69))
        axis.imshow(flow_fig)
        axis.axis("off")
        fig.suptitle("Yöntem ve nihai pipeline", fontsize=15, y=0.97)
        fig.text(
            0.08,
            0.04,
            "Şekil 1. Nihai pipeline akışı. Pipeline doğrulama MAE’sine, eşitlik halinde RMSE ve süreye göre seçilmiştir. "
            f"Seçilen yapılandırma: {json.dumps(final_pipeline['config'], ensure_ascii=False)}",
            fontsize=8,
            wrap=True,
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        _add_table_page(
            pdf,
            "Tablo 2. Geliştirme deneyleri",
            ["Deney", "Yoğunluk", "Filtre", "Eşik", "Morfoloji/kernel", "MAE", "RMSE"],
            experiment_table,
            font_size=6.5,
            note=(
                f"En düşük geliştirme MAE: {best_dev['name']} ({best_dev['mae']:.2f}). "
                f"Histogram eşitleme MAE={equalize_dev['mae']:.1f}; adaptif eşik MAE={adaptive_dev['mae']:.1f}; "
                "bu iki ayar geliştirme verisinde belirgin aşırı sayım üretmiştir."
            ),
        )

        _add_figure_page(
            pdf,
            "Yoğunluk, histogram ve morfoloji karşılaştırmaları",
            intensity_figure,
            f"Şekil 2: aynı geliştirme karesinde yoğunluk dönüşümleri ve histogramları. "
            f"Şekil 3: erode/dilate/open/close maskeleri ve kernel boyutu karşılaştırması. "
            f"İzole yoğunluk dönüşümü MAE'leri: "
            + ", ".join(
                f"{row.experiment}={row.mae:.2f}"
                for row in density_results.itertuples()
            )
            + ". "
            "Kernel MAE/RMSE (10 geliştirme karesi): "
            + "; ".join(
                f"{row[0]} {row[1]}: MAE {row[2]}, RMSE {row[3]}"
                for row in kernel_table
            ),
        )

        fig, axes = plt.subplots(2, 1, figsize=(8.27, 11.69), gridspec_kw={"height_ratios": [0.8, 1.2]})
        axes[0].axis("off")
        validation_artist = axes[0].table(
            cellText=validation_table,
            colLabels=["Pipeline", "MAE", "RMSE", "sn/kare", "Seçim"],
            cellLoc="center",
            loc="center",
        )
        validation_artist.auto_set_font_size(False)
        validation_artist.set_fontsize(8)
        axes[0].set_title("Tablo 3. Doğrulama karşılaştırması", fontsize=11)
        pipeline_image = plt.imread(pipeline_figure)
        axes[1].imshow(pipeline_image)
        axes[1].axis("off")
        axes[1].set_title("Şekil 4. Nihai pipeline’ın aşama çıktıları", fontsize=10)
        fig.suptitle("Doğrulama ve görsel sonuçlar", fontsize=14)
        fig.tight_layout(rect=(0, 0.03, 1, 0.96))
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        fig, axes = plt.subplots(
            2,
            1,
            figsize=(8.27, 11.69),
            gridspec_kw={"height_ratios": [3.2, 1]},
        )
        axes[0].axis("off")
        axes[0].set_title("Tablo 4. Kare bazlı bağımsız test sonuçları", fontsize=10)
        test_artist = axes[0].table(
            cellText=test_table,
            colLabels=["Kare", "Gerçek", "Baseline", "Nihai", "Baseline |hata|", "Nihai |hata|"],
            cellLoc="center",
            loc="center",
        )
        test_artist.auto_set_font_size(False)
        test_artist.set_fontsize(6.5)
        axes[1].axis("off")
        axes[1].set_title("Tablo 5. Özet metrikler", fontsize=10)
        metrics_artist = axes[1].table(
            cellText=metric_table,
            colLabels=["Yöntem", "MAE", "RMSE", "Bias", "Exact", "sn/kare"],
            cellLoc="center",
            loc="center",
        )
        metrics_artist.auto_set_font_size(False)
        metrics_artist.set_fontsize(8)
        fig.suptitle("Bağımsız test performansı", fontsize=14)
        fig.text(
            0.07,
            0.035,
            f"Nihai pipeline test MAE’sini baseline’a göre %{mae_gain:.1f} düşürmüştür. "
            f"Test bias’ı iki yöntemde de pozitiftir. Kernel MAE (geliştirme kümesi): "
            + "; ".join(
                f"{row['morphology']} {int(row['kernel_size'])}×{int(row['kernel_size'])}: {row['mae']:.2f}"
                for row in kernel_results.to_dict("records")
            ),
            fontsize=7.5,
            wrap=True,
        )
        fig.tight_layout(rect=(0.02, 0.06, 0.98, 0.95))
        pdf.savefig(fig)
        plt.close(fig)

        _add_figure_page(
            pdf,
            "Şekil 5. Üç ayrı test bloğunda zamansal hücre sayısı",
            temporal_figure,
            "Her blokta gerçek hücre sayısı, sabit baseline tahmini ve nihai pipeline tahmini gösterilmiştir. "
            "Bloklar ayrı zaman segmentleridir; aradaki kareler test analizi kapsamında değildir.",
        )

        improvement = (
            f"Test MAE: baseline {baseline['mae']:.2f}, nihai {final_metrics['mae']:.2f}; "
            f"nihai yöntem relatif olarak %{mae_gain:.1f} daha düşük MAE vermiştir. "
            f"Doğrulama MAE’si {float(validation.loc[validation['pipeline'] == final_pipeline['selected_pipeline'], 'mae'].iloc[0]):.2f} "
            f"iken test MAE’si {final_metrics['mae']:.2f} olmuştur; sekanslar arası genelleme farkı tartışılmalıdır."
        )
        discussion = (
            f"{improvement}\n\n"
            "İki yöntemde de bias pozitif ve tam doğru sayım oranı sıfırdır; her iki yöntem de hücre sayılarını sistematik olarak yüksek tahmin etmiştir. "
            "Nihai yöntemin testte baseline’dan iyi olması, her karede doğru saydığı anlamına gelmez. "
            "Bağlı bileşen sayımı temas eden hücreleri birleştirebilir; arka plan yoğunluk değişimleri ve hücrelerin parlaklık farklılıkları eşiklemeyi etkileyebilir.\n\n"
            f"Geliştirmede en düşük MAE {best_dev['name']} ({best_dev['mae']:.2f}) ile elde edilmiştir; doğrulamada başka bir konfigürasyon seçilmiştir. "
            "Bu durum doğrulamanın seçim için kullanılmasının ve geliştirme başarısının test genellemesini garanti etmediğinin önemini gösterir.\n\n"
            f"Yazılım: {versions}\n"
            "Kaynaklar: Ulman et al., Nature Methods 14, 1141–1152 (2017), Cell Tracking Challenge; "
            "Otsu, IEEE Trans. SMC 9(1), 62–66 (1979); Zuiderveld, Graphics Gems IV (1994), CLAHE; "
            "Bradski, Dr. Dobb’s Journal (2000), OpenCV; Haralick, Sternberg & Zhuang, IEEE TPAMI 9(4), 532–550 (1987), morfoloji."
        )
        qualitative = plt.imread(error_figure)
        fig = plt.figure(figsize=(8.27, 11.69))
        axis = fig.add_axes([0.06, 0.56, 0.88, 0.34])
        axis.imshow(qualitative)
        axis.axis("off")
        fig.text(0.07, 0.50, "Tartışma, sınırlılıklar ve kaynakça", fontsize=13, weight="bold")
        fig.text(0.07, 0.46, discussion, fontsize=8.5, va="top", wrap=True)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    return report_path


if __name__ == "__main__":
    root = Path(__file__).parent
    print(create_report(root / "Fluo-N2DH-GOWT1", root / "results"))
