from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from pipeline import (
    PipelineConfig,
    count_reference,
    default_experiments,
    discover_sequences,
    evaluate_predictions,
    frame_number,
    process_image,
    read_tiff,
    run_frames,
    save_experiment,
    select_frames,
)


st.set_page_config(page_title="Hücre Sayımı Laboratuvarı", page_icon="🔬", layout="wide")
st.title("Hücre Sayımı Laboratuvarı")
st.caption("Klasik görüntü işleme · tekrarlanabilir deneyler · kör test değerlendirmesi")

default_dataset = Path(__file__).parent / "Fluo-N2DH-GOWT1"
with st.sidebar:
    st.header("Veri ve kayıt")
    dataset_text = st.text_input("Veri seti klasörü", str(default_dataset))
    output_dir = Path(__file__).parent / "results"

dataset_dir = Path(dataset_text).expanduser()
if not dataset_dir.is_dir():
    st.error(f"Veri klasörü bulunamadı: {dataset_dir}")
    st.stop()

try:
    sequences = discover_sequences(dataset_dir)
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()

selection_path = output_dir / "selected_frames.csv"
if "selected_frames" not in st.session_state and selection_path.is_file():
    st.session_state.selected_frames = pd.read_csv(
        selection_path, dtype={"sequence": str}
    ).to_dict("records")
if "seed" not in st.session_state and st.session_state.get("selected_frames"):
    st.session_state.seed = int(st.session_state.selected_frames[0]["seed"])
locked_path = output_dir / "test_predictions_locked.csv"
if "locked_predictions" not in st.session_state and locked_path.is_file():
    st.session_state.locked_predictions = pd.read_csv(
        locked_path, dtype={"sequence": str}
    ).to_dict("records")
if "current_config" not in st.session_state:
    st.session_state.current_config = asdict(PipelineConfig())


# Oturumdan seçilen kareler arasından belirli veri ayrımına ait satırları döndürür.
def selected_group(split: str) -> list[dict]:
    selected = st.session_state.get("selected_frames", [])
    return [dict(row) for row in selected if row["split"] == split]


# Seçilen kareleri CSV'ye kaydedip Streamlit oturum durumunu günceller.
def save_selected_frames(seed: int, selected: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_table = pd.DataFrame(selected)
    frame_table.to_csv(selection_path, index=False, encoding="utf-8-sig")
    st.session_state.selected_frames = frame_table.to_dict("records")
    st.session_state.seed = seed


# Arayüz kontrollerini oluşturup kullanıcının seçtiği pipeline ayarlarını döndürür.
def config_controls(prefix: str = "") -> PipelineConfig:
    st.subheader("Pipeline ayarları")
    contrast_enabled = st.checkbox(
        "Yüzdeliklere göre kontrast germe",
        value=True,
        key=f"{prefix}contrast",
        help="TIFF görüntüleri 8 bite ölçekler; uç değerleri yüzdeliklerle kırpar.",
    )
    contrast_columns = st.columns(2)
    low_percentile = contrast_columns[0].number_input(
        "Alt yüzdelik", 0.0, 49.0, 1.0, 0.5, key=f"{prefix}low"
    )
    high_percentile = contrast_columns[1].number_input(
        "Üst yüzdelik", 51.0, 100.0, 99.7, 0.1, key=f"{prefix}high"
    )
    columns = st.columns(2)
    gamma = columns[0].slider("Gamma", 0.2, 3.0, 1.0, 0.1, key=f"{prefix}gamma")
    scale_percent = columns[1].slider(
        "Ölçek (%)", 25, 200, 100, 5, key=f"{prefix}scale"
    )
    filter_method = st.selectbox(
        "Filtre",
        ["none", "gaussian3", "gaussian5", "median3", "sharpen"],
        format_func=lambda value: {
            "none": "Yok",
            "gaussian3": "Gaussian 3×3",
            "gaussian5": "Gaussian 5×5",
            "median3": "Median 3×3",
            "sharpen": "Keskinleştirme 3×3",
        }[value],
        key=f"{prefix}filter",
    )
    intensity_transform = st.selectbox(
        "Histogram dönüşümü",
        ["none", "equalize", "clahe"],
        format_func=lambda value: {
            "none": "Yok",
            "equalize": "Histogram eşitleme",
            "clahe": "CLAHE",
        }[value],
        key=f"{prefix}intensity_transform",
    )
    clahe_columns = st.columns(2)
    clahe_clip_limit = clahe_columns[0].number_input(
        "CLAHE clip limit", 0.1, 10.0, 2.0, 0.1, key=f"{prefix}clahe_clip"
    )
    clahe_tile_grid_size = clahe_columns[1].number_input(
        "CLAHE tile grid size", 1, 32, 8, 1, key=f"{prefix}clahe_grid"
    )
    threshold_method = st.selectbox(
        "Eşikleme",
        ["otsu", "fixed", "adaptive"],
        format_func=lambda value: {
            "otsu": "Otsu",
            "fixed": "Sabit eşik",
            "adaptive": "Adaptif Gaussian",
        }[value],
        key=f"{prefix}threshold",
    )
    threshold_value = st.slider(
        "Sabit eşik (8 bit)", 0, 255, 100, key=f"{prefix}fixed_value"
    )
    adaptive_columns = st.columns(2)
    adaptive_block_size = adaptive_columns[0].select_slider(
        "Adaptif blok boyutu",
        options=list(range(3, 52, 2)),
        value=31,
        key=f"{prefix}block",
    )
    adaptive_c = adaptive_columns[1].slider(
        "Adaptif C", -10.0, 20.0, 2.0, 0.5, key=f"{prefix}adaptive_c"
    )
    foreground = st.radio(
        "Hücreler", ["bright", "dark"],
        format_func=lambda value: "Parlak ön plan" if value == "bright" else "Koyu ön plan",
        horizontal=True,
        key=f"{prefix}foreground",
    )
    morphology = st.selectbox(
        "Morfoloji",
        format_func=lambda value: {
            "none": "Yok",
            "erode": "Erosion",
            "dilate": "Dilation",
            "open": "Opening",
            "close": "Closing",
            "open_then_close": "Opening → Closing",
            "close_then_open": "Closing → Opening",
        }[value],
        options=[
            "none", "erode", "dilate", "open", "close",
            "open_then_close", "close_then_open",
        ],
        key=f"{prefix}morphology",
    )
    morphology_columns = st.columns(3)
    kernel_size = morphology_columns[0].select_slider(
        "Yapılandırma elemanı", options=[1, 3, 5, 7, 9], value=3, key=f"{prefix}kernel"
    )
    morphology_iterations = morphology_columns[1].slider(
        "Morfoloji iterasyonu", 1, 5, 1, key=f"{prefix}iterations"
    )
    min_area = morphology_columns[2].number_input(
        "En küçük alan (piksel)", 0, 100000, 20, 1, key=f"{prefix}min_area"
    )
    max_area = st.number_input(
        "En büyük alan (0 = sınırsız)", 0, 1000000, 0, 10, key=f"{prefix}max_area"
    )
    return PipelineConfig(
        contrast_enabled=contrast_enabled,
        low_percentile=low_percentile,
        high_percentile=high_percentile,
        gamma=gamma,
        scale_percent=scale_percent,
        filter_method=filter_method,
        intensity_transform=intensity_transform,
        clahe_clip_limit=clahe_clip_limit,
        clahe_tile_grid_size=clahe_tile_grid_size,
        threshold_method=threshold_method,
        threshold_value=threshold_value,
        adaptive_block_size=adaptive_block_size,
        adaptive_c=adaptive_c,
        foreground=foreground,
        morphology=morphology,
        kernel_size=kernel_size,
        morphology_iterations=morphology_iterations,
        min_area=min_area,
        max_area=max_area,
    )


# Görüntünün piksel yoğunluk histogramını Streamlit arayüzünde gösterir.
def show_histogram(image: np.ndarray, title: str) -> None:
    values, bins = np.histogram(image, bins=64, range=(0, 256))
    st.line_chart(pd.DataFrame({"Piksel": values}, index=bins[:-1]), height=150)
    st.caption(title)


tab_analyze, tab_experiments, tab_validation, tab_test = st.tabs(
    ["Tek kare analizi", "Deneyler ve veri seçimi", "Doğrulama", "Kilitli test"]
)

with tab_analyze:
    st.subheader("Geliştirme / doğrulama görüntüsünü incele")
    frame_columns = st.columns(2)
    frame_columns[0].selectbox("Sekans", ["01"], key="analysis_sequence")
    paths = sequences["01"]
    frame_paths = {frame_number(path): path for path in paths}
    chosen_frame = frame_columns[1].selectbox(
        "Kare", list(frame_paths), format_func=lambda value: f"t{value:03d}.tif"
    )
    config = config_controls("analysis_")
    st.session_state.current_config = asdict(config)
    source = read_tiff(frame_paths[chosen_frame])
    output = process_image(source, config)
    image_columns = st.columns(4)
    images = [
        (source, "Orijinal TIFF"),
        (output["processed"], "Kontrast / filtre / ölçek"),
        (output["mask"], "Segmentasyon maskesi"),
        (output["overlay"], "Tespit edilen bileşenler"),
    ]
    for column, (image, caption) in zip(image_columns, images):
        column.image(image, caption=caption, use_container_width=True)
    st.metric("Tahmin edilen bağlı bileşen", output["count"])
    st.caption(
        f"Otsu eşiği: {output['threshold_value'] if output['threshold_value'] is not None else 'adaptif'}"
        f" · işlem süresi: {output['elapsed_seconds']:.4f} sn"
    )
    histogram_columns = st.columns(2)
    with histogram_columns[0]:
        show_histogram(source, "Orijinal yoğunluk histogramı")
    with histogram_columns[1]:
        show_histogram(output["processed"], "İşlenmiş görüntü histogramı")
    if st.button("Bu ayarları sürümlü deney olarak kaydet", key="save_single"):
        folder = save_experiment(output_dir, f"manual_frame_{chosen_frame}", config, [])
        st.success(f"Ayar sürümü kaydedildi: {folder.relative_to(Path(__file__).parent)}")

with tab_experiments:
    st.subheader("Tekrarlanabilir kare seçimi")
    st.write(
        "Seed = öğrenci numarasının son 5 hanesi + 2026. "
        "01'den 10 geliştirme ve 5 doğrulama karesi; 02'den aralarında 5 kare boşluk olan "
        "3 × 5 karelik kör test bloğu seçilir."
    )
    with st.form("frame_selection_form"):
        student_digits = st.text_input("Öğrenci numarasının son 5 hanesi", max_chars=5)
        select_submitted = st.form_submit_button("Kareleri seç ve kaydet")
    if select_submitted:
        try:
            seed, selected = select_frames(dataset_dir, student_digits)
            save_selected_frames(seed, selected)
        except (ValueError, FileNotFoundError) as error:
            st.error(str(error))
        else:
            st.success(f"Seed {seed} ile seçim kaydedildi: {selection_path}")
    selected_frames = st.session_state.get("selected_frames", [])
    if selected_frames:
        st.caption(f"Kayıtlı seed: {st.session_state.get('seed', selected_frames[0]['seed'])}")
        st.dataframe(pd.DataFrame(selected_frames), use_container_width=True, hide_index=True)
        st.download_button(
            "selected_frames.csv indir",
            pd.DataFrame(selected_frames).to_csv(index=False).encode("utf-8-sig"),
            file_name="selected_frames.csv",
            mime="text/csv",
        )
    else:
        st.info("Deneyleri çalıştırmadan önce yukarıdan kare seçimini oluşturun.")

    st.divider()
    st.subheader("Kontrollü deneyler (geliştirme kümesi)")
    development = selected_group("development")
    if st.button("Standart konfigürasyonları geliştirme karelerinde çalıştır"):
        if not development:
            st.error("Önce kare seçimi yapın.")
        else:
            all_results = []
            progress = st.progress(0)
            variants = default_experiments(PipelineConfig(**st.session_state.current_config))
            for index, (name, variant_config) in enumerate(variants, start=1):
                results = run_frames(dataset_dir, development, variant_config, include_reference=True)
                save_experiment(output_dir, name, variant_config, results)
                metrics = evaluate_predictions(results)
                all_results.append(
                    {
                        "deney": name,
                        **metrics,
                        "ayarlar": json.dumps(asdict(variant_config), ensure_ascii=False),
                    }
                )
                progress.progress(index / len(variants))
            st.session_state.development_results = all_results
            st.success(
                f"{len(variants)} deney sürümlendi; her ayar ve kare sonucu ayrı ayrı kaydedildi."
            )
    if st.session_state.get("development_results"):
        st.dataframe(pd.DataFrame(st.session_state.development_results), use_container_width=True)
        st.download_button(
            "experiments.csv indir",
            pd.DataFrame(st.session_state.development_results).to_csv(index=False).encode("utf-8-sig"),
            file_name="experiments.csv",
            mime="text/csv",
        )

with tab_validation:
    st.subheader("Aday pipeline doğrulaması")
    st.write("Yalnızca 01 doğrulama kareleri kullanılır. En düşük MAE adayı final_pipeline.json olarak kaydedilir.")
    if locked_path.is_file():
        st.warning("Test tahminleri kilitlenmiş; final pipeline artık değiştirilemez.")
    validation = selected_group("validation")
    if st.button(
        "En az 3 adayı doğrula ve en iyiyi sabitle",
        disabled=locked_path.is_file(),
    ):
        if not validation:
            st.error("Önce kare seçimi yapın.")
        else:
            base_config = PipelineConfig(**st.session_state.current_config)
            candidates = [
                ("A_baseline_otsu", PipelineConfig(contrast_enabled=False, threshold_method="otsu")),
                ("B_gaussian_open", PipelineConfig(filter_method="gaussian3", morphology="open")),
                ("C_adaptive", PipelineConfig(threshold_method="adaptive", morphology="open")),
                ("D_current_settings", base_config),
            ]
            summaries = []
            for name, candidate in candidates:
                results = run_frames(dataset_dir, validation, candidate, include_reference=True)
                metrics = evaluate_predictions(results)
                save_experiment(output_dir, f"validation_{name}", candidate, results)
                summaries.append({"pipeline": name, **metrics, "config": asdict(candidate)})
            best = min(summaries, key=lambda row: (row["mae"], row["rmse"], row["mean_seconds"]))
            output_dir.mkdir(parents=True, exist_ok=True)
            final = {
                "selected_pipeline": best["pipeline"],
                "selection_basis": "validation_mae_then_rmse_then_runtime",
                "validation_metrics": {
                    key: best[key] for key in ("mae", "rmse", "bias", "exact_accuracy", "mean_seconds")
                },
                "config": best["config"],
                "seed": st.session_state.get("seed"),
                "validation_frames": [row["filename"] for row in validation],
            }
            (output_dir / "final_pipeline.json").write_text(
                json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            validation_table = pd.DataFrame(
                [
                    {
                        **{key: value for key, value in item.items() if key != "config"},
                        "config_json": json.dumps(item["config"], ensure_ascii=False),
                    }
                    for item in summaries
                ]
            )
            validation_table.to_csv(
                output_dir / "validation_results.csv", index=False, encoding="utf-8-sig"
            )
            st.session_state.validation_results = summaries
            st.success(f"{best['pipeline']} seçildi ve final_pipeline.json kaydedildi.")
    if st.session_state.get("validation_results"):
        validation_table = pd.DataFrame(
            [
                {
                    **{key: value for key, value in item.items() if key != "config"},
                    "config_json": json.dumps(item["config"], ensure_ascii=False),
                }
                for item in st.session_state.validation_results
            ]
        )
        st.dataframe(validation_table, use_container_width=True, hide_index=True)
        st.download_button(
            "validation_results.csv indir",
            validation_table.to_csv(index=False).encode("utf-8-sig"),
            file_name="validation_results.csv",
            mime="text/csv",
        )

with tab_test:
    st.subheader("Bağımsız test — önce tahmin, sonra değerlendirme")
    test_frames = selected_group("test")
    final_path = output_dir / "final_pipeline.json"
    if final_path.is_file():
        final_pipeline = json.loads(final_path.read_text(encoding="utf-8"))
        test_config = PipelineConfig(**final_pipeline["config"])
        st.write(f"Kilitli pipeline: **{final_pipeline['selected_pipeline']}**")
    else:
        st.info("Önce doğrulama sekmesinde bir pipeline sabitleyin.")
        test_config = None
    if st.button(
        "Kör test tahminlerini kaydet",
        disabled=test_config is None or locked_path.is_file(),
    ):
        if not test_frames:
            st.error("Önce kare seçimi yapın.")
        else:
            final_predictions = run_frames(dataset_dir, test_frames, test_config, include_reference=False)
            baseline_config = PipelineConfig(contrast_enabled=False, threshold_method="otsu")
            baseline_predictions = run_frames(
                dataset_dir, test_frames, baseline_config, include_reference=False
            )
            locked = []
            for final_row, baseline_row in zip(final_predictions, baseline_predictions):
                locked.append(
                    {
                        "sequence": final_row["sequence"],
                        "split": final_row["split"],
                        "test_block": final_row["test_block"],
                        "frame": final_row["frame"],
                        "filename": final_row["filename"],
                        "final_predicted_count": final_row["predicted_count"],
                        "final_seconds": final_row["elapsed_seconds"],
                        "baseline_predicted_count": baseline_row["predicted_count"],
                        "baseline_seconds": baseline_row["elapsed_seconds"],
                        "seed": st.session_state.get("seed"),
                    }
                )
            output_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(locked).to_csv(
                output_dir / "test_predictions_locked.csv", index=False, encoding="utf-8-sig"
            )
            (output_dir / "locked_pipeline.json").write_text(
                json.dumps(final_pipeline, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            st.session_state.locked_predictions = locked
            st.success("Tahminler referans etiketleri okunmadan kaydedildi.")
    if st.session_state.get("locked_predictions"):
        locked_table = pd.DataFrame(st.session_state.locked_predictions)
        st.dataframe(locked_table, use_container_width=True, hide_index=True)
        st.download_button(
            "test_predictions_locked.csv indir",
            locked_table.to_csv(index=False).encode("utf-8-sig"),
            file_name="test_predictions_locked.csv",
            mime="text/csv",
        )
        if st.button("Test referanslarını şimdi aç ve metrikleri hesapla"):
            final_rows = []
            baseline_rows = []
            test_result_rows = []
            for row in st.session_state.locked_predictions:
                reference = count_reference(dataset_dir, row["sequence"], row["frame"])
                common = {
                    "sequence": row["sequence"],
                    "split": row["split"],
                    "test_block": row["test_block"],
                    "frame": row["frame"],
                    "filename": row["filename"],
                    "reference_count": reference,
                }
                final_error = int(row["final_predicted_count"]) - reference
                baseline_error = int(row["baseline_predicted_count"]) - reference
                test_result_rows.append(
                    {
                        **common,
                        "baseline_predicted_count": row["baseline_predicted_count"],
                        "baseline_absolute_error": abs(baseline_error),
                        "baseline_seconds": row["baseline_seconds"],
                        "final_predicted_count": row["final_predicted_count"],
                        "final_absolute_error": abs(final_error),
                        "final_seconds": row["final_seconds"],
                    }
                )
                final_rows.append(
                    {**common, "predicted_count": row["final_predicted_count"],
                     "elapsed_seconds": row["final_seconds"]}
                )
                baseline_rows.append(
                    {**common, "predicted_count": row["baseline_predicted_count"],
                     "elapsed_seconds": row["baseline_seconds"]}
                )
            result_path = output_dir / "test_results.csv"
            pd.DataFrame(test_result_rows).to_csv(
                result_path, index=False, encoding="utf-8-sig"
            )
            summaries = []
            for method, rows in (("final", final_rows), ("baseline", baseline_rows)):
                summaries.append({"method": method, **evaluate_predictions(rows)})
            pd.DataFrame(summaries).to_csv(
                output_dir / "test_metrics.csv", index=False, encoding="utf-8-sig"
            )
            st.session_state.test_metrics = summaries
            st.session_state.test_rows = test_result_rows
            st.success(f"Test metrikleri kaydedildi: {result_path}")
    if st.session_state.get("test_metrics"):
        st.dataframe(pd.DataFrame(st.session_state.test_metrics), use_container_width=True)
        st.dataframe(pd.DataFrame(st.session_state.test_rows), use_container_width=True, hide_index=True)
        chart = pd.DataFrame(st.session_state.test_rows)
        for block, block_rows in chart.groupby("test_block", sort=True):
            temporal = block_rows.set_index("frame")[
                [
                    "reference_count",
                    "baseline_predicted_count",
                    "final_predicted_count",
                ]
            ].rename(
                columns={
                    "reference_count": "Gerçek",
                    "baseline_predicted_count": "Baseline",
                    "final_predicted_count": "Nihai pipeline",
                }
            )
            st.markdown(f"**Test bloğu {block}**")
            st.line_chart(temporal, use_container_width=True)
