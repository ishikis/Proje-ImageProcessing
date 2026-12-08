from __future__ import annotations

import csv
import itertools
import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tifffile


@dataclass
class PipelineConfig:
    contrast_enabled: bool = True
    low_percentile: float = 1.0
    high_percentile: float = 99.7
    gamma: float = 1.0
    scale_percent: int = 100
    filter_method: str = "none"
    intensity_transform: str = "none"
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: int = 8
    threshold_method: str = "otsu"
    threshold_value: int = 100
    adaptive_block_size: int = 31
    adaptive_c: float = 2.0
    foreground: str = "bright"
    morphology: str = "none"
    kernel_size: int = 3
    morphology_iterations: int = 1
    min_area: int = 20
    max_area: int = 0

    # Pipeline ayarlarının geçerli değer aralığında olup olmadığını denetler.
    def validate(self) -> None:
        if not 0 <= self.low_percentile < self.high_percentile <= 100:
            raise ValueError("Kontrast yüzdelikleri 0 <= alt < üst <= 100 olmalı.")
        if self.gamma <= 0:
            raise ValueError("Gamma sıfırdan büyük olmalı.")
        if not 10 <= self.scale_percent <= 300:
            raise ValueError("Ölçek yüzde 10 ile 300 arasında olmalı.")
        if self.filter_method not in {"none", "gaussian3", "gaussian5", "median3", "sharpen"}:
            raise ValueError("Desteklenmeyen filtre yöntemi.")
        if self.intensity_transform not in {"none", "equalize", "clahe"}:
            raise ValueError("Desteklenmeyen yoğunluk dönüşümü.")
        if self.clahe_clip_limit <= 0 or self.clahe_tile_grid_size < 1:
            raise ValueError("CLAHE parametreleri pozitif olmalı.")
        if self.threshold_method not in {"otsu", "fixed", "adaptive"}:
            raise ValueError("Desteklenmeyen eşikleme yöntemi.")
        if self.foreground not in {"bright", "dark"}:
            raise ValueError("Ön plan parlak veya koyu olmalı.")
        if self.morphology not in {
            "none", "erode", "dilate", "open", "close",
            "open_then_close", "close_then_open",
        }:
            raise ValueError("Desteklenmeyen morfoloji işlemi.")
        if self.adaptive_block_size < 3 or self.adaptive_block_size % 2 == 0:
            raise ValueError("Adaptif eşik blok boyutu 3 veya daha büyük tek sayı olmalı.")
        if self.kernel_size < 1 or self.kernel_size % 2 == 0:
            raise ValueError("Morfoloji çekirdeği pozitif tek sayı olmalı.")
        if self.morphology_iterations < 1 or self.min_area < 0 or self.max_area < 0:
            raise ValueError("İterasyon ve alan sınırları geçersiz.")
        if self.max_area and self.max_area < self.min_area:
            raise ValueError("En büyük alan, en küçük alandan küçük olamaz.")


# TIFF dosyasını okuyup tek kanallı iki boyutlu görüntü olarak döndürür.
def read_tiff(path: str | Path) -> np.ndarray:
    image = tifffile.imread(str(path))
    if image.ndim == 3:
        if image.shape[-1] in (3, 4):
            image = cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2GRAY)
        else:
            raise ValueError(f"3B yığın görüntü bu uygulamada desteklenmiyor: {path}")
    if image.ndim != 2:
        raise ValueError(f"Görüntü tek kanallı 2B olmalı: {path}")
    return image


# Görüntüyü 8 bite ölçekler, gamma ve seçilen histogram dönüşümünü uygular.
def _to_uint8(image: np.ndarray, config: PipelineConfig) -> np.ndarray:
    pixels = image.astype(np.float32)
    preserve_uint8_range = image.dtype == np.uint8 and not config.contrast_enabled
    if preserve_uint8_range:
        scaled = pixels
    elif config.contrast_enabled:
        low, high = np.percentile(pixels, [config.low_percentile, config.high_percentile])
    else:
        low, high = float(np.min(pixels)), float(np.max(pixels))
    if not preserve_uint8_range:
        if high <= low:
            return np.zeros(image.shape, dtype=np.uint8)
        scaled = np.clip((pixels - low) * (255.0 / (high - low)), 0, 255)
    if config.gamma != 1.0:
        scaled = 255.0 * np.power(scaled / 255.0, 1.0 / config.gamma)
    converted = np.rint(scaled).astype(np.uint8)
    if config.intensity_transform == "equalize":
        converted = cv2.equalizeHist(converted)
    elif config.intensity_transform == "clahe":
        clahe = cv2.createCLAHE(
            clipLimit=config.clahe_clip_limit,
            tileGridSize=(config.clahe_tile_grid_size, config.clahe_tile_grid_size),
        )
        converted = clahe.apply(converted)
    return converted


# Seçilen Otsu, sabit veya adaptif yöntemle ikili segmentasyon maskesi üretir.
def _threshold(image: np.ndarray, config: PipelineConfig) -> tuple[np.ndarray, float | None]:
    inverse = config.foreground == "dark"
    if config.threshold_method == "otsu":
        mode = cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY
        threshold, mask = cv2.threshold(image, 0, 255, mode | cv2.THRESH_OTSU)
        return mask, float(threshold)
    if config.threshold_method == "fixed":
        mode = cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY
        _, mask = cv2.threshold(image, config.threshold_value, 255, mode)
        return mask, float(config.threshold_value)
    mode = cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    threshold_type = cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY
    mask = cv2.adaptiveThreshold(
        image,
        255,
        mode,
        threshold_type,
        config.adaptive_block_size,
        config.adaptive_c,
    )
    return mask, None


# Görüntüyü ön işler, eşikler, morfoloji uygular ve bileşenleri sayar.
def process_image(image: np.ndarray, config: PipelineConfig) -> dict[str, Any]:
    config.validate()
    if image.ndim != 2:
        raise ValueError("process_image tek kanallı 2B görüntü bekliyor.")
    started = time.perf_counter()
    processed = _to_uint8(image, config)
    if config.scale_percent != 100:
        width = max(1, round(processed.shape[1] * config.scale_percent / 100))
        height = max(1, round(processed.shape[0] * config.scale_percent / 100))
        interpolation = cv2.INTER_AREA if config.scale_percent < 100 else cv2.INTER_CUBIC
        processed = cv2.resize(processed, (width, height), interpolation=interpolation)

    if config.filter_method == "gaussian3":
        processed = cv2.GaussianBlur(processed, (3, 3), 0)
    elif config.filter_method == "gaussian5":
        processed = cv2.GaussianBlur(processed, (5, 5), 0)
    elif config.filter_method == "median3":
        processed = cv2.medianBlur(processed, 3)
    elif config.filter_method == "sharpen":
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        processed = cv2.filter2D(processed, -1, kernel)

    mask, threshold_value = _threshold(processed, config)
    if config.morphology != "none":
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (config.kernel_size, config.kernel_size)
        )
        operations = {
            "erode": cv2.MORPH_ERODE,
            "dilate": cv2.MORPH_DILATE,
            "open": cv2.MORPH_OPEN,
            "close": cv2.MORPH_CLOSE,
        }
        operation_sequence = (
            config.morphology.split("_then_")
            if "_then_" in config.morphology
            else [config.morphology]
        )
        for operation in operation_sequence:
            mask = cv2.morphologyEx(
                mask,
                operations[operation],
                kernel,
                iterations=config.morphology_iterations,
            )

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    accepted = np.zeros(component_count, dtype=bool)
    scale_factor = (config.scale_percent / 100.0) ** 2
    for label in range(1, component_count):
        area = stats[label, cv2.CC_STAT_AREA] / scale_factor
        accepted[label] = area >= config.min_area and (
            config.max_area == 0 or area <= config.max_area
        )
    filtered_mask = (accepted[labels] * 255).astype(np.uint8)
    filtered_labels = np.where(accepted[labels], labels, 0).astype(np.int32)
    overlay = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
    for label in range(1, component_count):
        if accepted[label]:
            color = (
                int((label * 73) % 205 + 50),
                int((label * 131) % 205 + 50),
                int((label * 197) % 205 + 50),
            )
            overlay[filtered_labels == label] = color
    return {
        "count": int(np.count_nonzero(accepted)),
        "processed": processed,
        "mask": filtered_mask,
        "overlay": overlay,
        "labels": filtered_labels,
        "threshold_value": threshold_value,
        "elapsed_seconds": time.perf_counter() - started,
    }


# Veri setindeki 01 ve 02 sekanslarının TIFF karelerini sıralı olarak bulur.
def discover_sequences(dataset_dir: str | Path) -> dict[str, list[Path]]:
    root = Path(dataset_dir)
    result: dict[str, list[Path]] = {}
    for sequence in ("01", "02"):
        folder = root / sequence
        if not folder.is_dir():
            raise FileNotFoundError(f"Sekans klasörü bulunamadı: {folder}")
        images = sorted(
            folder.glob("t*.tif"),
            key=lambda path: int(re.search(r"t(\d+)$", path.stem).group(1)),
        )
        if not images:
            raise FileNotFoundError(f"Sekans içinde TIFF görüntüsü bulunamadı: {folder}")
        result[sequence] = images
    return result


# TIFF dosya adının sonundaki kare numarasını ayıklar.
def frame_number(path: str | Path) -> int:
    match = re.search(r"(\d+)$", Path(path).stem)
    if match is None:
        raise ValueError(f"Kare numarası dosya adından okunamadı: {path}")
    return int(match.group(1))


# Belirtilen sekans ve kare için temel doğruluk takip etiketi dosyasının yolunu oluşturur.
def reference_path(dataset_dir: str | Path, sequence: str, frame: int) -> Path:
    return Path(dataset_dir) / f"{sequence}_GT" / "TRA" / f"man_track{frame:03d}.tif"


# Referans takip maskesindeki benzersiz nesne etiketlerini sayar.
def count_reference(dataset_dir: str | Path, sequence: str, frame: int) -> int:
    path = reference_path(dataset_dir, sequence, frame)
    if not path.is_file():
        raise FileNotFoundError(f"Bu kare için takip etiketi bulunamadı: {path}")
    labels = tifffile.imread(str(path))
    return int(np.count_nonzero(np.unique(labels) > 0))


# Öğrenci numarasıyla tekrarlanabilir geliştirme, doğrulama ve test kareleri seçer.
def select_frames(
    dataset_dir: str | Path, student_last_five: str, year: int = 2026
) -> tuple[int, list[dict[str, Any]]]:
    digits = re.sub(r"\D", "", student_last_five)
    if len(digits) != 5:
        raise ValueError("Öğrenci numarasının son 5 hanesini girin.")
    seed = int(digits) + year
    sequences = discover_sequences(dataset_dir)
    frames01 = [frame_number(path) for path in sequences["01"]]
    frames02 = [frame_number(path) for path in sequences["02"]]
    if len(frames01) < 15 or len(frames02) < 25:
        raise ValueError("01 için en az 15, 02 için en az 25 kare gerekiyor.")

    rng = np.random.default_rng(seed)
    validation = rng.choice(frames01, size=5, replace=False).tolist()
    development_candidates = [
        frame for frame in frames01 if all(abs(frame - val) >= 6 for val in validation)
    ]
    if len(development_candidates) < 10:
        raise ValueError("5 kare zaman boşluğu ile 10 geliştirme karesi seçilemedi.")
    development = rng.choice(development_candidates, size=10, replace=False).tolist()

    starts = list(range(min(frames02), max(frames02) - 3))
    valid_start_triples = [
        triple
        for triple in itertools.combinations(starts, 3)
        if all(triple[index + 1] - triple[index] >= 10 for index in range(2))
        and all(
            all(frame in frames02 for frame in range(start, start + 5))
            for start in triple
        )
    ]
    if not valid_start_triples:
        raise ValueError("02 sekansında boşluklu üç test bloğu oluşturulamadı.")
    test_starts = valid_start_triples[int(rng.integers(len(valid_start_triples)))]

    selected: list[dict[str, Any]] = []
    for split, sequence, frames in (
        ("development", "01", sorted(development)),
        ("validation", "01", sorted(validation)),
    ):
        for frame in frames:
            selected.append(
                {
                    "sequence": sequence,
                    "split": split,
                    "frame": frame,
                    "filename": f"t{frame:03d}.tif",
                    "test_block": "",
                    "seed": seed,
                }
            )
    for block, start in enumerate(test_starts, start=1):
        for frame in range(start, start + 5):
            selected.append(
                {
                    "sequence": "02",
                    "split": "test",
                    "frame": frame,
                    "filename": f"t{frame:03d}.tif",
                    "test_block": block,
                    "seed": seed,
                }
            )
    return seed, selected


# Tahmin edilen nesne sayılarını referanslarla karşılaştırarak hata ölçütlerini hesaplar.
def evaluate_predictions(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        raise ValueError("Metrik hesaplamak için en az bir kare sonucu gerekli.")
    truth = np.asarray([row["reference_count"] for row in rows], dtype=np.float64)
    predicted = np.asarray([row["predicted_count"] for row in rows], dtype=np.float64)
    errors = predicted - truth
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "bias": float(np.mean(errors)),
        "exact_accuracy": float(np.mean(errors == 0)),
        "mean_seconds": float(np.mean([row["elapsed_seconds"] for row in rows])),
    }


# Seçilen kareleri pipeline'dan geçirip tahmin ve süre sonuçlarını toplar.
def run_frames(
    dataset_dir: str | Path,
    selected: list[dict[str, Any]],
    config: PipelineConfig,
    include_reference: bool,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for item in selected:
        image_path = Path(dataset_dir) / item["sequence"] / item["filename"]
        if not image_path.is_file():
            raise FileNotFoundError(f"Görüntü bulunamadı: {image_path}")
        output = process_image(read_tiff(image_path), config)
        row = {
            "sequence": item["sequence"],
            "split": item["split"],
            "frame": item["frame"],
            "filename": item["filename"],
            "test_block": item.get("test_block", ""),
            "predicted_count": output["count"],
            "elapsed_seconds": output["elapsed_seconds"],
        }
        if include_reference:
            row["reference_count"] = count_reference(
                dataset_dir, item["sequence"], item["frame"]
            )
        results.append(row)
    return results


# Varsayılan yöntem kombinasyonlarından karşılaştırmalı deney listesini oluşturur.
def default_experiments(base: PipelineConfig) -> list[tuple[str, PipelineConfig]]:
    variants: list[tuple[str, PipelineConfig]] = [
        ("baseline_otsu", PipelineConfig(contrast_enabled=False, threshold_method="otsu")),
        ("current_settings", PipelineConfig(**asdict(base))),
        ("percentile_contrast", PipelineConfig(threshold_method="otsu")),
        (
            "histogram_equalization",
            PipelineConfig(intensity_transform="equalize", threshold_method="otsu"),
        ),
        (
            "clahe",
            PipelineConfig(intensity_transform="clahe", threshold_method="otsu"),
        ),
        ("gamma_08", PipelineConfig(gamma=0.8, threshold_method="otsu")),
        ("gamma_12", PipelineConfig(gamma=1.2, threshold_method="otsu")),
        ("gaussian_3", PipelineConfig(filter_method="gaussian3", threshold_method="otsu")),
        ("gaussian_5", PipelineConfig(filter_method="gaussian5", threshold_method="otsu")),
        ("median_3", PipelineConfig(filter_method="median3", threshold_method="otsu")),
        ("sharpen_3x3", PipelineConfig(filter_method="sharpen", threshold_method="otsu")),
        ("fixed_threshold", PipelineConfig(threshold_method="fixed", threshold_value=100)),
        ("adaptive_threshold", PipelineConfig(threshold_method="adaptive")),
        (
            "otsu_open_3",
            PipelineConfig(threshold_method="otsu", morphology="open", kernel_size=3),
        ),
        (
            "otsu_erode_3",
            PipelineConfig(threshold_method="otsu", morphology="erode", kernel_size=3),
        ),
        (
            "otsu_dilate_3",
            PipelineConfig(threshold_method="otsu", morphology="dilate", kernel_size=3),
        ),
        (
            "otsu_close_5",
            PipelineConfig(threshold_method="otsu", morphology="close", kernel_size=5),
        ),
        (
            "otsu_open_then_close_3",
            PipelineConfig(threshold_method="otsu", morphology="open_then_close", kernel_size=3),
        ),
        (
            "otsu_close_then_open_3",
            PipelineConfig(threshold_method="otsu", morphology="close_then_open", kernel_size=3),
        ),
    ]
    return variants


# Deney özetlerini mevcut CSV dosyasına ekler veya yeni dosya oluşturur.
def _append_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


# Bir deneyin yapılandırmasını, sonuçlarını ve sürümlü özetini diske kaydeder.
def save_experiment(
    output_dir: str | Path,
    name: str,
    config: PipelineConfig,
    results: list[dict[str, Any]],
) -> Path:
    config.validate()
    root = Path(output_dir)
    experiment_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_") or "experiment"
    folder = root / "experiments" / f"{experiment_id}_{safe_name}"
    folder.mkdir(parents=True, exist_ok=False)
    metadata = {
        "experiment_id": experiment_id,
        "name": name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": asdict(config),
        "results": results,
    }
    (folder / "pipeline.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if results:
        columns = list(dict.fromkeys(key for row in results for key in row))
        with (folder / "results.csv").open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(results)
        summary = {
            "experiment_id": experiment_id,
            "name": name,
            "created_at": metadata["created_at"],
            "config_json": json.dumps(asdict(config), ensure_ascii=False),
            **(
                evaluate_predictions(results)
                if "reference_count" in results[0]
                else {}
            ),
        }
        _append_csv(root / "experiments.csv", [summary])
    return folder
