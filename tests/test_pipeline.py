import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline import (
    PipelineConfig,
    default_experiments,
    evaluate_predictions,
    process_image,
    save_experiment,
    select_frames,
)


class PipelineTests(unittest.TestCase):
    # Ayrı parlak nesnelerin Otsu eşiklemesiyle doğru sayıldığını doğrular.
    def test_otsu_counts_separate_bright_objects(self):
        image = np.zeros((100, 120), dtype=np.uint16)
        image[20:40, 20:40] = 50000
        image[60:80, 80:100] = 50000
        config = PipelineConfig(min_area=20)

        result = process_image(image, config)

        self.assertEqual(result["count"], 2)
        self.assertEqual(result["mask"].dtype, np.uint8)
        self.assertEqual(result["processed"].shape, image.shape)

    # Ölçekleme sırasında alan filtresinin aynı nesneyi koruduğunu doğrular.
    def test_scaled_area_filter_keeps_same_objects(self):
        image = np.zeros((100, 100), dtype=np.uint8)
        image[20:40, 20:40] = 255
        config = PipelineConfig(
            contrast_enabled=False,
            scale_percent=50,
            threshold_method="fixed",
            threshold_value=100,
            min_area=300,
        )

        result = process_image(image, config)

        self.assertEqual(result["count"], 1)

    # Kontrast kapalıyken uint8 görüntü yoğunluklarının değişmediğini doğrular.
    def test_baseline_keeps_original_uint8_intensity_scale(self):
        image = np.array([[0, 25, 100, 200]], dtype=np.uint8)
        config = PipelineConfig(contrast_enabled=False, min_area=0)

        result = process_image(image, config)

        np.testing.assert_array_equal(result["processed"], image)

    def test_histogram_transforms_and_sequential_morphology_run(self):
        image = np.zeros((64, 64), dtype=np.uint8)
        image[8:48, 8:48] = 100
        image[20:28, 20:28] = 200

        equalized = process_image(
            image,
            PipelineConfig(
                contrast_enabled=False,
                intensity_transform="equalize",
                min_area=0,
            ),
        )
        clahe = process_image(
            image,
            PipelineConfig(
                contrast_enabled=False,
                intensity_transform="clahe",
                min_area=0,
            ),
        )
        sequential = process_image(
            image,
            PipelineConfig(
                threshold_method="fixed",
                threshold_value=50,
                morphology="open_then_close",
                min_area=0,
            ),
        )

        self.assertFalse(np.array_equal(equalized["processed"], image))
        self.assertFalse(np.array_equal(clahe["processed"], image))
        self.assertEqual(sequential["mask"].shape, image.shape)

    def test_default_experiments_cover_required_variants(self):
        experiments = dict(default_experiments(PipelineConfig()))

        self.assertGreaterEqual(len(experiments), 10)
        self.assertIn("histogram_equalization", experiments)
        self.assertIn("clahe", experiments)
        self.assertIn("otsu_erode_3", experiments)
        self.assertIn("otsu_dilate_3", experiments)
        self.assertIn("otsu_open_then_close_3", experiments)
        self.assertIn("otsu_close_then_open_3", experiments)

    # Performans ölçütlerinin tahmin ile referans farklarından hesaplandığını doğrular.
    def test_metrics_use_prediction_minus_reference_bias(self):
        rows = [
            {"reference_count": 4, "predicted_count": 5, "elapsed_seconds": 0.1},
            {"reference_count": 3, "predicted_count": 1, "elapsed_seconds": 0.3},
        ]

        metrics = evaluate_predictions(rows)

        self.assertEqual(metrics["mae"], 1.5)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(2.5))
        self.assertEqual(metrics["bias"], -0.5)
        self.assertEqual(metrics["exact_accuracy"], 0.0)

    # Deneylerin benzersiz sürümlerde ve değişmeyen yapılandırmalarda kaydedildiğini doğrular.
    def test_saving_experiments_creates_distinct_immutable_versions(self):
        result = [
            {
                "reference_count": 2,
                "predicted_count": 2,
                "elapsed_seconds": 0.1,
                "filename": "t001.tif",
            }
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            first = save_experiment(
                temporary_directory, "trial", PipelineConfig(), result
            )
            second = save_experiment(
                temporary_directory, "trial", PipelineConfig(gamma=1.2), result
            )

            self.assertNotEqual(first, second)
            self.assertTrue((first / "pipeline.json").is_file())
            self.assertTrue((first / "results.csv").is_file())
            first_metadata = json.loads((first / "pipeline.json").read_text(encoding="utf-8"))
            second_metadata = json.loads((second / "pipeline.json").read_text(encoding="utf-8"))
            self.assertEqual(first_metadata["config"]["gamma"], 1.0)
            self.assertEqual(second_metadata["config"]["gamma"], 1.2)
            with (Path(temporary_directory) / "experiments.csv").open(
                newline="", encoding="utf-8-sig"
            ) as file:
                self.assertEqual(len(list(csv.DictReader(file))), 2)

    # Kare seçimlerinin tohumla tekrarlanabilir ve veri ayrım kurallarına uygun olduğunu doğrular.
    def test_selection_is_seeded_and_respects_split_gaps(self):
        seed, rows = select_frames("Fluo-N2DH-GOWT1", "12345")
        repeated_seed, repeated = select_frames("Fluo-N2DH-GOWT1", "12345")

        self.assertEqual(seed, 14371)
        self.assertEqual(rows, repeated)
        development = [row["frame"] for row in rows if row["split"] == "development"]
        validation = [row["frame"] for row in rows if row["split"] == "validation"]
        self.assertEqual(len(development), 10)
        self.assertEqual(len(validation), 5)
        self.assertTrue(all(abs(dev - val) >= 6 for dev in development for val in validation))
        blocks = {}
        for row in rows:
            if row["split"] == "test":
                blocks.setdefault(row["test_block"], []).append(row["frame"])
        self.assertEqual(len(blocks), 3)
        self.assertTrue(all(len(frames) == 5 for frames in blocks.values()))
        starts = sorted(min(frames) for frames in blocks.values())
        self.assertTrue(all(right - left >= 10 for left, right in zip(starts, starts[1:])))


if __name__ == "__main__":
    unittest.main()
