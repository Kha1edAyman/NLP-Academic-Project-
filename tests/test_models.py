"""Cross-module API contract tests for ``src.models`` across Traditional ML, Deep Learning, and Transformers."""

from __future__ import annotations

import unittest

from src.models import (
    DEFAULT_CLASS_NAMES,
    SUPPORTED_MODEL_CLASSES,
    SUPPORTED_SELECTION_METRICS,
    TraditionalMLPredictor,
)
from src.models.deep_learning import DeepLearningPredictor, select_device
from src.models.dl_architectures import SUPPORTED_DL_ARCHITECTURES
from src.models.transformers import (
    SUPPORTED_FINETUNE_STRATEGIES,
    SUPPORTED_LR_SCHEDULERS,
    TransformerSentimentPredictor,
)


class TestModelsPackageContracts(unittest.TestCase):
    """Verify authoritative label mapping and supported architecture registries across all model families."""

    def test_unified_class_mapping_and_registries(self) -> None:
        self.assertEqual(DEFAULT_CLASS_NAMES, {0: "Negative", 1: "Neutral", 2: "Positive"})
        self.assertIn("f1_macro", SUPPORTED_SELECTION_METRICS)
        self.assertEqual(
            set(SUPPORTED_MODEL_CLASSES.keys()),
            {
                "dummy",
                "dummy_most_frequent",
                "multinomial_nb",
                "complement_nb",
                "logistic_regression",
                "linear_svc",
            },
        )
        self.assertTrue({"embedding_avg_mlp", "text_cnn", "bigru", "bilstm"}.issubset(SUPPORTED_DL_ARCHITECTURES))
        self.assertEqual(SUPPORTED_FINETUNE_STRATEGIES, {"frozen_encoder", "partial_last_k", "full_finetune"})
        self.assertEqual(SUPPORTED_LR_SCHEDULERS, {"linear", "cosine", "constant"})

        dev = select_device("cpu")
        self.assertEqual(dev.type, "cpu")
        self.assertTrue(callable(TraditionalMLPredictor.from_artifacts))
        self.assertTrue(callable(DeepLearningPredictor.from_artifacts))
        self.assertTrue(callable(TransformerSentimentPredictor.from_artifacts))


if __name__ == "__main__":
    unittest.main()
