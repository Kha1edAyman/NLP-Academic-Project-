"""Unified, family-agnostic sentiment inference interface (Phase 10).

Supports seamless loading and single/batch prediction across all three project
model families using each model's exact persisted preprocessing configuration:
- ``traditional_ml``: Phase 04 ``TextCleaningConfig`` + ``tfidf_vectorizer.joblib`` + Phase 05 classifier.
- ``deep_learning``: Phase 04 ``TextCleaningConfig`` + ``dl_vocabulary.json`` + Phase 06 PyTorch model.
- ``transformer``: Pretrained Hugging Face ``AutoTokenizer`` + Phase 07/08 fine-tuned checkpoint.
- ``final_selected``: Loads the winning model described by ``final_model_manifest.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.data.loader import PROJECT_ROOT
from src.models.deep_learning import DeepLearningPredictor
from src.models.model_evaluation import DEFAULT_CLASS_NAMES
from src.models.model_training import resolve_path
from src.models.traditional_ml import TraditionalMLPredictor
from src.models.transformers import TransformerSentimentPredictor
from src.preprocessing.cleaning import TextCleaningConfig, clean_text
from src.preprocessing.text_processor import load_phase04_config

DEFAULT_FINAL_MANIFEST_PATH = PROJECT_ROOT / "reports" / "models" / "final_selected" / "final_model_manifest.json"


class UnifiedSentimentPredictor:
    """Production-ready inference facade supporting Traditional ML, Deep Learning, and Transformers."""

    def __init__(
        self,
        backend: Any,
        model_family: str,
        model_identifier: str,
        class_names: Mapping[int, str] | None = None,
        cleaning_config: TextCleaningConfig | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if model_family not in {"traditional_ml", "deep_learning", "transformer"}:
            raise ValueError(f"Unsupported model_family {model_family!r}.")
        self.backend = backend
        self.model_family = model_family
        self.model_identifier = str(model_identifier)
        self.class_names = {int(k): str(v) for k, v in (class_names or DEFAULT_CLASS_NAMES).items()}
        self.cleaning_config = cleaning_config or TextCleaningConfig()
        self.metadata = dict(metadata or {})

    @classmethod
    def from_traditional_ml(
        cls,
        project_root: Path = PROJECT_ROOT,
        model_path: str | Path | None = None,
        vectorizer_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
        data_config_path: str | Path = "configs/data_config.yaml",
    ) -> "UnifiedSentimentPredictor":
        m_path = resolve_path(model_path or "reports/models/best_traditional_ml_model.joblib", project_root)
        v_path = resolve_path(vectorizer_path or "DataSet/processed/phase04/tfidf_vectorizer.joblib", project_root)
        meta_p = resolve_path(metadata_path or "reports/models/best_model_metadata.json", project_root)
        d_cfg_p = resolve_path(data_config_path, project_root)
        if not m_path.exists():
            raise FileNotFoundError(f"Traditional ML checkpoint not found at {m_path}. Run scripts/run_phase05.py first.")
        if not v_path.exists():
            raise FileNotFoundError(f"Phase 04 TF-IDF vectorizer not found at {v_path}. Run scripts/run_phase04.py first.")

        cleaning_cfg = load_phase04_config(d_cfg_p).cleaning if d_cfg_p.exists() else TextCleaningConfig()
        predictor = TraditionalMLPredictor.from_artifacts(
            model_path=m_path,
            vectorizer_path=v_path,
            metadata_path=meta_p if meta_p.exists() else None,
        )
        model_id = predictor.metadata.get("selected_run_id") or predictor.metadata.get("model_key") or "phase05_traditional_ml"
        return cls(
            backend=predictor,
            model_family="traditional_ml",
            model_identifier=str(model_id),
            class_names=predictor.class_names,
            cleaning_config=cleaning_cfg,
            metadata=predictor.metadata,
        )

    @classmethod
    def from_deep_learning(
        cls,
        project_root: Path = PROJECT_ROOT,
        models_dir: str | Path = "reports/models/phase06",
        device: str = "cpu",
    ) -> "UnifiedSentimentPredictor":
        base = resolve_path(models_dir, project_root)
        m_path = base / "best_dl_model.pt"
        v_path = base / "dl_vocabulary.json"
        meta_p = base / "best_dl_metadata.json"
        if not m_path.exists() or not v_path.exists():
            raise FileNotFoundError(
                f"Phase 06 DL artifacts missing under {base} (expected best_dl_model.pt and dl_vocabulary.json)."
            )
        predictor = DeepLearningPredictor.from_artifacts(
            model_path=m_path,
            vocab_path=v_path,
            metadata_path=meta_p if meta_p.exists() else None,
            device=device,
        )
        model_id = f"phase06_{predictor.metadata.get('model_key', 'dl')}"
        return cls(
            backend=predictor,
            model_family="deep_learning",
            model_identifier=model_id,
            class_names=predictor.class_names,
            cleaning_config=predictor.cleaning_config,
            metadata=predictor.metadata,
        )

    @classmethod
    def from_transformer(
        cls,
        artifacts_dir: str | Path,
        project_root: Path = PROJECT_ROOT,
        device: str = "cpu",
    ) -> "UnifiedSentimentPredictor":
        base = resolve_path(artifacts_dir, project_root)
        predictor = TransformerSentimentPredictor.from_artifacts(base, device=device)
        model_id = predictor.metadata.get("experiment_id") or base.name
        return cls(
            backend=predictor,
            model_family="transformer",
            model_identifier=str(model_id),
            class_names=predictor.class_names,
            metadata=predictor.metadata,
        )

    @classmethod
    def from_final_manifest(
        cls,
        manifest_path: str | Path = DEFAULT_FINAL_MANIFEST_PATH,
        project_root: Path = PROJECT_ROOT,
        device: str = "cpu",
    ) -> "UnifiedSentimentPredictor":
        """Load the Phase 10 selected final model directly from ``final_model_manifest.json``."""
        m_path = resolve_path(manifest_path, project_root)
        if not m_path.exists():
            raise FileNotFoundError(
                f"Final model manifest not found at {m_path}. Run 'python scripts/evaluate_model.py' first."
            )
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        family = str(manifest["selected_model_family"])
        refs = manifest["artifact_references"]

        if family == "traditional_ml":
            return cls.from_traditional_ml(
                project_root=project_root,
                model_path=refs["model_path"],
                vectorizer_path=refs["vectorizer_path"],
                metadata_path=refs.get("metadata_path"),
                data_config_path=refs.get("data_config_path", "configs/data_config.yaml"),
            )
        if family == "deep_learning":
            return cls.from_deep_learning(
                project_root=project_root,
                models_dir=refs["models_dir"],
                device=device,
            )
        if family == "transformer":
            return cls.from_transformer(
                artifacts_dir=refs["artifacts_dir"],
                project_root=project_root,
                device=device,
            )
        raise ValueError(f"Unsupported selected_model_family {family!r} in {m_path}.")

    def predict(self, texts: str | Sequence[str]) -> dict[str, Any]:
        """Predict sentiment for a single review string or a non-empty sequence of strings."""
        if isinstance(texts, str):
            raw_list = [texts]
            single_input = True
        elif isinstance(texts, Sequence) and not isinstance(texts, (bytes, bytearray)):
            raw_list = list(texts)
            if not raw_list:
                raise ValueError("texts must contain at least one review string.")
            for idx, item in enumerate(raw_list):
                if not isinstance(item, str):
                    raise TypeError(f"Every element in texts must be str; index {idx} has type {type(item).__name__}.")
            single_input = False
        else:
            raise TypeError(f"texts must be str or Sequence[str], got {type(texts).__name__}.")

        empty_flags = [len(t.strip()) == 0 for t in raw_list]

        if self.model_family == "traditional_ml":
            # Apply exact Phase 04 text cleaning before Phase 04 TF-IDF transform
            cleaned = [clean_text(t, self.cleaning_config) for t in raw_list]
            raw_out = self.backend.predict(cleaned)
            probs = raw_out["probabilities"]
            decisions = raw_out["decision_scores"]
            if probs is not None:
                confidences: list[float | None] = [round(float(max(d.values())), 6) for d in probs]
                score_kind = "predict_proba"
            elif decisions is not None:
                # Expose max signed margin as margin score while keeping probabilities=None
                confidences = [round(float(max(d.values())), 6) for d in decisions]
                score_kind = "decision_function_margin"
            else:
                confidences = [None] * len(raw_list)
                score_kind = "none"
            pred_ids = [int(c) for c in raw_out["predictions"]]
            pred_labels = list(raw_out["predicted_labels"])
        elif self.model_family == "deep_learning":
            raw_out = self.backend.predict(raw_list, apply_cleaning=True)
            probs = raw_out["probabilities"]
            decisions = None
            confidences = [round(float(max(d.values())), 6) for d in probs]
            score_kind = "softmax_probability"
            pred_ids = [int(c) for c in raw_out["predictions"]]
            pred_labels = list(raw_out["predicted_labels"])
        else:
            raw_out = self.backend.predict(raw_list)
            probs = raw_out["probabilities"]
            decisions = None
            confidences = list(raw_out["confidences"])
            score_kind = "softmax_probability"
            pred_ids = [int(c) for c in raw_out["predictions"]]
            pred_labels = list(raw_out["predicted_labels"])

        records = []
        for idx, raw_txt in enumerate(raw_list):
            records.append(
                {
                    "index": idx,
                    "predicted_class": pred_ids[idx],
                    "predicted_label": pred_labels[idx],
                    "confidence": confidences[idx],
                    "score_type": score_kind,
                    "class_probabilities": probs[idx] if probs is not None else None,
                    "decision_scores": decisions[idx] if decisions is not None else None,
                    "is_empty_or_whitespace": empty_flags[idx],
                    "model_identifier": self.model_identifier,
                    "model_family": self.model_family,
                }
            )

        return {
            "model_identifier": self.model_identifier,
            "model_family": self.model_family,
            "score_type": score_kind,
            "n_samples": len(raw_list),
            "single_input": single_input,
            "predictions": pred_ids,
            "predicted_labels": pred_labels,
            "confidences": confidences,
            "probabilities": probs,
            "decision_scores": decisions,
            "records": records,
        }
