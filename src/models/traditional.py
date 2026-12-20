"""Compatibility re-export facade for Phase 05 Traditional Machine Learning APIs.

The core implementation lives in ``src.models.traditional_ml``,
``src.models.model_training``, ``src.models.model_selection``, and
``src.models.model_evaluation``.
"""

from src.models.traditional_ml import (
    Phase05PipelineResult,
    TraditionalMLPredictor,
    load_phase05_artifacts,
    load_selected_model,
    predict_cleaned_texts,
    run_phase05_pipeline,
    save_phase05_metrics_reports,
    save_selected_model_artifacts,
)

__all__ = [
    "Phase05PipelineResult",
    "TraditionalMLPredictor",
    "load_phase05_artifacts",
    "load_selected_model",
    "predict_cleaned_texts",
    "run_phase05_pipeline",
    "save_phase05_metrics_reports",
    "save_selected_model_artifacts",
]
