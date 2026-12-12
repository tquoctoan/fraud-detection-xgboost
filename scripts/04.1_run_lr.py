import logging
import sys
from pathlib import Path

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data import load_processed
from src.evaluate import plot_pr_curves, run_cv, save_metrics

logger = logging.getLogger(__name__)


def build_lr_pipelines() -> dict[str, Pipeline]:
    classifier_options = {"max_iter": 2000, "solver": "lbfgs"}
    pipelines = {}

    for name, class_weight, sampler in (
        ("lr_none", None, None),
        ("lr_weight", "balanced", None),
        (
            "lr_smote",
            None,
            SMOTE(
                sampling_strategy=config.SMOTE_SAMPLING_STRATEGY,
                k_neighbors=config.SMOTE_K_NEIGHBORS,
                random_state=config.SEED,
            ),
        ),
        (
            "lr_under",
            None,
            RandomUnderSampler(
                sampling_strategy=config.UNDER_SAMPLING_STRATEGY,
                random_state=config.SEED,
            ),
        ),
    ):
        steps = [("scaler", StandardScaler())]
        if sampler is not None:
            steps.append(("sampler", sampler))
        steps.append(
            (
                "clf",
                LogisticRegression(class_weight=class_weight, **classifier_options),
            )
        )
        pipelines[name] = Pipeline(steps)

    return pipelines


def main() -> None:
    logging.basicConfig(level=config.LOG_LEVEL, format=config.LOG_FORMAT)
    config.ensure_dirs()

    X_train, _, y_train, _ = load_processed()
    logger.info(
        "Train: %d dòng, %d ca gian lận (%.3f%%)",
        len(y_train),
        int(y_train.sum()),
        100 * float(y_train.mean()),
    )

    rows = []
    oofs = {}
    for name, pipeline in build_lr_pipelines().items():
        summary, oof = run_cv(pipeline, X_train, y_train)
        summary_row = {"model": name, **summary}
        rows.append(summary_row)
        oofs[name] = oof

        predictions_path = config.PREDICTIONS_DIR / f"{name}_oof.csv"
        pd.DataFrame(
            {"y_true": y_train.to_numpy(), "y_proba": oof}
        ).to_csv(predictions_path, index=False)

        pipeline.fit(X_train, y_train)
        model_path = config.MODELS_DIR / f"{name}.joblib"
        joblib.dump(pipeline, model_path)
        logger.info(
            "%s: PR-AUC=%.4f ± %.4f; đã lưu mô hình tại %s",
            name,
            summary["pr_auc_mean"],
            summary["pr_auc_std"],
            model_path,
        )
        print(f"Đã lưu OOF: {predictions_path}")

    figure_path = plot_pr_curves(
        {name: (y_train, oof) for name, oof in oofs.items()},
        config.FIGURES_DIR / "04.1_lr_pr_curves.png",
    )

    results = pd.DataFrame(rows)
    metrics_path = save_metrics(results, "lr_cv_summary")
    print("\nKết quả LogisticRegression (Stratified CV trên tập train):")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Đã lưu bảng chỉ số: {metrics_path}")
    print(f"Đã lưu biểu đồ: {figure_path}")


if __name__ == "__main__":
    main()
