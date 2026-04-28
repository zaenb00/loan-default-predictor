# src/train.py
import os
import joblib
import warnings
import numpy as np
import mlflow
import mlflow.sklearn
import optuna
from optuna.samplers import TPESampler

from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from preprocess import run_pipeline
from evaluate import evaluate_model, plot_roc_curves, plot_confusion

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# CONFIG
EXPERIMENT_NAME = "loan-default-prediction"
MLFLOW_URI      = "http://localhost:5000"
MODELS_DIR      = "models"
os.makedirs(MODELS_DIR, exist_ok=True)


# 1. LOGISTIC REGRESSION  (baseline — fast, interpretable)
def train_logistic(X_train, y_train, X_val, y_val, feature_names):
    print("\n🔵 Training Logistic Regression...")

    with mlflow.start_run(run_name="LogisticRegression"):
        params = {
            "C"           : 0.1,       # inverse regularization strength
            "solver"      : "saga",    # handles large datasets efficiently
            "max_iter"    : 1000,
            "class_weight": "balanced",# penalizes misclassifying minority class
            "random_state": 42,
            "n_jobs"      : -1
        }
        model = LogisticRegression(**params)
        model.fit(X_train, y_train)

        # Evaluate
        metrics, proba = evaluate_model(model, X_val, y_val,
                                        label="Logistic Regression — Validation")

        # Log everything to MLflow
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="model")

        # Feature importance (coefficients for LR)
        coefs = np.abs(model.coef_[0])
        top_features = sorted(zip(feature_names, coefs),
                              key=lambda x: x[1], reverse=True)[:5]
        print("\n  Top 5 features (by |coefficient|):")
        for name, coef in top_features:
            print(f"    {name:<35} {coef:.4f}")

        # Save locally too
        joblib.dump(model, f"{MODELS_DIR}/logistic_regression.pkl")
        print(f"  ✅ Saved → {MODELS_DIR}/logistic_regression.pkl")

    return model, metrics, proba


# 2. XGBOOST + OPTUNA TUNING
def train_xgboost(X_train, y_train, X_val, y_val):
    print("\n🟠 Training XGBoost with Optuna tuning...")

    # --- Optuna objective ---
    def objective(trial):
        params = {
            "n_estimators"      : trial.suggest_int("n_estimators", 100, 500),
            "max_depth"         : trial.suggest_int("max_depth", 3, 8),
            "learning_rate"     : trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample"         : trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree"  : trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight"  : trial.suggest_int("min_child_weight", 1, 10),
            "gamma"             : trial.suggest_float("gamma", 0.0, 1.0),
            "reg_alpha"         : trial.suggest_float("reg_alpha", 0.0, 1.0),
            "reg_lambda"        : trial.suggest_float("reg_lambda", 0.0, 1.0),
            "scale_pos_weight"  : 14,  # ratio of negatives/positives ≈ 14
            "use_label_encoder" : False,
            "eval_metric"       : "auc",
            "random_state"      : 42,
            "n_jobs"            : -1,
        }
        model = XGBClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        proba = model.predict_proba(X_val)[:, 1]
        return roc_auc_score_import(y_val, proba)

    from sklearn.metrics import roc_auc_score as roc_auc_score_import

    # Run 30 trials — finds great params in ~2-3 minutes
    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=42)
    )
    study.optimize(objective, n_trials=30, show_progress_bar=True)

    best_params = study.best_params
    best_params.update({
        "scale_pos_weight": 14,
        "use_label_encoder": False,
        "eval_metric": "auc",
        "random_state": 42,
        "n_jobs": -1
    })

    print(f"\n  Best params: {best_params}")
    print(f"  Best val AUC: {study.best_value:.4f}")

    # Train final model with best params
    with mlflow.start_run(run_name="XGBoost_Optuna"):
        model = XGBClassifier(**best_params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )

        metrics, proba = evaluate_model(model, X_val, y_val,
                                        label="XGBoost — Validation")

        # Log to MLflow
        mlflow.log_params(best_params)
        mlflow.log_metrics(metrics)
        mlflow.log_param("optuna_trials", 30)
        mlflow.log_metric("optuna_best_auc", study.best_value)
        mlflow.sklearn.log_model(model, artifact_path="model")

        joblib.dump(model, f"{MODELS_DIR}/xgboost.pkl")
        print(f"  ✅ Saved → {MODELS_DIR}/xgboost.pkl")

    return model, metrics, proba, study


# 3. LIGHTGBM + OPTUNA TUNING
def train_lightgbm(X_train, y_train, X_val, y_val):
    print("\n🟢 Training LightGBM with Optuna tuning...")

    from sklearn.metrics import roc_auc_score as roc_auc_score_import

    def objective(trial):
        params = {
            "n_estimators"    : trial.suggest_int("n_estimators", 100, 500),
            "max_depth"       : trial.suggest_int("max_depth", 3, 8),
            "learning_rate"   : trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves"      : trial.suggest_int("num_leaves", 20, 100),
            "subsample"       : trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 50),
            "reg_alpha"       : trial.suggest_float("reg_alpha", 0.0, 1.0),
            "reg_lambda"      : trial.suggest_float("reg_lambda", 0.0, 1.0),
            "class_weight"    : "balanced",
            "random_state"    : 42,
            "n_jobs"          : -1,
            "verbosity"       : -1,
        }
        model = LGBMClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[
                # early stopping — if val AUC doesn't improve for 20 rounds, stop
                __import__("lightgbm").early_stopping(20, verbose=False),
                __import__("lightgbm").log_evaluation(period=-1)
            ]
        )
        proba = model.predict_proba(X_val)[:, 1]
        return roc_auc_score_import(y_val, proba)

    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=42)
    )
    study.optimize(objective, n_trials=30, show_progress_bar=True)

    best_params = study.best_params
    best_params.update({
        "class_weight": "balanced",
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": -1
    })

    print(f"\n  Best params: {best_params}")
    print(f"  Best val AUC: {study.best_value:.4f}")

    with mlflow.start_run(run_name="LightGBM_Optuna"):
        import lightgbm as lgb
        model = LGBMClassifier(**best_params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[
                lgb.early_stopping(20, verbose=False),
                lgb.log_evaluation(period=-1)
            ]
        )

        metrics, proba = evaluate_model(model, X_val, y_val,
                                        label="LightGBM — Validation")

        mlflow.log_params(best_params)
        mlflow.log_metrics(metrics)
        mlflow.log_param("optuna_trials", 30)
        mlflow.log_metric("optuna_best_auc", study.best_value)
        mlflow.sklearn.log_model(model, artifact_path="model")

        joblib.dump(model, f"{MODELS_DIR}/lightgbm.pkl")
        print(f"  ✅ Saved → {MODELS_DIR}/lightgbm.pkl")

    return model, metrics, proba, study


# 4. COMPARE & REGISTER BEST MODEL
def compare_and_register(models_info: dict, X_test, y_test):
    """
    models_info = {
      "ModelName": {"model": obj, "val_metrics": {...}, "val_proba": array}
    }
    """
    print("\n\n📊 ═══════ MODEL COMPARISON ═══════")
    print(f"{'Model':<22} {'Val AUC':>9} {'Val F1':>9} {'Val Recall':>11}")
    print("─" * 55)

    best_name    = None
    best_auc     = 0
    best_model   = None

    for name, info in models_info.items():
        m = info["val_metrics"]
        print(f"{name:<22} {m['auc_roc']:>9.4f} {m['f1']:>9.4f} {m['recall']:>11.4f}")
        if m["auc_roc"] > best_auc:
            best_auc   = m["auc_roc"]
            best_name  = name
            best_model = info["model"]

    print("─" * 55)
    print(f"🏆 Best model: {best_name} (Val AUC = {best_auc:.4f})")

    # Evaluate winner on held-out TEST set
    print(f"\n🔬 Final evaluation on TEST SET (unseen data):")
    test_metrics, test_proba = evaluate_model(
        best_model, X_test, y_test,
        label=f"{best_name} — TEST SET"
    )

    # Log final test metrics to MLflow
    with mlflow.start_run(run_name=f"BEST_MODEL_{best_name}_TestEval"):
        mlflow.log_param("best_model", best_name)
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.sklearn.log_model(best_model, artifact_path="best_model")

    # Save as the canonical model for the API
    joblib.dump(best_model, f"{MODELS_DIR}/best_model.pkl")
    print(f"\n💾 Best model saved → {MODELS_DIR}/best_model.pkl")

    # ROC curves — all models on validation set
    all_proba = {n: info["val_proba"] for n, info in models_info.items()}
    # Get y_val from first model's stored info
    y_val = models_info[list(models_info.keys())[0]]["y_val"]
    plot_roc_curves(all_proba, y_val, save_path="notebooks/roc_curves.png")

    # Confusion matrix for best model on test
    plot_confusion(
        best_model, X_test, y_test,
        label=best_name,
        save_path="notebooks/confusion_matrix.png"
    )

    return best_model, test_metrics


def main():
    # --- Setup MLflow ---
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    print(f"📡 MLflow tracking at: {MLFLOW_URI}")
    print(f"🧪 Experiment: {EXPERIMENT_NAME}")

    # --- Run preprocessing pipeline ---
    X_train, X_val, X_test, y_train, y_val, y_test, feature_names = run_pipeline()

    # --- Train all models ---
    lr_model,  lr_metrics,  lr_proba         = train_logistic(
        X_train, y_train, X_val, y_val, feature_names
    )
    xgb_model, xgb_metrics, xgb_proba, _     = train_xgboost(
        X_train, y_train, X_val, y_val
    )
    lgb_model, lgb_metrics, lgb_proba, _     = train_lightgbm(
        X_train, y_train, X_val, y_val
    )

    # --- Compare & pick winner ---
    models_info = {
        "LogisticRegression": {
            "model": lr_model, "val_metrics": lr_metrics,
            "val_proba": lr_proba, "y_val": y_val
        },
        "XGBoost": {
            "model": xgb_model, "val_metrics": xgb_metrics,
            "val_proba": xgb_proba, "y_val": y_val
        },
        "LightGBM": {
            "model": lgb_model, "val_metrics": lgb_metrics,
            "val_proba": lgb_proba, "y_val": y_val
        },
    }

    best_model, test_metrics = compare_and_register(models_info, X_test, y_test)

    print("\n\n🎉 Phase 4 Complete!")
    print("   → Open http://localhost:5000 to explore all runs in MLflow")
    print("   → models/best_model.pkl is ready for the API")


if __name__ == "__main__":
    main()