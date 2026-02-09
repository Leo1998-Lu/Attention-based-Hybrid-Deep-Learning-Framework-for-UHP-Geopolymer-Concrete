from __future__ import annotations

import argparse
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import RobustScaler, StandardScaler
import torch
import torch.nn as nn

from config import SEED, configure_plot_style, get_device, set_global_seed
from data import ConcreteDataProcessor, CorrelationAnalyzer
from models import (
    CNNLSTMAttention,
    CNNLSTMFeatureMaskAttention,
    ConcreteStrengthCNN,
    ConcreteStrengthLSTM,
    MLP,
    TabFPN,
)


class CrossValidationTrainer:
    """5-fold cross-validation trainer with early stopping and logging."""

    def __init__(self, data_processor: ConcreteDataProcessor) -> None:
        self.data_processor = data_processor
        self.device = get_device()
        self.cv_folds = 5
        self.max_epochs = 100

    def train_pytorch_model_cv(
        self,
        model_class,
        X: pd.DataFrame,
        y: pd.Series,
        **model_kwargs,
    ) -> Dict[str, List]:
        """Train a PyTorch model with K-fold cross-validation."""
        kfold = KFold(n_splits=self.cv_folds, shuffle=True, random_state=SEED)
        cv_results: Dict[str, List] = {
            "train_losses": [],
            "val_losses": [],
            "fold_scores": [],
            "predictions": [],
            "actuals": [],
        }

        for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
            print(f"Training fold {fold + 1}/{self.cv_folds}")

            X_train_fold = X.iloc[train_idx].values
            X_val_fold = X.iloc[val_idx].values
            y_train_fold = y.iloc[train_idx].values
            y_val_fold = y.iloc[val_idx].values

            scaler = RobustScaler()
            target_scaler = StandardScaler()

            X_train_scaled = scaler.fit_transform(X_train_fold)
            X_val_scaled = scaler.transform(X_val_fold)

            y_train_scaled = target_scaler.fit_transform(y_train_fold.reshape(-1, 1)).flatten()
            y_val_scaled = target_scaler.transform(y_val_fold.reshape(-1, 1)).flatten()

            model = model_class(X_train_scaled.shape[1], **model_kwargs).to(self.device)
            criterion = nn.MSELoss()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

            X_train_tensor = torch.as_tensor(X_train_scaled, dtype=torch.float32, device=self.device)
            y_train_tensor = torch.as_tensor(y_train_scaled, dtype=torch.float32, device=self.device)
            X_val_tensor = torch.as_tensor(X_val_scaled, dtype=torch.float32, device=self.device)
            y_val_tensor = torch.as_tensor(y_val_scaled, dtype=torch.float32, device=self.device)

            train_losses: List[float] = []
            val_losses: List[float] = []
            best_val_loss = float("inf")
            patience_counter = 0
            best_model_state = None

            for epoch in range(self.max_epochs):
                model.train()
                optimizer.zero_grad()
                outputs = model(X_train_tensor).squeeze()
                train_loss = criterion(outputs, y_train_tensor)
                train_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_outputs = model(X_val_tensor).squeeze()
                    val_loss = criterion(val_outputs, y_val_tensor)

                train_losses.append(train_loss.item())
                val_losses.append(val_loss.item())

                if val_loss.item() < best_val_loss:
                    best_val_loss = val_loss.item()
                    patience_counter = 0
                    best_model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= 20:
                        break

            if best_model_state is not None:
                model.load_state_dict(best_model_state)

            model.eval()
            with torch.no_grad():
                fold_predictions_scaled = model(X_val_tensor).squeeze().cpu().numpy()
                fold_predictions = target_scaler.inverse_transform(
                    fold_predictions_scaled.reshape(-1, 1)
                ).flatten()

            cv_results["train_losses"].append(train_losses)
            cv_results["val_losses"].append(val_losses)
            cv_results["predictions"].extend(fold_predictions)
            cv_results["actuals"].extend(y_val_fold)

            fold_r2 = r2_score(y_val_fold, fold_predictions)
            cv_results["fold_scores"].append(fold_r2)

            print(f"Fold {fold + 1} R²: {fold_r2:.4f}, Epochs: {len(train_losses)}")

        return cv_results

    @staticmethod
    def evaluate_cv_results(cv_results: Dict[str, List], model_name: str) -> Dict:
        """Compute evaluation metrics from cross-validation outputs."""
        predictions = np.array(cv_results["predictions"])
        actuals = np.array(cv_results["actuals"])

        mse = mean_squared_error(actuals, predictions)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(actuals, predictions)
        r2 = r2_score(actuals, predictions)
        mape = np.mean(np.abs((actuals - predictions) / actuals)) * 100.0

        fold_scores = cv_results["fold_scores"]
        cv_mean = float(np.mean(fold_scores))
        cv_std = float(np.std(fold_scores))

        results = {
            "RMSE": rmse,
            "MAE": mae,
            "R²": r2,
            "MAPE": mape,
            "CV_Mean_R²": cv_mean,
            "CV_Std_R²": cv_std,
            "Fold_Scores": fold_scores,
            "predictions": predictions,
            "actuals": actuals,
        }

        print(f"\n{model_name} Cross-Validation Results:")
        print(f"  Overall R²: {r2:.4f}")
        print(f"  CV Mean R²: {cv_mean:.4f} ± {cv_std:.4f}")
        print(f"  RMSE: {rmse:.3f} MPa")
        print(f"  MAE: {mae:.3f} MPa")
        print(f"  MAPE: {mape:.2f}%")
        return results

    def train_all_models(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Dict]:
        """Train all configured models with cross-validation."""
        all_results: Dict[str, Dict] = {}

        print("Starting 5-fold cross-validation analysis...")
        print(f"Dataset size: {len(X)} samples, {X.shape[1]} features")
        print(f"Maximum epochs per fold: {self.max_epochs}")

        model_specs = [
            ("MLP", MLP, dict(hidden_dims=[256, 128, 64], dropout_rate=0.3)),
            ("CNN", ConcreteStrengthCNN, dict(dropout_rate=0.3)),
            ("LSTM", ConcreteStrengthLSTM, dict(hidden_dim=128, num_layers=2, dropout_rate=0.3)),
            ("TabFPN", TabFPN, dict(dropout_rate=0.3)),
            ("CNN-LSTM-Attention", CNNLSTMAttention, dict(hidden_dim=128, dropout_rate=0.3)),
            (
                "CNN-LSTM-FeatureMaskAttention",
                CNNLSTMFeatureMaskAttention,
                dict(hidden_dim=128, dropout_rate=0.3),
            ),
        ]

        for name, model_class, kwargs in model_specs:
            print("\n" + "=" * 50)
            print(f"Training {name}")
            print("=" * 50)
            cv_results = self.train_pytorch_model_cv(model_class, X, y, **kwargs)
            evaluated = self.evaluate_cv_results(cv_results, name)
            evaluated["train_losses"] = cv_results["train_losses"]
            evaluated["val_losses"] = cv_results["val_losses"]
            all_results[name] = evaluated

        return all_results

    @staticmethod
    def create_results_visualization(results: Dict[str, Dict]) -> None:
        """Create a multi-panel visualization comparing model performance."""
        fig = plt.figure(figsize=(12, 8))
        gs = fig.add_gridspec(4, 3)

        models = [
            "MLP",
            "CNN",
            "LSTM",
            "TabFPN",
            "CNN-LSTM-Attention",
            "CNN-LSTM-FeatureMaskAttention",
        ]
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

        ax1 = fig.add_subplot(gs[0, :])
        cv_means = [results[model]["CV_Mean_R²"] for model in models]
        cv_stds = [results[model]["CV_Std_R²"] for model in models]

        bars = ax1.bar(models, cv_means, yerr=cv_stds, capsize=5, color=colors, alpha=0.8)
        ax1.set_ylabel("R² Score")
        ax1.set_title(
            "a) Cross-validation performance comparison",
            fontweight="bold",
            loc="left",
            fontsize=12,
        )
        ax1.set_ylim(0, 1)
        ax1.grid(True, alpha=0.3, axis="y")

        for bar, mean, std in zip(bars, cv_means, cv_stds):
            height = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + std + 0.01,
                f"{mean:.3f}±{std:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

        plt.setp(ax1.get_xticklabels(), rotation=15, ha="right")

        for i, model in enumerate(models):
            row = 1 + i // 3
            col = i % 3
            ax = fig.add_subplot(gs[row, col])

            predictions = results[model]["predictions"]
            actuals = results[model]["actuals"]

            ax.scatter(actuals, predictions, alpha=0.6, color=colors[i], s=15)

            min_val = min(actuals.min(), predictions.min())
            max_val = max(actuals.max(), predictions.max())
            ax.plot([min_val, max_val], [min_val, max_val], "k--", linewidth=1.5)

            x_range = np.linspace(min_val, max_val, 100)
            ax.fill_between(x_range, x_range * 0.8, x_range * 1.2, alpha=0.1, color="gray")

            ax.set_xlabel("Actual strength (MPa)")
            ax.set_ylabel("Predicted strength (MPa)")
            ax.set_title(f"{chr(98 + i)}) {model}", fontweight="bold", loc="left")

            r2 = results[model]["R²"]
            cv_r2 = results[model]["CV_Mean_R²"]
            cv_std = results[model]["CV_Std_R²"]
            rmse = results[model]["RMSE"]
            stats_text = f"R² = {r2:.3f}\nCV = {cv_r2:.3f}±{cv_std:.3f}\nRMSE = {rmse:.2f}"

            ax.text(
                0.05,
                0.95,
                stats_text,
                transform=ax.transAxes,
                fontsize=8,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
            )

            ax.grid(True, alpha=0.3)
            ax.set_aspect("equal", adjustable="box")

        plt.suptitle(
            "Concrete Strength Prediction: Model Comparison with FeatureMaskAttention",
            fontsize=16,
            fontweight="bold",
            y=0.98,
        )

        plt.savefig("cv_results_comparison_with_fma.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    @staticmethod
    def create_model_performance_summary(results: Dict[str, Dict]) -> None:
        """Create summary plots of metrics, R², complexity, and CV distributions."""
        models = [
            "MLP",
            "CNN",
            "LSTM",
            "TabFPN",
            "CNN-LSTM-Attention",
            "CNN-LSTM-FeatureMaskAttention",
        ]

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        metrics = ["RMSE", "MAE", "MAPE"]
        x = np.arange(len(models))
        width = 0.25

        ax1 = axes[0, 0]
        for i, metric in enumerate(metrics):
            values = [results[model][metric] for model in models]
            offset = (i - 1) * width
            ax1.bar(x + offset, values, width, label=metric, alpha=0.8)

        ax1.set_xlabel("Model")
        ax1.set_ylabel("Error metrics")
        ax1.set_title("a) Error metrics comparison", fontweight="bold", loc="left")
        ax1.set_xticks(x)
        ax1.set_xticklabels(models, rotation=45, ha="right")
        ax1.legend()
        ax1.grid(True, alpha=0.3, axis="y")

        ax2 = axes[0, 1]
        cv_means = [results[model]["CV_Mean_R²"] for model in models]
        cv_stds = [results[model]["CV_Std_R²"] for model in models]
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

        ax2.bar(models, cv_means, yerr=cv_stds, capsize=3, color=colors, alpha=0.8)
        ax2.set_ylabel("R² Score")
        ax2.set_title("b) R² with cross-validation uncertainty", fontweight="bold", loc="left")
        ax2.set_ylim(0, 1)
        ax2.grid(True, alpha=0.3, axis="y")
        plt.setp(ax2.get_xticklabels(), rotation=45, ha="right")

        ax3 = axes[1, 0]
        complexity = [3, 5, 6, 7, 8, 9]
        performance = cv_means

        ax3.scatter(complexity, performance, c=colors, s=100, alpha=0.8)
        for i, model in enumerate(models):
            ax3.annotate(
                model.replace("-", "\n"),
                (complexity[i], performance[i]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
            )

        ax3.set_xlabel("Model Complexity (relative)")
        ax3.set_ylabel("R² Score")
        ax3.set_title("c) Complexity vs Performance", fontweight="bold", loc="left")
        ax3.grid(True, alpha=0.3)

        ax4 = axes[1, 1]
        positions = range(1, len(models) + 1)
        violin_parts = ax4.violinplot(
            [results[model]["Fold_Scores"] for model in models],
            positions=positions,
            showmeans=True,
            showmedians=True,
        )

        for i, pc in enumerate(violin_parts["bodies"]):
            pc.set_facecolor(colors[i])
            pc.set_alpha(0.7)

        ax4.set_xticks(list(positions))
        ax4.set_xticklabels([model.replace("-", "\n") for model in models], rotation=45, ha="right")
        ax4.set_ylabel("R² Score")
        ax4.set_title("d) Cross-validation score distribution", fontweight="bold", loc="left")
        ax4.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        plt.savefig("model_performance_summary.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    @staticmethod
    def print_comprehensive_summary(results: Dict[str, Dict]) -> None:
        """Print a detailed cross-validation summary including ranking and significance tests."""
        models = [
            "MLP",
            "CNN",
            "LSTM",
            "TabFPN",
            "CNN-LSTM-Attention",
            "CNN-LSTM-FeatureMaskAttention",
        ]

        print("\n" + "=" * 100)
        print("5-FOLD CROSS-VALIDATION COMPREHENSIVE SUMMARY")
        print("=" * 100)

        print("\nTraining Configuration:")
        print(f"  - Random seed: {SEED}")
        print(f"  - Cross-validation folds: 5")
        print(f"  - Maximum epochs per fold: 100")
        print(f"  - Device used: {get_device()}")
        print(f"  - Models compared: {len(models)}")

        print("\nPerformance Summary:")
        print(
            f"{'Model':<35} {'CV R² Mean':<12} {'CV R² Std':<12} "
            f"{'Overall R²':<12} {'RMSE':<8} {'MAE':<8} {'MAPE':<8}"
        )
        print("-" * 100)

        for model in models:
            cv_mean = results[model]["CV_Mean_R²"]
            cv_std = results[model]["CV_Std_R²"]
            overall_r2 = results[model]["R²"]
            rmse = results[model]["RMSE"]
            mae = results[model]["MAE"]
            mape = results[model]["MAPE"]
            print(
                f"{model:<35} {cv_mean:<12.4f} {cv_std:<12.4f} "
                f"{overall_r2:<12.4f} {rmse:<8.3f} {mae:<8.3f} {mape:<8.2f}"
            )

        cv_ranking = sorted(
            [(model, results[model]["CV_Mean_R²"], results[model]["CV_Std_R²"]) for model in models],
            key=lambda x: x[1],
            reverse=True,
        )

        print("\nModel Ranking by Cross-Validation R²:")
        for i, (model, cv_mean, cv_std) in enumerate(cv_ranking, 1):
            print(f"  {i}. {model:<35} {cv_mean:.4f} ± {cv_std:.4f}")

        print("\nStatistical Significance Analysis (paired t-tests between top models):")
        best_model = cv_ranking[0][0]
        best_scores = results[best_model]["Fold_Scores"]

        for i in range(1, min(4, len(cv_ranking))):
            compare_model = cv_ranking[i][0]
            compare_scores = results[compare_model]["Fold_Scores"]
            t_stat, p_value = ttest_rel(best_scores, compare_scores)
            significance = "Significant" if p_value < 0.05 else "Not significant"
            print(
                f"  {best_model} vs {compare_model}: t={t_stat:.3f}, "
                f"p={p_value:.4f} ({significance})"
            )

        if "CNN-LSTM-FeatureMaskAttention" in results:
            fma_rank = next(
                i
                for i, (model, _, _) in enumerate(cv_ranking, 1)
                if model == "CNN-LSTM-FeatureMaskAttention"
            )
            print("\nFeatureMaskAttention Analysis:")
            print(f"  - CNN-LSTM-FeatureMaskAttention rank: {fma_rank}/{len(models)}")
            print(
                "  - CNN-LSTM-FeatureMaskAttention CV R²: "
                f"{results['CNN-LSTM-FeatureMaskAttention']['CV_Mean_R²']:.4f} "
                f"± {results['CNN-LSTM-FeatureMaskAttention']['CV_Std_R²']:.4f}"
            )
            if "CNN-LSTM-Attention" in results:
                std_attn_r2 = results["CNN-LSTM-Attention"]["CV_Mean_R²"]
                fma_r2 = results["CNN-LSTM-FeatureMaskAttention"]["CV_Mean_R²"]
                improvement = fma_r2 - std_attn_r2
                print(
                    "  - Improvement over CNN-LSTM-Attention: "
                    f"{improvement:+.4f} R²"
                )

        best_model_name = cv_ranking[0][0]
        print(f"\nBest Performing Model: {best_model_name}")
        print(
            "  - Cross-validation R²: "
            f"{results[best_model_name]['CV_Mean_R²']:.4f} "
            f"± {results[best_model_name]['CV_Std_R²']:.4f}"
        )
        print(f"  - Overall R²: {results[best_model_name]['R²']:.4f}")
        print(f"  - RMSE: {results[best_model_name]['RMSE']:.3f} MPa")
        print(f"  - MAPE: {results[best_model_name]['MAPE']:.2f}%")
        print("=" * 100)


def create_training_curves_visualization(results: Dict[str, Dict]) -> None:
    """Create average training and validation loss curves across folds for each model."""
    models = [
        "MLP",
        "CNN",
        "LSTM",
        "TabFPN",
        "CNN-LSTM-Attention",
        "CNN-LSTM-FeatureMaskAttention",
    ]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.flatten()

    for i, (model, color) in enumerate(zip(models, colors)):
        if model not in results or "train_losses" not in results[model]:
            continue
        ax = axes[i]

        all_train_losses = results[model]["train_losses"]
        all_val_losses = results[model]["val_losses"]
        max_epochs = max(len(losses) for losses in all_train_losses)

        train_losses_padded = np.full((len(all_train_losses), max_epochs), np.nan)
        val_losses_padded = np.full((len(all_val_losses), max_epochs), np.nan)

        for j, (train_loss, val_loss) in enumerate(zip(all_train_losses, all_val_losses)):
            train_losses_padded[j, : len(train_loss)] = train_loss
            val_losses_padded[j, : len(val_loss)] = val_loss

        mean_train_losses = np.nanmean(train_losses_padded, axis=0)
        mean_val_losses = np.nanmean(val_losses_padded, axis=0)
        epochs = range(1, len(mean_train_losses) + 1)

        ax.plot(epochs, mean_train_losses, color=color, linewidth=1.5, label="Training")
        ax.plot(
            epochs,
            mean_val_losses,
            color=color,
            linewidth=1.5,
            linestyle="--",
            label="Validation",
        )

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (MSE)")
        ax.set_title(model, fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_yscale("log")

    plt.suptitle(
        "Training Curves (5-Fold CV Average) - All Models",
        fontsize=16,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig("training_curves_cv.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_comprehensive_cv_analysis(data_path: str) -> Tuple[pd.DataFrame | None, Dict | None]:
    """Run the full 5-fold CV pipeline from raw CSV to visualizations and summary."""
    set_global_seed(SEED)
    configure_plot_style()

    print("Concrete Strength Prediction: 5-Fold Cross-Validation Analysis")
    print("=" * 75)
    print(f"Random seed: {SEED} (for reproducibility)")

    try:
        data = pd.read_csv(data_path)
        print(f"Successfully loaded data from {data_path}")
    except FileNotFoundError:
        print(f"Error: File '{data_path}' not found.")
        return None, None
    except Exception as exc:
        print(f"Error loading data: {exc}")
        return None, None

    print(f"Dataset shape: {data.shape}")
    print(f"Original columns: {list(data.columns)}")

    processor = ConcreteDataProcessor()
    correlation_analyzer = CorrelationAnalyzer()

    data_processed = processor.rename_columns(data)
    print(f"Abbreviated columns: {list(data_processed.columns)}")

    print("\nCreating correlation analysis...")
    corr_df, pval_df = correlation_analyzer.plot_triangular_correlation_heatmap(data)
    _ = (corr_df, pval_df)  # to avoid unused variable in some linters

    print("\nPreprocessing data...")
    X, y, feature_cols = processor.preprocess_data(data)
    print(f"Features: {feature_cols}")
    print("Target: CS (Compressive Strength)")

    trainer = CrossValidationTrainer(processor)

    print("\nStarting model training...")
    results = trainer.train_all_models(X, y)

    print("\nCreating results visualizations...")
    trainer.create_results_visualization(results)
    trainer.create_model_performance_summary(results)

    print("\nCreating training curves...")
    create_training_curves_visualization(results)

    trainer.print_comprehensive_summary(results)

    return data, results


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Attention-based hybrid deep learning framework for compressive strength "
            "prediction of ultra-high-performance geopolymer concrete."
        )
    )
    parser.add_argument(
        "--data-path",
        type=str,
        required=True,
        help="Path to the input CSV file containing mix design and strength data.",
    )
    args = parser.parse_args()
    run_comprehensive_cv_analysis(args.data_path)


if __name__ == "__main__":
    main()


