from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr
from sklearn.preprocessing import RobustScaler, StandardScaler


@dataclass
class PreprocessedData:
    features: pd.DataFrame
    target: pd.Series
    feature_names: List[str]
    feature_scaler: RobustScaler
    target_scaler: StandardScaler


class ConcreteDataProcessor:
    """Data preprocessing for compressive strength prediction."""

    def __init__(self) -> None:
        self.scaler = RobustScaler()
        self.target_scaler = StandardScaler()

    @staticmethod
    def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
        """Rename columns to standardized abbreviations and enforce ordering."""
        column_mapping = {
            "Strength": "CS",
            "SC": "CS",
            "Age": "Age",
            "AGE": "Age",
            "Cement": "Cem",
            "Cem": "Cem",
            "Blast Furnace Slag": "GGBS",
            "GGBS": "GGBS",
            "Fly Ash": "FA",
            "FA": "FA",
            "Water": "W",
            "W": "W",
            "Superplasticizer": "SP",
            "SP": "SP",
            "Coarse Aggregate": "Cag",
            "Cag": "Cag",
            "Fine Aggregate": "Fag",
            "Fag": "Fag",
        }

        df_renamed = df.rename(columns=column_mapping)
        ordered_cols = ["CS", "Age", "Cem", "GGBS", "FA", "W", "SP", "Cag", "Fag"]
        existing_cols = [c for c in ordered_cols if c in df_renamed.columns]
        return df_renamed[existing_cols]

    def preprocess_data(self, data: pd.DataFrame, target_col: str = "CS") -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        """Preprocess data for modeling (no feature engineering)."""
        data_renamed = self.rename_columns(data)

        feature_cols = [col for col in data_renamed.columns if col not in ("id", target_col)]
        X = data_renamed[feature_cols]
        y = data_renamed[target_col]
        return X, y, feature_cols


class CorrelationAnalyzer:
    """Correlation analysis with statistical significance and triangular heatmap."""

    def calculate_correlation_matrix_with_pvalues(
        self, data: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
        """Calculate Pearson correlation matrix and p-values."""
        processor = ConcreteDataProcessor()
        data_processed = processor.rename_columns(data)

        numeric_cols = [
            col for col in data_processed.select_dtypes(include=[np.number]).columns if col != "id"
        ]
        data_numeric = data_processed[numeric_cols]

        n_vars = len(numeric_cols)
        corr_matrix = np.zeros((n_vars, n_vars))
        pvalue_matrix = np.zeros((n_vars, n_vars))

        for i in range(n_vars):
            for j in range(n_vars):
                if i == j:
                    corr_matrix[i, j] = 1.0
                    pvalue_matrix[i, j] = 0.0
                else:
                    corr, pval = pearsonr(data_numeric.iloc[:, i], data_numeric.iloc[:, j])
                    corr_matrix[i, j] = corr
                    pvalue_matrix[i, j] = pval

        corr_df = pd.DataFrame(corr_matrix, index=numeric_cols, columns=numeric_cols)
        pval_df = pd.DataFrame(pvalue_matrix, index=numeric_cols, columns=numeric_cols)
        return corr_df, pval_df, numeric_cols

    def plot_triangular_correlation_heatmap(
        self,
        data: pd.DataFrame,
        output_path: str = "correlation_matrix_triangular.png",
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Create triangular correlation heatmap with significance markers."""
        corr_df, pval_df, numeric_cols = self.calculate_correlation_matrix_with_pvalues(data)

        fig, ax = plt.subplots(figsize=(12, 10))
        mask = np.triu(np.ones_like(corr_df, dtype=bool), k=1)
        cmap = sns.diverging_palette(230, 20, as_cmap=True)

        sns.heatmap(
            corr_df,
            mask=mask,
            cmap=cmap,
            center=0.0,
            square=True,
            linewidths=0.5,
            cbar_kws={"shrink": 0.6, "label": "Pearson correlation coefficient"},
            ax=ax,
            annot=False,
            fmt=".3f",
        )

        for i in range(len(numeric_cols)):
            for j in range(len(numeric_cols)):
                if i > j:
                    corr_val = corr_df.iloc[i, j]
                    pval = pval_df.iloc[i, j]

                    if pval < 0.001:
                        sig_marker = "***"
                    elif pval < 0.01:
                        sig_marker = "**"
                    elif pval < 0.05:
                        sig_marker = "*"
                    else:
                        sig_marker = ""

                    if sig_marker:
                        text = f"{corr_val:.3f}{sig_marker}"
                    else:
                        text = f"{corr_val:.3f}"

                    text_color = "white" if abs(corr_val) > 0.6 else "black"

                    ax.text(
                        j + 0.5,
                        i + 0.5,
                        text,
                        horizontalalignment="center",
                        verticalalignment="center",
                        fontsize=9,
                        color=text_color,
                        weight="bold" if pval < 0.05 else "normal",
                    )

        ax.set_title(
            "Correlation Matrix with Statistical Significance\n"
            "* p<0.05, ** p<0.01, *** p<0.001",
            fontsize=14,
            fontweight="bold",
            pad=20,
        )

        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=11)
        plt.setp(ax.get_yticklabels(), rotation=0, fontsize=11)

        legend_text = (
            "Significance levels:\n"
            "* p < 0.05\n"
            "** p < 0.01\n"
            "*** p < 0.001"
        )

        ax.text(
            1.02,
            0.7,
            legend_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="center",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8),
        )

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        return corr_df, pval_df


