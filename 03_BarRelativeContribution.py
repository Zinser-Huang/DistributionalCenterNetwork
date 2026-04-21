#!/usr/bin/env python
# -*-coding:utf-8 -*-

import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from loguru import logger

import config, utils


# Configuration constants (copied from B08_shap_barplot.py)
FEATURE_DISPLAY_NAMES = {
    'fcst_mean': 'Mean (forecasts)',
    'fcst_cv': '$C_v$ (forecasts)',
    'fcst_cs': '$C_s$ (forecasts)',
    'obs_mean': 'Mean (observations)',
    'obs_cv': '$C_v$ (observations)',
    'obs_cs': '$C_s$ (observations)',
    'rmse': 'RMSE',
    'alpha_index': r'$\alpha$ index',
    'rb': 'RB',
    'corr': 'Correlation',
    'iqr': 'AWPI'
}

FORECAST_TYPES = ['Raw', 'LS', 'QM', 'DCNet']
SUBPLOT_TITLES = ['Raw', 'Linear scaling', 'Quantile mapping', 'DCNet']

fontsize = 14


def get_nature_color_scheme():
    """Return Nature journal style colors for three feature categories."""
    return {
        'fcst_group': '#E2533E',
        'obs_group': '#F7E3AA',
        'other_metrics': '#439AD8'
    }


def get_feature_color(feature_name, color_scheme):
    """Get color for a feature based on its category."""
    feature_lower = feature_name.lower()
    if any(keyword in feature_lower for keyword in ['fcst', 'iqr']):
        return color_scheme['fcst_group']
    elif 'obs' in feature_lower:
        return color_scheme['obs_group']
    else:
        return color_scheme['other_metrics']


def loadData():
    """Load pre-computed SHAP data from C03_prepareDataFigure3.py"""
    input_file = config.DIR_data.joinpath('03_RelativeContribution.nc')

    if not input_file.exists():
        logger.error(f"Pre-computed data file not found: {input_file}")
        raise FileNotFoundError(f"Pre-computed data file not found: {input_file}. ")

    with xr.open_dataset(input_file) as ds:
        logger.info(f"Data loaded from {input_file}")
        logger.info(f"  Forecast types: {FORECAST_TYPES}")
        logger.info(f"  Features: {len(ds.feature.values)}")
        return ds


def shapBarplotCombined(ds, save_path):
    """
    Create a combined 1x4 bar plot of SHAP feature importance.

    Directly adapted from B08_shap_barplot.py lines 198-280.
    Uses pre-computed ordered_values_pct from C03_prepareDataFigure3.py.

    Parameters:
    -----------
    ds : xr.Dataset
        Dataset containing pre-computed ordered_values_pct variables
    save_path : Path
        Path to save the figure
    """
    logger.info("Creating combined SHAP barplot...")

    nature_colors = get_nature_color_scheme()

    fig, axes = plt.subplots(1, 4, figsize=(16, 9), sharey=True, sharex=True)

    # Data variable names in dataset
    var_names = ['ordered_values_pct_raw', 'ordered_values_pct_ls',
                 'ordered_values_pct_qm', 'ordered_values_pct_dcnet']

    for i, (forecast_type, var_name, title) in enumerate(zip(FORECAST_TYPES, var_names, SUBPLOT_TITLES)):
        ax = axes[i]

        # Get pre-computed data
        ordered_values_pct = ds[var_name].values
        features = ds['feature'].values
        display_names = [FEATURE_DISPLAY_NAMES.get(f, f) for f in features]
        bar_colors = [get_feature_color(f, nature_colors) for f in features]

        x_pos = np.arange(len(features))
        bars = ax.bar(x_pos, ordered_values_pct, color=bar_colors,
                      edgecolor='black', linewidth=0.5, alpha=0.85)

        # Value labels on top of bars
        for bar, val in zip(bars, ordered_values_pct):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    f'{val:.2f}', ha='center', va='bottom',
                    fontsize=fontsize-5, fontweight='bold')

        ax.set_ylim(0, 77)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(display_names, fontsize=fontsize+2, rotation=90, ha='center')

        ax.set_title(title, fontsize=fontsize+4, fontweight='bold')
        ax.set_title(config.subplot_ids_no_bracket[i], loc='left',
                     fontsize=fontsize+6, fontweight='bold')

        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)

        if i == 0:
            ax.set_ylabel('Relative contribution (%)', fontsize=fontsize+2)
            ax.set_yticklabels(ax.get_yticks(), fontsize=fontsize)

    # Shared legend at bottom
    colorLabels = {
        'fcst_group': 'Characteristics of forecasts',
        'obs_group': 'Characteristics of observations',
        'other_metrics': 'Metrics of verification'
    }
    legend_elements = [mpatches.Patch(facecolor=nature_colors[cat], label=colorLabels[cat])
                       for cat in nature_colors.keys()]
    fig.legend(handles=legend_elements, loc='lower center', ncol=3,
               bbox_to_anchor=(0.5, -0.05), fontsize=fontsize)

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    logger.success(f"Figure saved to {save_path}")
    plt.close()


def main():
    """Generate SHAP barplot using pre-computed data"""
    logger.info("Starting SHAP barplot generation...")

    ds = loadData()

    output_path = config.DIR_fig.joinpath('Figure3.png')

    shapBarplotCombined(ds, output_path)
    logger.success("SHAP barplot generated successfully")


if __name__ == '__main__':
    main()
