#!/usr/bin/env python
# -*-coding:utf-8 -*-

import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from pathlib import Path
from loguru import logger

import config
import utils


# Configuration (same as B13)
GCM_i = config.GCMs[0]  # NCEP-CFSv2
METHODS = config.models  # ['Raw', 'LS', 'QM', 'DCNet']
COLUMN_LABELS = ['Raw', 'Linear scaling', 'Quantile mapping', 'DCNet']
BOX_COLORS = ["#FF6347", '#008A89', '#FBA400', '#3271AE']

# Visualization settings
FIGSIZE = (11, 10)
FONTSIZE = config.fontsize
SCATTER_ALPHA = 0.3
SCATTER_SIZE = 2

# Influencing factors configuration for each method (same as B13)
INFLUENCING_FACTORS = {
    'Raw': [
        {'name': 'rb', 'label': 'RB (%)', 'xlim': (-100, 500), },
        {'name': 'alpha_index', 'label': r'$\alpha$ index', 'xlim': (0., 1.0), },
        {'name': 'corr', 'label': 'Correlation', 'xlim': (None, 1.0), }
    ],
    'LS': [
        {'name': 'rb', 'label': 'RB (%)', 'xlim': (-100, 500), },
        {'name': 'alpha_index', 'label': r'$\alpha$ index', 'xlim': (0., 1.0), },
        {'name': 'corr', 'label': 'Correlation', 'xlim': (None, 1.0), }
    ],
    'QM': [
        {'name': 'rb', 'label': 'RB (%)', 'xlim': (-100, 500), },
        {'name': 'alpha_index', 'label': r'$\alpha$ index', 'xlim': (0., 1.0), },
        {'name': 'corr', 'label': 'Correlation', 'xlim': (None, 1.0), }
    ],
    'DCNet': [
        {'name': 'rb', 'label': 'RB (%)', 'xlim': (-100, 500), },
        {'name': 'alpha_index', 'label': r'$\alpha$ index', 'xlim': (0., 1.0), },
        {'name': 'corr', 'label': 'Correlation', 'xlim': (None, 1.0), }
    ]
}

HEXBIN_GRIDSIZE = 35
HEXBIN_MINCNT = 1
HEXBIN_CMAP = [
    mcolors.LinearSegmentedColormap.from_list('Raw', ['#F9F1EF', "#FF6347", "#803021"]),
    mcolors.LinearSegmentedColormap.from_list('LS', ["#EAF7F7", "#008A89", "#005050"]),
    mcolors.LinearSegmentedColormap.from_list('QM', ["#F6F1E6", "#FBA400", "#664200"]),
    mcolors.LinearSegmentedColormap.from_list('DCNet', ["#E3ECF5", "#3271AE", "#152F49"])
]
HEXBIN_NORM = mcolors.LogNorm(vmin=10, vmax=16000)


def load_prepared_data():
    """
    Load pre-computed CRPSS and factor data from C04_prepareDataFigure4.py.

    Returns:
        dsCrpss: Dataset with CRPSS data for all methods
        dsFactors: Dataset with factor data for Raw forecasts
    """
    crpss_file = config.DIR_data.joinpath('04_NCEP-CFSv2_crpss.nc')
    factors_file = config.DIR_data.joinpath('04_NCEP-CFSv2_indicator.nc')

    if not crpss_file.exists():
        raise FileNotFoundError(f"CRPSS data file not found: {crpss_file}. ")
    if not factors_file.exists():
        raise FileNotFoundError(f"Factor data file not found: {factors_file}. ")

    with xr.open_dataset(crpss_file) as ds:
        dsCrpss = ds.load()
    with xr.open_dataset(factors_file) as ds:
        dsFactors = ds.load()

    logger.info(f"Loaded CRPSS data: {list(dsCrpss.data_vars)}")
    logger.info(f"Loaded factor data: {list(dsFactors.data_vars)}")

    dsData = xr.merge([dsCrpss, dsFactors])

    return dsData


def plot_crpss_boxplots(ax_row, dsData):
    """
    Create boxplots showing CRPSS distribution across lead times.

    Adapted from B13_summary_CRPSS_influ_factor.py (lines 146-199)

    Args:
        ax_row: Array of 4 axes (one per method)
        dsData: Merged dataset containing both CRPSS and factor data
    """

    for col_idx, method in enumerate(METHODS):
        ax = ax_row[col_idx]

        # Get CRPSS data for all lead times
        crpss_data = dsData[f'crpss_{method.lower()}']

        # Convert xarray directly to DataFrame using built-in methods
        df = crpss_data.to_dataframe(name='CRPSS').reset_index().dropna(subset=['CRPSS'])
        df['Lead Time'] = (df['L'] - 0.5).astype(int).astype(str)  # Convert 0-indexed to 1-based display

        box_kwargs = {
            'showfliers': True,
            'flierprops': {'marker': '.', 'markersize': 3, 'markeredgecolor': 'none', 'markerfacecolor': 'gray'},
            "showcaps": False,
        }

        # Create boxplot with seaborn
        sns.boxplot(
            data=df,
            x='Lead Time',
            y='CRPSS',
            ax=ax,
            color=BOX_COLORS[col_idx],
            saturation=0.7,
            fliersize=2,
            linewidth=0.6,
            **box_kwargs
        )

        # Styling
        ax.set_xlabel('Lead time (month)', fontsize=FONTSIZE)
        if col_idx == 0:
            ax.set_ylabel('CRPSS (%)', fontsize=FONTSIZE)
        else:
            ax.set_ylabel('')

        ax.tick_params(axis='both', labelsize=FONTSIZE - 1)

        # Add horizontal line at y=0
        ax.axhline(y=0, color='k', linestyle='--', linewidth=0.8, alpha=0.5)
        ax.set_ylim(-100, 80)

        sns.despine(ax=ax, top=True, right=True)


def plot_shap_vs_factor_hexbin(
    ax,
    dsData,
    factor_name,
    method_name,
    factor_config,
    gridsize=60,
    cmap='viridis',
    norm=None,
    mincnt=1,
):
    """
    Create hexbin plot: CRPSS vs factor, colored by point density.

    Adapted from B13_summary_CRPSS_influ_factor.py (lines 202-277)

    Args:
        ax: Matplotlib axis
        dsData: Merged dataset containing both CRPSS and factor data
        factor_name: Name of the factor (e.g., 'alpha_index', 'rb', 'corr')
        factor_config: Dict with factor metadata (label, xlim, etc.)
        gridsize: Number of hexagons along x-axis
        cmap: Colormap for hexagon density
        norm: Normalization for density values
        mincnt: Minimum count to display hexagon
    """
    # Extract data for the specific factor
    tmpDataset = dsData[[factor_name, 'crpss_' + method_name.lower()]]
    tmpStacked = tmpDataset.stack(samples=('L', 'month', 'Y', 'X')).dropna('samples', how='any')

    feature_vals = tmpStacked[factor_name].values
    crpss_vals = tmpStacked['crpss_' + method_name.lower()].values

    if factor_config['xlim'][0] is None:
        x_min = np.nanmin(feature_vals)
    else:
        x_min = factor_config['xlim'][0]
    if factor_config['xlim'][1] is None:
        x_max = np.nanmax(feature_vals)
    else:
        x_max = factor_config['xlim'][1]

    extent = (x_min, x_max, -100, 80)

    # Create hexbin plot
    hb = ax.hexbin(
        feature_vals,
        crpss_vals,
        gridsize=gridsize,
        cmap=cmap,
        norm=norm,
        mincnt=mincnt,
        edgecolors='face',
        linewidths=0.15,
        extent=extent,
    )

    # Apply factor-specific styling
    ax.set_xlabel(factor_config['label'], fontsize=FONTSIZE)
    ax.set_xlim(factor_config['xlim'])

    ax.tick_params(axis='both', labelsize=FONTSIZE - 1)
    sns.despine(ax=ax, top=True, right=True)

    # Add horizontal reference line at y=0
    ax.axhline(y=0, color='k', linestyle='--', linewidth=0.8, alpha=0.4)


def create_summary_plot(dsData, save_path: Path):
    """
    Create 4x4 subplot summary plot of CRPSS vs influencing factors.

    Adapted from B13_summary_CRPSS_influ_factor.py (lines 321-404)

    Layout:
        - Columns: Raw, LS, QM, DCNet (4 methods)
        - Row 1: Boxplots of CRPSS across lead times
        - Rows 2-4: Hexbin plots of CRPSS vs factor

    Args:
        dsData: Merged dataset containing both CRPSS and factor data
        save_path: Path to save the figure
    """
    logger.info("Creating 4x4 summary plot...")

    # Create figure with 4x4 layout
    fig, axes = plt.subplots(
        nrows=4, ncols=4,
        figsize=FIGSIZE,
        gridspec_kw={'hspace': 0.4, 'wspace': 0.15},
        sharey='row'
    )

    # Row 1: Boxplots of CRPSS
    plot_crpss_boxplots(axes[0, :], dsData)

    # Rows 2-4: Hexbin plots for each influencing factor
    for row_idx in range(1, 4):  # Rows 2, 3, 4
        for col_idx, method in enumerate(METHODS):
            ax = axes[row_idx, col_idx]
            factor_config = INFLUENCING_FACTORS[method][row_idx - 1]

            # Create hexbin plot: CRPSS vs factor
            plot_shap_vs_factor_hexbin(
                ax, dsData,
                factor_config['name'],
                method,
                factor_config,
                gridsize=HEXBIN_GRIDSIZE,
                cmap=HEXBIN_CMAP[col_idx],
                norm=HEXBIN_NORM,
            )

            # Add ylabel for first column only
            if col_idx == 0:
                ax.set_ylabel('CRPSS (%)', fontsize=FONTSIZE)
                ax.set_ylim(-100, 80)
            else:
                ax.set_ylabel('')
                ax.set_ylim(-100, 80)

    # Add subplot IDs
    idx = 0
    for row_idx in range(4):
        for col_idx in range(4):
            axes[row_idx, col_idx].text(
                0.01, 1.0,
                config.subplot_ids_no_bracket[idx],
                transform=axes[row_idx, col_idx].transAxes,
                fontsize=FONTSIZE+2,
                fontweight='bold',
                va='bottom',
                ha='left',
            )
            idx += 1

    # Column titles (method names)
    for col_idx, label in enumerate(COLUMN_LABELS):
        axes[0, col_idx].set_title(
            label,
            fontsize=FONTSIZE + 2,
            fontweight='bold', pad=15
        )

    # Save figure
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    logger.info(f"Saved summary plot to: {save_path}")
    plt.close(fig)


def main():
    # Prepare data for plotting
    dsData = load_prepared_data()

    logger.info("\nPreparing data for plotting...")
    output_path = config.DIR_fig.joinpath('Figure4.png')

    # Generate summary plot
    logger.info("\nGenerating summary plot...")
    create_summary_plot(dsData, output_path)

    logger.success("\n" + "=" * 60)
    logger.success(f"Figure 4 generated successfully")
    logger.info(f"Output: {output_path}")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
