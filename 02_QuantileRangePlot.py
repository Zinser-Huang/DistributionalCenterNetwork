#!/usr/bin/env python
# -*-coding:utf-8 -*-

import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from matplotlib.lines import Line2D
from loguru import logger

import config, utils


# Plot settings
fontsize = 10
locLeft = [0.02, 0.55]
locBottom = [0.9, 0.75]

model_names = {
    'Raw': 'Raw',
    'DCNet': 'DCNet',
    'LS': 'Linear scaling',
    'QM': 'Quantile mapping',
}


def dpnetQuantileRange(dpnet, obs, ax, dsMetrics):
    """
    Generate quantile range plot for DCNet forecasts

    Parameters
    ----------
    dpnet : xarray.Dataset
        Dataset containing mu, sigma, shiftY parameters
    obs : np.ndarray
        Observations array
    ax : matplotlib.axes.Axes
        Axes object to plot on
    dsMetrics : xarray.Dataset
        Dataset containing CRPSS metrics
    """
    ensIQR = np.array([10, 25, 50, 75, 90])

    iqr_norm = xr.DataArray(
        data=stats.norm.ppf(ensIQR / 100.),
        dims=['quantile'],
        coords={'quantile': ensIQR},
    )

    fcst_iqr = (np.exp(dpnet['mu'] + dpnet['sigma'] * iqr_norm) - dpnet['shiftY']).transpose('quantile', 'year')
    fcst_iqr = fcst_iqr.where(fcst_iqr > 0, other=0.0)

    utils.quantile_range_plot(
        obs=obs,
        ens_quantile=fcst_iqr.values,
        ax=ax,
        linewidth=1.5,
        dig_line=False,
    )

    ax.set_title(
        'CRPSS: {:.2f}%'.format(dsMetrics['crpss_dcnet'].values.item()),
        # fontsize=fontsize,
    )


def ensQuantileRange(fcst, obs, ax, dsMetrics, crpss_var, add_corr=False):
    """
    Generate quantile range plot for ensemble-based forecasts

    Parameters
    ----------
    fcst : np.ndarray
        Forecast ensemble array (years, ensemble_members)
    obs : np.ndarray
        Observations array
    ax : matplotlib.axes.Axes
        Axes object to plot on
    dsMetrics : xarray.Dataset
        Dataset containing CRPSS and correlation metrics
    crpss_var : str
        Name of the CRPSS variable in dsMetrics
    add_corr : bool
        Whether to add correlation text
    """
    utils.quantile_range_plot(
        obs=obs,
        ens=fcst,
        ax=ax,
        linewidth=1.5,
        dig_line=False,
    )

    if add_corr:
        utils.add_text(
            ax=ax, text=['Correlation'],
            data=[dsMetrics['corr_raw'].values],
            loc_left=locLeft[0], sign=[False], fontsize=fontsize+2, loc_bottom=locBottom[0],
        )

    ax.set_title(
        'CRPSS: {:.2f}%'.format(dsMetrics[crpss_var].values.item()),
        # fontsize=fontsize,
    )


def loadData():
    """
    Load pre-computed data from C02_prepareDataFigure2.py

    Returns
    -------
    dsData : xarray.Dataset
        Dataset containing observations, forecasts, and DCNet parameters
    dsMetrics : xarray.Dataset
        Dataset containing CRPSS and correlation metrics
    """

    input_file = config.DIR_data.joinpath(f'02_GridFcstObs.nc')

    if not input_file.exists():
        logger.error(f"Pre-computed data file not found: {input_file}")
        logger.error("Please run C02_prepareDataFigure2.py first to generate the data.")
        raise FileNotFoundError(f"Data file not found: {input_file}")

    with xr.open_dataset(input_file) as ds:
        logger.info(f"Data loaded successfully from {input_file}")
        logger.info(f"  Dimensions: {dict(ds.dims)}")
        logger.info(f"  Variables: {list(ds.data_vars)}")

        # Split into data and metrics
        dsData = ds[[v for v in ds.data_vars if v.startswith('fcst_') or v.startswith('dcnet_') or v == 'obs']]
        dsMetrics = ds[[v for v in ds.data_vars if v.startswith('crpss_') or v.startswith('corr_')]]

        return dsData, dsMetrics


def QuantileRangePlot():
    """
    Generate quantile range plots for all grid cells and methods

    Creates a 3x4 subplot figure:
    - 3 rows: grid cells A, B, C
    - 4 columns: Raw, Linear Scaling, Quantile Mapping, DCNet
    """

    # Load pre-computed data
    dsData, dsMetrics = loadData()

    # Create figure
    fig, arr = plt.subplots(nrows=3, ncols=4, figsize=(12, 9), sharex='row', sharey='row')
    fig.subplots_adjust(wspace=0.1, hspace=0.25)

    grid_letters = ['A', 'B', 'C']

    # Generate plots for each grid cell
    for gidx in range(3):
        # Extract data for this grid cell
        tmpOBS = dsData['obs'].isel(points=gidx)
        tmpRaw = dsData['fcst_raw'].isel(points=gidx).transpose('year', 'M')
        tmpLS = dsData['fcst_ls'].isel(points=gidx).transpose('year', 'M')
        tmpQM = dsData['fcst_qm'].isel(points=gidx).transpose('year', 'M')

        tmpDPNet = {
            'mu': dsData['dcnet_mu'].isel(points=gidx),
            'sigma': dsData['dcnet_sigma'].isel(points=gidx),
            'shiftY': dsData['dcnet_shiftY'].isel(points=gidx),
        }

        # Plot for Raw
        ensQuantileRange(
            fcst=tmpRaw.values,
            obs=tmpOBS.values,
            ax=arr[gidx, 0],
            dsMetrics=dsMetrics.isel(points=gidx),
            crpss_var='crpss_raw',
            add_corr=True,
        )

        # Plot for Linear Scaling
        ensQuantileRange(
            fcst=tmpLS.values,
            obs=tmpOBS.values,
            ax=arr[gidx, 1],
            dsMetrics=dsMetrics.isel(points=gidx),
            crpss_var='crpss_ls',
        )

        # Plot for Quantile Mapping
        ensQuantileRange(
            fcst=tmpQM.values,
            obs=tmpOBS.values,
            ax=arr[gidx, 2],
            dsMetrics=dsMetrics.isel(points=gidx),
            crpss_var='crpss_qm',
        )

        # Plot for DCNet
        dpnetQuantileRange(
            dpnet=tmpDPNet,
            obs=tmpOBS.values,
            ax=arr[gidx, 3],
            dsMetrics=dsMetrics.isel(points=gidx),
        )

        # Get min and max for diagonal reference line
        tmp_min, tmp_max = np.nan, np.nan
        for ax in arr[gidx, :]:
            cur_ymin, cur_ymax = ax.get_ylim()
            cur_xmin, cur_xmax = ax.get_xlim()
            tmp_min = np.nanmin([tmp_min, cur_ymin, cur_xmin])
            tmp_max = np.nanmax([tmp_max, cur_ymax, cur_xmax])

        # Add diagonal line and labels
        for aidx, ax in enumerate(arr[gidx, :]):
            ax.plot(
                [0, tmp_max],
                [0, tmp_max],
                '--', color='grey', linewidth=0.8,
            )

            # Add method title
            if gidx == 0:
                arr[gidx, aidx].text(
                    0.5, 1.15, model_names[config.models[aidx]],
                    fontweight='bold', fontsize=fontsize+1,
                    ha='center', va='bottom', transform=arr[gidx, aidx].transAxes
                )

            # Add x-axis label
            if gidx == 2:
                ax.set_xlabel('Ensemble median (mm)', fontsize=fontsize)

            # Add y-axis label and grid cell label
            if aidx == 0:
                ax.set_ylabel(f'Ensemble spread\nand observation (mm)', fontsize=fontsize)
                ax.text(
                    -0.38, 0.5, f'Grid cell {grid_letters[gidx]}',
                    transform=ax.transAxes,
                    rotation=90, fontweight='bold', va='center', ha='right',
                    fontsize=fontsize+1,
                )

    # Add subplot IDs
    for idx, ax in enumerate(arr.flat):
        ax.set_title(
            config.subplot_ids_no_bracket[idx],
            fontweight='bold', loc='left', fontsize=fontsize+4,
        )
        ax.set_xlim(left=0.0)
        ax.set_ylim(bottom=0.0)

    # Create legend
    legend_elements = [
        Line2D([0], [0], color='lightskyblue', lw=4, label='[10%, 90%] Ensemble spread'),
        Line2D([0], [0], color='blue', lw=4, label='[25%, 75%] Ensemble spread'),
        Line2D([0], [0], color='lightgrey', lw=4, label='[10%, 90%] Climatology'),
        Line2D([0], [0], marker='o', color='white', label='Observation', markersize=7,
               markerfacecolor='red'),
    ]

    fig.legend(
        handles=legend_elements,
        loc='upper center',
        ncol=5,
        bbox_to_anchor=(0.5, 0.06),
        bbox_transform=fig.transFigure,
        fontsize=fontsize,
        frameon=False,
    )

    # Save figure
    output_path = config.DIR_fig.joinpath('Figure2.png')
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    logger.success(f"Figure saved to {output_path}")

    plt.close(fig)


def main():
    """
    Main function to generate quantile range plots using pre-computed data
    """
    logger.info("Starting quantile range plot generation...")
    QuantileRangePlot()
    logger.success("Quantile range plots generated successfully")


if __name__ == '__main__':
    main()
