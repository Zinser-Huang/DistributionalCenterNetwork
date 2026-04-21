#!/usr/bin/env python
# -*-coding:utf-8 -*-
#%%
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import cartopy.crs as ccrs
import matplotlib.gridspec as gridspec
from loguru import logger

import config, utils

#%%
def latitude_tick_labels(ax, lat_ticks=np.arange(-60, 81, 20)):
    """Set latitude tick labels with N/S notation"""
    ax.set_yticks(lat_ticks)
    lat_labels = []
    for lat in lat_ticks:
        if lat > 0:
            lat_labels.append(f'{lat}°N')
        elif lat < 0:
            lat_labels.append(f'{abs(lat)}°S')
        else:
            lat_labels.append('0°')
    ax.set_yticklabels(lat_labels)


def func_spatial_plot(dsParam, save_path):
    """
    Generate spatial distribution plots with maps and latitude profiles

    Parameters:
    -----------
    dsParam : xarray.Dataset
        Dataset containing DPNet parameters (mu_x, sigma_x, mu_y, sigma_y, rho)
        with dimensions (month, Y, X)
    save_path : pathlib.Path
        Path to save the output figure
    """

    color_range = {
        'mu_x': np.arange(0, 501, 100),
        'sigma_x': np.arange(0, 101, 20),
        'mu_y': np.arange(0, 501, 100),
        'sigma_y': np.arange(0, 101, 20),
        'rho': np.arange(-0.8, 0.81, 0.4)
    }

    prec_color_list = ["#D2EEFB", "#7CBBE5", "#569AD1",
                   "#489B9F", "#49AD63", "#79C34C", "#CADA56", "#F9D052",
                   "#F7963B", "#F0602A", "#F03C2B", "#CD181F", "#B21A20",
                   "#5E0000"]

    cmap_name = 'precip'
    my_cmap = colors.LinearSegmentedColormap.from_list(cmap_name, prec_color_list)

    cmaps = {
        'mu_x': my_cmap,
        'sigma_x': 'YlGnBu',
        'mu_y': my_cmap,
        'sigma_y': 'YlGnBu',
        'rho': 'RdBu_r'
    }

    extend = {
        'mu_x': 'max',
        'sigma_x': 'max',
        'mu_y': 'max',
        'sigma_y': 'max',
        'rho': 'both'
    }

    large_fontsize = 12
    small_fontsize = 8

    # Create figure with mixed subplots
    fig = plt.figure(figsize=(9, 13))

    # Main grid: 5 rows, 2 main columns (maps section + profile section)
    gs_main = gridspec.GridSpec(5, 2, width_ratios=[2.5, 0.25],
                                wspace=0.12, hspace=0.56,
                                left=0.05, right=0.95)

    # Sub-grids for maps: tight spacing between months
    gs_maps = []
    for i in range(5):
        gs_maps.append(gridspec.GridSpecFromSubplotSpec(
            1, 2, subplot_spec=gs_main[i, 0],
            wspace=0.002, width_ratios=[1, 1]))

    # Profile subplot positions
    gs_profiles = [gs_main[i, 1] for i in range(5)]

    titles = {
        'mu_x': 'Mean value of forecasts',
        'sigma_x': 'Standard deviation of forecasts',
        'mu_y': 'Mean value of observations',
        'sigma_y': 'Standard deviation of observations',
        'rho': 'Correlation between forecasts and observations'
    }

    titles_ub = {
        'mu_x': r'$\mu_X$',
        'sigma_x': r'$\sigma_X$',
        'mu_y': r'$\mu_Y$',
        'sigma_y': r'$\sigma_Y$',
        'rho': r'$\rho$'
    }

    for midx, metric in enumerate(['mu_x', 'sigma_x', 'mu_y', 'sigma_y', 'rho']):
        kwargs = dict(
            cmap=cmaps[metric],
            norm=colors.Normalize(
                vmin=color_range[metric].min(),
                vmax=color_range[metric].max(),
            )
        )

        # Store latitude means for plotting
        lat_means = {}

        # Create map subplots using nested gridspec
        for month_idx, month_i in enumerate(dsParam.month.values):
            ax = fig.add_subplot(gs_maps[midx][0, month_idx], projection=ccrs.Robinson())

            utils.crs_pcolormesh(
                lats=dsParam.Y,
                lons=dsParam.X,
                data=dsParam[metric].sel(month=month_i).values,
                ax=ax,
                **kwargs
            )
            utils.set_robinson_lat_range(ax, lat_min=-61, lat_max=80)

            # Calculate latitude mean (averaging over longitude)
            lat_means[month_i] = dsParam[metric].sel(month=month_i).mean('X').values
            if midx < 1:
                ax.set_title(config.mth_names[month_i], loc='center', fontweight='bold')

            # Configure gridlines and labels
            draw_labels = [False] * 4

            gl = utils.crs_latlon_ticks(
                ax=ax,
                crs=ccrs.PlateCarree(),
                color='gray',
                alpha=0.5,
                linestyle='--',
                linewidth=0.5,
                draw_labels=tuple(draw_labels),
                xticks=np.arange(-180, 181, 60),
                yticks=[-30, 0, 30, 60],
                xlabel_style={'size': 8},
                ylabel_style={'size': 8}
            )

        # Add row title on the left side
        bbox_row = gs_main[midx, :].get_position(fig)
        fig.text(0.44, bbox_row.y1 + 0.01 if midx > 0 else bbox_row.y1 + 0.018, titles[metric],
                fontsize=large_fontsize, va='center', ha='center')
        fig.text(0.05, bbox_row.y1 + 0.01 if midx > 0 else bbox_row.y1 + 0.018,
                 f'$\\bf{{{config.subplot_ids_no_bracket[midx]}}}$', fontsize=large_fontsize+2,
                  va='center', ha='left')

        # Create latitude profile subplot
        ax_profile = fig.add_subplot(gs_profiles[midx])

        # Plot latitude profiles
        lats = dsParam.Y.values
        ax_profile.plot(
            lat_means[dsParam.month.values[0]], lats, color='#2E86AB', linestyle='--',
            label=config.mth_names[dsParam.month.values[0]], linewidth=1.5)
        ax_profile.plot(
            lat_means[dsParam.month.values[1]], lats, color='#A23B72', linestyle='--',
            label=config.mth_names[dsParam.month.values[1]], linewidth=1.5)

        # Format profile plot
        ax_profile.set_ylim(-61, 80)
        ax_profile.tick_params(labelsize=small_fontsize)
        ax_profile.set_xlabel(titles_ub[metric], fontsize=small_fontsize, labelpad=1.5)

        # Set latitude tick labels with N/S notation
        latitude_tick_labels(ax_profile, lat_ticks=np.arange(-30, 61, 30))

        # Add legend only to first subplot
        if midx == 0:
            ax_profile.legend(
                loc='lower right',
                fontsize='x-small',
                bbox_to_anchor=(1.1, 1.0),
                frameon=False
            )

        # Set y-axis label only for first row
        ax_profile.set_ylabel('Latitude', fontsize=small_fontsize)

        # Add colorbar for each metric below the row
        bbox_maps = gs_main[midx, 0].get_position(fig)

        # Position colorbar horizontally below the maps
        cbar_height = 0.008
        cbar_y = bbox_maps.y0 - 0.02
        cbar_ax = fig.add_axes((bbox_maps.x0 + 0.2, cbar_y, bbox_maps.width - 0.4, cbar_height))
        cbar = utils.add_cbar(
            cbar_ax,
            orientation='horizontal',
            extend=extend[metric],
            ticks=color_range[metric],
            **kwargs
        )
        cbar.ax.tick_params(labelsize=small_fontsize)
        cbar.set_label(f'{titles_ub[metric]} (mm)' if midx < 4 else f'{titles_ub[metric]}', labelpad=-35)

    fig.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()


def main():
    """
    Generate spatial distribution plots using pre-computed data from C01_prepareDataFigure1.py
    """
    GCM_i = config.GCMs[0]  # 'NCEP-CFSv2'

    # Load pre-computed data from C01_prepareDataFigure1.py
    logger.info(f"Loading pre-computed data for {GCM_i}...")
    input_file = config.DIR_data.joinpath(f'01_{GCM_i}_Lead00_SummaryStatistics.nc')

    if not input_file.exists():
        logger.error(f"Pre-computed data file not found: {input_file}")
        logger.error("Please run C01_prepareDataFigure1.py first to generate the data.")
        return

    with xr.open_dataset(input_file) as dsDPNetMvrMean:
        logger.info(f"Data loaded successfully")
        logger.info(f"Dimensions: {dict(dsDPNetMvrMean.dims)}")
        logger.info(f"Variables: {list(dsDPNetMvrMean.data_vars)}")
        logger.info(f"Months: {[config.mth_names[m] for m in dsDPNetMvrMean.month.values]}")

        # Generate plot
        save_path = config.DIR_fig.joinpath(f'Figure1.png')

        logger.info(f"Generating spatial distribution plot...")
        func_spatial_plot(
            dsParam=dsDPNetMvrMean,
            save_path=save_path
        )

        logger.success(f"Figure saved to {save_path}")


if __name__ == '__main__':
    main()
