#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
Streamlined utilities for D01-D04 figure generation scripts
Contains only functions used by D01-D04 scripts.
"""

import os
import pathlib
from pathlib import Path
from typing import Union, Optional
from loguru import logger

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colorbar, axes

import cartopy.crs as ccrs
import cartopy.feature as cf
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import matplotlib.ticker as mticker

# Common settings
fontsize = 10
alignment = {
    'horizontalalignment': 'left',
    'verticalalignment': 'bottom',
}


def make_path(path_list: list, parent_dir: Optional[Path] = None) -> pathlib.Path:

    if parent_dir is not None:
        path = parent_dir.joinpath(*path_list)
    else:
        path = Path(*path_list)

    path.mkdir(parents = True, exist_ok=True)

    return path


def crs_pcolormesh(lats: np.ndarray, lons: np.ndarray, data: np.ndarray,
                   ax: Union[plt.Axes, None] = None,
                   linewidth: float = 0.5, proj: str = 'PlateCarree',
                   nan_color: Union[str, None] = None, **kwargs):
    """
    plot spatial pcolormesh using cartopy
    Args:
        lats: array of lat
        lons: array of lon
        data: data to be plotted
        ax: plt.Axes
        linewidth: linewidth for coastline
        proj: projection of lon, lat, array
        **kwargs:

    Returns:

    """

    if ax is None:
        fig, ax = plt.subplots(subplot_kw={'projection': getattr(ccrs, proj)()})

    if nan_color is not None:
        masked_data = np.ma.masked_invalid(data)
        ax.set_facecolor(nan_color)
    else:
        masked_data = np.asarray(data)

    proj = getattr(ccrs, proj)()

    # check whther lat and lon are 1D or 2D
    if (lats.ndim == 2) & (lons.ndim == 2):
        assert lats.shape == data.shape
        assert lons.shape == data.shape
        plt_lon, plt_lat = lons.copy(), lats.copy()
    elif (lats.ndim == 1) & (lons.ndim == 1):
        assert len(lats) == data.shape[0]
        assert len(lons) == data.shape[1]
        # meshgrid
        plt_lon, plt_lat = np.meshgrid(lons, lats)
    else:
        raise ValueError('Check the dimension of lat and lon.')

    ax.add_feature(
        cf.COASTLINE,
        linewidth = linewidth,
        zorder = 5
    )
    # specify the projection of lat and lon for data
    pcolor = ax.pcolormesh(
        plt_lon, plt_lat,
        masked_data,
        transform = proj,
        **kwargs
    )

    return pcolor


def crs_latlon_ticks(ax: plt.Axes, crs, xticks: Union[np.ndarray, list, None] = None,
                     yticks: Union[np.ndarray, list, None] = None,
                     draw_labels: tuple = (True, False, True, False), **kwargs):
    """
    add lat and lon ticks for cartopy (global map)
    Args:
        ax: plt.Axes
        xticks: array of xticks
        yticks: array of yticks
        **kwargs:

    Returns:

    """

    gridlines = ax.gridlines(
        crs=crs,
        draw_labels=True,
        **kwargs
    )

    if xticks is None:
        xticks = np.arange(-180, 181, 60)

    if yticks is None:
        yticks = np.arange(-90, 91, 30)

    # set longitude locator
    gridlines.xlocator = mticker.FixedLocator(xticks)
    gridlines.xformatter = LONGITUDE_FORMATTER

    # set latitude locator
    gridlines.ylocator = mticker.FixedLocator(yticks)
    gridlines.yformatter = LATITUDE_FORMATTER

    # set the labels
    gridlines.left_labels = draw_labels[0]
    gridlines.right_labels = draw_labels[1]
    gridlines.bottom_labels = draw_labels[2]
    gridlines.top_labels = draw_labels[3]

    return ax


def set_robinson_lat_range(ax, lat_min=-61, lat_max=80):

    ax.set_global()
    robin_proj = ccrs.Robinson()
    proj_south = robin_proj.transform_point(0, lat_min, ccrs.PlateCarree())[1]
    proj_north = robin_proj.transform_point(0, lat_max, ccrs.PlateCarree())[1]

    ax.set_ylim(proj_south, proj_north)


def add_cbar(ax, **kwargs):
    """
    Add a colorbar
    Args:
        ax: plt.Axes
        **kwargs:

    Returns:

    """
    cb = colorbar.ColorbarBase(
        ax,
        **kwargs
    )

    return cb


def quantile_range_plot(obs: np.ndarray, ens: Optional[np.ndarray] = None,
                        ens_quantile: Optional[np.ndarray] = None,
                        ax: Optional[axes.Axes] = None, upper: Optional[float] = None,
                        lower: Optional[float] = None, linewidth: float = 2.,
                        quantile: tuple = (10, 25, 50, 75, 90), clim: bool = True,
                        dig_line: bool = True,
                        color: tuple = ('lightskyblue', 'blue', 'red')) -> axes.Axes:
    """
    Plot the quantile range plot
    Args:
        obs: observations, (n, ) - required
        ens: ensemble forecasts, (n, m) - optional if ens_quantile is provided
        ax: matplotlib axes object
        upper: upper bound of plot
        lower: lower bound of plot
        linewidth: line width of ensemble spread
        quantile: quantile percentiles to display (only used when computing from ens)
        ens_quantile: precomputed quantiles, (n_quantiles, n_samples) - alternative to ens
        clim: whether to show climatology shading
        dig_line: whether to show diagonal line
        color: tuple of colors for wide spread, narrow spread, and observations

    Returns:
        tuple: (ax, lower, upper) - the axes object and plot bounds

    """

    # Validate observations
    assert obs.ndim == 1, 'obs must be 1D array'

    # Validate inputs - either ens or ens_quantile must be provided
    if ens_quantile is not None:
        # Use precomputed quantiles
        assert ens_quantile.ndim == 2, 'ens_quantile must be 2D array (n_quantiles, n_samples)'
        assert ens_quantile.shape[1] == len(obs), 'ens_quantile and obs must have same number of samples'
        ens_quantile_b = ens_quantile.copy()
    elif ens is not None:
        # Compute quantiles from ensemble
        assert ens.ndim == 2, 'ens must be 2D array (n_samples, n_members)'
        assert len(ens) == len(obs), 'ens and obs must have same number of samples'
        # calculate the percentile of ensemble forecasts
        ens_quantile_b = np.nanpercentile(ens, axis = 1, q = quantile)
    else:
        raise ValueError('Either ens or ens_quantile must be provided')

    if ax is None:
        fig, ax = plt.subplots()

    n_samples = ens_quantile_b.shape[1]
    for yr_i in range(n_samples):
        ax.plot(
            [ens_quantile_b[2, yr_i], ens_quantile_b[2, yr_i]],
            [ens_quantile_b[0, yr_i], ens_quantile_b[4, yr_i]],
            '-',
            color = color[0],
            linewidth = linewidth,
            zorder = 0
        )
        ax.plot(
            [ens_quantile_b[2, yr_i], ens_quantile_b[2, yr_i]],
            [ens_quantile_b[1, yr_i], ens_quantile_b[3, yr_i]],
            '-',
            color = color[1],
            linewidth = linewidth * 1.2,
            zorder = 0
        )

    ax.scatter(
        ens_quantile_b[2, :],
        obs,
        color = color[2],
        marker = 'o',
        s = 2 * linewidth,
        zorder = 5
    )

    if clim:
        ax.axhspan(
            *np.nanpercentile(obs, q = [10, 90]),
            alpha = 0.8,
            color = "#D6D4D4",
            zorder = -1
        )

    if dig_line:
        if upper is None:
            upper_b = np.max([np.nanmax(ens_quantile_b), np.max(obs)])
        else:
            upper_b = upper
        if lower is None:
            lower_b = np.min([np.nanmin(ens_quantile_b), np.min(obs)])
        else:
            lower_b = lower
        ax.plot([lower_b, upper_b], [lower_b, upper_b], linestyle = '--', color = 'grey', linewidth = 1., zorder = 1)

    ax.tick_params(labelsize = fontsize)

    return ax


def add_text(ax: plt.Axes, data: Union[list, np.ndarray], text: list,
             sign: list = None, format_type = None,
             loc_left: float = 0.55, loc_bottom: float = 0.05,
             loc_margin: float = 0.1, fontsize = fontsize, **kwargs):
    """
    add text to plot
    Args:
        ax: plt.Axes
        data: metrics to display
        text: names of metrics
        sign_percent: whether to add sign of percent
        loc_left: left location
        loc_bottom: bottom location
        loc_margin: margin between two value

    Returns:

    """
    assert len(data) == len(text)

    if sign is None:
        sign = np.array([''] * len(data))
    else:
        assert len(sign) == len(data)

    sign_b = []

    for sn in sign:
        if sn is False:
            sign_b.append('')
        else:
            sign_b.append(sn)

    for i in range(len(data)):
        if format_type:
            ax.text(
                loc_left,
                loc_bottom + i * loc_margin,
                '{0}: {1:.1e}{2}'.format(text[i], data[i], sign_b[i]),
                **alignment,
                fontsize = fontsize,
                transform = ax.transAxes,
                **kwargs
            )
        else:
            ax.text(
                loc_left,
                loc_bottom + i * loc_margin,
                '{0}: {1:.2f}{2}'.format(text[i], data[i], sign_b[i]),
                **alignment,
                fontsize = fontsize,
                transform = ax.transAxes,
                **kwargs
            )

    return ax
