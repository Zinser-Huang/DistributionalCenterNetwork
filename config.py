#!/usr/bin/env python
# -*-coding:utf-8 -*-

from pathlib import Path

# GCM configuration - only NCEP-CFSv2 is used in D scripts
GCMs = ['NCEP-CFSv2',]

# Version identifier
version = 'dev_precip_v03'

# Base experimental path
experimental_path = Path(r'\data')

# Create data and figure directories directly (no circular dependency with utils)
DIR_data = Path(r'.\data')
DIR_fig = Path(r'.\figures')

# Model names
models = ['Raw', 'LS', 'QM', 'DCNet']

# Visualization settings
fontsize = 10

# Month names mapping (1-indexed)
mth_names = {
    1: 'Jan',
    2: 'Feb',
    3: 'Mar',
    4: 'Apr',
    5: 'May',
    6: 'Jun',
    7: 'Jul',
    8: 'Aug',
    9: 'Sep',
    10: 'Oct',
    11: 'Nov',
    12: 'Dec'
}

# Subplot IDs without brackets
subplot_ids_no_bracket = [f'{chr(97+i)}' for i in range(26)]

# Text alignment
alignment = {
    'horizontalalignment': 'left',
    'verticalalignment': 'bottom',
}
