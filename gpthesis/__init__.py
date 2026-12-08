"""
Gaussian-process regression for spatial interpolation of station temperatures.

Modules
-------
gp          1-D GP regression (Rasmussen & Williams, Algorithm 2.1) and synthetic sine-wave tasks
gp_spatial  GP models on station networks (east, north, elevation) and non-GP baselines
ghcn_io     reader for the GHCN-Monthly v4 fixed-width files
ghcn_tasks  construction of interpolation tasks (region + month) from GHCN-M v4
paths       configurable input / output locations
plotting    shared Matplotlib style
"""
