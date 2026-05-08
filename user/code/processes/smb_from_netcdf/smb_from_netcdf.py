#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import tensorflow as tf 
from igm.utils.math.interp1d_tf import interp1d_tf 
import xarray as xr
import pandas as pd

def initialize(cfg, state):        
        state.tlast_mb = tf.Variable(-1.0e5000)
def update(cfg, state):

    # update smb each X years 
    if (state.t - state.tlast_mb) >= cfg.processes.smb_from_netcdf.update_freq:
        year = int(state.t.numpy())

        scenario = cfg.processes.smb_from_netcdf.scenario
        
        state.smb = getattr(
            state,
            f"smb_{scenario}"
        ).sel(time=year)
        
      
        # state.smb =  tf.ones_like(state.thk) * state.smbobs#*state.icemask
        # if an icemask exists, then force negative smb aside to prevent leaks
        if hasattr(state, "icemask"):
            state.smb = tf.where(
                (state.smb < 0) | (state.icemask > 0.5), state.smb, -10
            )

        state.tlast_mb.assign(state.t)
        

def finalize(cfg, state):
    pass

