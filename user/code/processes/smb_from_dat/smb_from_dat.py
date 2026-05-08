#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import tensorflow as tf 
from igm.utils.math.interp1d_tf import interp1d_tf 
import xarray as xr
import pandas as pd

def initialize(cfg, state):
    if cfg.processes.smb_from_dat.dat_path is not None and cfg.inputs.mylocal.rgiid is not None :
        path_df = (
            cfg.processes.smb_from_dat.dat_path
            + cfg.inputs.mylocal.rgiid[-5:]
            + '.dat'
        )
        df = pd.read_csv(path_df,sep='\s+', header = 0)
        df = df.set_index('Elev')
        df = df.replace(-99, np.nan)
        
        state.smb_df = df
        
        state.tlast_mb = tf.Variable(-1.0e5000)
    else:
        print('path to dat file or rgi_id is missing')
def update(cfg, state):

    # update smb each X years 
    if (state.t - state.tlast_mb) >= cfg.processes.smb_from_dat.update_freq:
        year = int(state.t.numpy())
        smb_year = state.smb_df[str(year)].copy()
        nanmask = tf.where(state.icemask>0, state.icemask, tf.constant(float('nan'), dtype=state.icemask.dtype))
        #New df to store processed values
        smb_year_low = extend_smb_elevation_low(smb_year, state.usurfobs)
        smb_year_all =  extend_smb_elevation_up(smb_year_low)
        smb_2D = map_smb_to_usurf(smb_year_all,state.usurf*nanmask)
        state.smb =smb_2D
        # state.smb =  tf.ones_like(state.thk) * state.smbobs#*state.icemask
        # if an icemask exists, then force negative smb aside to prevent leaks
        if hasattr(state, "icemask"):
            state.smb = tf.where(
                (state.smb < 0) | (state.icemask > 0.5), state.smb, -10
            )

        state.tlast_mb.assign(state.t)
        

def finalize(cfg, state):
    pass

def extend_smb_elevation_low(df_data, usurf):
    """
    Parameters
    ----------
    df_data : pandas.Dataframe (here input from glogem)
        Index = elevation band centers (1715, 1725, ...)
        Values = SMB
    usurf : tf.Tensor
        Glacier surface elevation (already masked if needed)
    Returns
    -------
    final_df : pandas.Dataframe
        Elev and SMB linearly extrapolated downward
    """
    
    # 0. Create dataframe extending between min and max of the upper surface topography (usurf)
    final_df = pd.DataFrame()
    glacier_min = float(tf.reduce_min(usurf)) ; glacier_max = float( tf.reduce_max(usurf))
    elev = np.arange(np.floor(glacier_min/10)*10+5,np.floor(glacier_max/10)*10+5+1,10)
    final_df = pd.DataFrame(index=elev);final_df.index.name = "Elev"; final_df["SMB"] = np.nan
    # 1. Find the well defined bound of the input dataframe
    lowest_valid_elev = df_data.replace(-99, np.nan).first_valid_index()
    
    # 2. Complete the new df with the valid values of the input dataframe
    s = df_data.replace(-99, np.nan).dropna()
    final_df.loc[s.index,"SMB"] = s.values
    # print(s)
    # 3. NaN values in the lower part of the elevation range are computed as a linear extrapolation of the lowest defined 100m
    upper_limit = lowest_valid_elev + 100
    window = s.loc[lowest_valid_elev:upper_limit].dropna()
    # print(window)
    z = window.index.values
    smb = window.values
    
    a, b = np.polyfit(z, smb, 1)
    
    mask_low = final_df.index < lowest_valid_elev
    
    final_df.loc[mask_low,"SMB"] = (
        s.loc[lowest_valid_elev]
        + a * (final_df.index[mask_low] - lowest_valid_elev)
    )
    
    return final_df

 
def extend_smb_elevation_up(df):
    """
    Parameters
    ----------
    df_data : pandas.Dataframe
        Index = elevation band centers (1715, 1725, ...) covering the elevation range of usurf
        Values = SMB already linearly extrapolated downward
    Returns
    -------
    final_df : pandas.Dataframe
        Elev and SMB linearly extrapolated downward and upward
    """
    final_df = df.copy()
    # 1. Find the well defined bound of the input dataframe
    highest_valid_elev = df.replace(-99, np.nan).last_valid_index()
    # 2. Complete the new df with the valid values of the input dataframe
    smb_series = final_df["SMB"].replace(-99, np.nan).dropna()
    
    # 3. NaN values in the upper part of the elevation range are computed as a linear extrapolation of the highest defined 50m
    lower_limit = highest_valid_elev -50
    window = smb_series.loc[lower_limit:highest_valid_elev].dropna()
    
    z = window.index.values
    smb = window.values
    
    a, b = np.polyfit(z, smb, 1)
    
    mask_up = final_df.index >highest_valid_elev
    final_df.loc[mask_up, "SMB"] = (
       smb_series.loc[highest_valid_elev]
       + a * (final_df.index[mask_up] - highest_valid_elev)
   )

    # optionnel : remettre Elev comme colonne
    final_df = final_df.reset_index()
    final_df.columns = ['Elev', 'SMB']
    
    return final_df


def map_smb_to_usurf(df_extended, usurf):
   """
   Parameters
   ----------
   df_extended : pandas.Series
       Index = elevation band centers (1715, 1725, ...)
       Values = SMB
   usurf : tf.Tensor
       Glacier surface elevation (already masked if needed)

   Returns
   -------
   tf.Tensor
       SMB map with same shape as usurf
       NaNs replaced by 0
   """
   # Convert SMB profile to tensors
   elev_centers = tf.constant(df_extended['Elev'].values, dtype=usurf.dtype)
   smb_values   = tf.constant(df_extended['SMB'].values, dtype=usurf.dtype)

   # Compute band centers
   band_centers = tf.floor(usurf / 10.0) * 10.0 + 5.0

   # Find nearest index in elevation bands
   # Since bands are regular 10m spacing, we compute index directly
   min_elev = elev_centers[0]

   band_index = tf.cast((band_centers - min_elev) / 10.0, tf.int32)

   # Create mask for valid indices
   valid_mask = tf.logical_and(
       band_index >= 0,
       band_index < tf.shape(smb_values)[0]
   )

   # Clip indices to prevent crash
   band_index_safe = tf.clip_by_value(
       band_index,
       0,
       tf.shape(smb_values)[0] - 1
   )

   # Gather SMB values
   smb_map = tf.gather(smb_values, band_index_safe)

   # Mask out-of-range values
   smb_map = tf.where(valid_mask, smb_map, tf.zeros_like(smb_map))

   # Replace possible NaNs by 0
   smb_map = tf.where(tf.math.is_nan(smb_map),
                      tf.zeros_like(smb_map),
                      smb_map)

   return smb_map