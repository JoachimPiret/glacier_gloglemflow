import xarray as xr
import numpy as np
import tensorflow as tf 
import sys
sys.path.append('/home/icemaker/igm/igm/inputs')
import include_icemask

def crop_data(ds, buffer_cells,rgi_id):
    rgi_ids = np.unique(ds.rgi_id)
    target_id = int(rgi_id[-5:])
    
    if target_id not in rgi_ids:
        raise ValueError(
            f"{target_id} not found in ds.rgi_id values"
    )
    mask =  ds.mask.where(ds.rgi_id == int(rgi_id[-5:])).fillna(0)
    thk = ds.thk.where(ds.rgi_id == int(rgi_id[-5:])).fillna(0)
    usurf = ds.usurf#.where(ds.rgi_id == int(rgi_id[-5:])).fillna(0)
    valid = mask == 1

    if not bool(valid.any()):
       print(f"{rgi_id} : Mask contains no 1 values.")
    else:
        yy, xx = np.where(valid.values)
        
        y0 = max(yy.min() - buffer_cells, 0)
        y1 = min(yy.max() + buffer_cells + 1, mask.sizes["y"])
        
        x0 = max(xx.min() - buffer_cells, 0)
        x1 = min(xx.max() + buffer_cells + 1, mask.sizes["x"])
        
        new_mask = mask.isel(y=slice(y0, y1), x=slice(x0, x1))
        new_thk = thk.isel(y=slice(y0, y1), x=slice(x0, x1))
        new_usurf = usurf.isel(y=slice(y0, y1), x=slice(x0, x1))
        
        cropped_ds = xr.Dataset({'icemask':new_mask,'icemaskobs':new_mask,'thk':new_thk,'usurf':new_usurf,'usurfobs':new_usurf.copy()})
        return cropped_ds
    
def run(cfg, state):

    if cfg.inputs.mylocal.type == "netcdf":
        filepath = state.original_cwd.joinpath(cfg.core.folder_data, cfg.inputs.mylocal.filename)
        with xr.open_dataset(
            filepath
        ) as f:
            ds = f.load()

        if "time" in ds.dims:
            if hasattr(state,'logger'):
                state.logger.info(
                    f"Time dimension found. Selecting the first time step at {cfg.processes.time.start}"
                )
            ds = ds.sel(time=ds.time[ds.time==cfg.processes.time.start])
    elif cfg.inputs.mylocal.type == "tif":
        import rioxarray
        from pathlib import Path
 
        # Base folder where the .tif files are stored
        data_folder = Path(state.original_cwd.joinpath(cfg.core.folder_data))

        # Find all .tif files in the folder
        tif_files = list(data_folder.glob("*.tif"))

        # Create dataset by reading each .tif and naming the variable after the file stem
        ds = xr.Dataset({
            tif.stem: rioxarray.open_rasterio(tif).squeeze("band")
            for tif in tif_files
        })

    else:
        raise ValueError(f"Unknown type {cfg.inputs.mylocal.type}")
    
        
    ds = crop_data(ds, 25,cfg.inputs.mylocal.rgiid)
    ds = ds.sortby(['x', 'y']) # Sort by x and y to ensure that the data is in the correct order
 
    ds = xr.where(ds > 1.0e+35, np.nan, ds)

    crop = np.any(list(dict(cfg.inputs.mylocal.crop).values()))
    if crop:
        if hasattr(state,'logger'):
            state.logger.info("Cropping dataset")
        ds = ds.sel(
            x=slice(cfg.inputs.mylocal.crop.xmin, cfg.inputs.mylocal.crop.xmax),
            y=slice(cfg.inputs.mylocal.crop.ymin, cfg.inputs.mylocal.crop.ymax),
        )

    if cfg.inputs.mylocal.coarsening.ratio > 1:
        if hasattr(state,'logger'):
            state.logger.info("Coarsening dataset")
        ds = ds.coarsen(
            x=cfg.inputs.mylocal.coarsening.ratio,
            y=cfg.inputs.mylocal.coarsening.ratio,
            boundary=cfg.inputs.mylocal.coarsening.boundary,
        ).mean()

    # Interpolating needed?
    # ds_test = ds.interp(x=2, method="linear")

    # Example on how to convert units with xarray! 'data' is an xarray dataset...
    # x = data.Geopotential_height_isobaric.metpy.x.metpy.convert_units('meter').values
 
    ds = complete_data(ds)

    for variable, array in ds.data_vars.items():
        if (array.ndim>0)|(variable in ["dx", "dy"]):
            setattr(state, variable, tf.Variable(np.squeeze(array).astype("float32")))

    for coord, array in ds.coords.items():
        setattr(
            state, coord, tf.constant(array.astype("float32"))
        ) 

    # This is to be used to forward meta data to the output
    state.ds_meta_only = xr.Dataset(attrs=ds.attrs)  

    # dt = xr.DataTree(name="root", dataset=ds)

    if cfg.inputs.mylocal.icemask.include:
        include_icemask(state, mask_shapefile=cfg.inputs.mylocal.icemask.shapefile, 
                               mask_invert=cfg.inputs.mylocal.icemask.invert)


def complete_data(ds: xr.Dataset) -> xr.Dataset:

    # ? Are units automatically included in some of these or not? I think no...
    X, Y = np.meshgrid(ds.x, ds.y)
 
    ds["dx"] = abs(ds.x.data[1] - ds.x.data[0])
    ds["dy"] = abs(ds.y.data[1] - ds.y.data[0])
    ds["X"] = xr.DataArray(X, dims=["y", "x"])
    ds["Y"] = xr.DataArray(Y, dims=["y", "x"])
    ds["dX"] = xr.DataArray(np.ones_like(X) * ds.dx.values, dims=["y", "x"])
    ds["dY"] = xr.DataArray(np.ones_like(Y) * ds.dy.values, dims=["y", "x"])

    if "thk" not in ds.data_vars:
        ds["thk"] = xr.DataArray(np.zeros_like(X), dims=["y", "x"])

    topg_exists = "topg" in ds.data_vars
    usurf_exists = "usurf" in ds.data_vars
    if not topg_exists and not usurf_exists:
        raise ValueError("Either 'topg' or 'usurf' must be present in the dataset.")

    if "topg" not in ds.data_vars:
        # ? Should we only add pixels that do not have a nan value?
        ds["topg"] = ds["usurf"] - ds["thk"]
    elif "usurf" not in ds.data_vars:
        ds["usurf"] = ds["topg"] + ds["thk"]

    return ds
