from bokeh.models.annotations import legends
from bokeh.models.annotations import legends
import xarray as xr
import rioxarray
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import numpy as np
import os
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# Create figs directory if it doesn't exist
os.makedirs("figs", exist_ok=True)

def reclassify_to_three_categories(da):
    """
    Reclassifies the AAFC LULC dataset into 3 categories:
    0 = Natural Area
    1 = Agriculture
    2 = Developed Area
    """
    print("Reclassifying data...")
    out = xr.full_like(da, -1, dtype="int8")
    
    # 1. Natural Area
    natural_codes = [31, 41, 43, 47, 49, 62, 63, 64, 65, 66, 67, 68, 69, 
                     71, 72, 73, 74, 75, 76, 77, 78, 79, 42, 44, 48]
    out = xr.where(da.isin(natural_codes), 0, out)
    
    # 2. Agriculture
    ag_codes = [51, 52, 55, 56, 61]
    out = xr.where(da.isin(ag_codes), 1, out)
    
    # 3. Developed Area
    urban_codes = [21, 22, 24, 25, 28, 29, 81, 82, 84, 88, 89, 83, 85, 86, 87]
    out = xr.where(da.isin(urban_codes), 2, out)
    
    if hasattr(da.rio, 'nodata') and da.rio.nodata is not None:
        out = xr.where(da == da.rio.nodata, -1, out)
        
    return out

def plot_publication_map():
    tiff_path = '/Volumes/Expansion/AGR_data/data/proc/inputs/categorical/aafc_lulc_2020.tif'
    out_fig_path = './figs/aafc_lulc_2020_publication_map_with_borders.png'
    
    print(f"Loading {tiff_path}...")
    ds = rioxarray.open_rasterio(tiff_path)
    
    decimation_factor = 20
    print(f"Decimating by a factor of {decimation_factor}...")
    da = ds.isel(x=slice(0, None, decimation_factor), y=slice(0, None, decimation_factor)).squeeze()
    
    da_reclassed = reclassify_to_three_categories(da)
    
    print("Preparing publication-ready figure with Cartopy borders...")
    
    # Define the CRS based on the dataset's metadata (Albers Equal Area)
    crs = ccrs.AlbersEqualArea(
        central_longitude=-96.0, 
        central_latitude=40.0, 
        false_easting=0.0, 
        false_northing=0.0, 
        standard_parallels=(44.75, 55.75), 
        globe=ccrs.Globe(datum='WGS84')
    )
    
    fig, ax = plt.subplots(figsize=(16, 10), dpi=300, subplot_kw={'projection': crs})
    fig.patch.set_facecolor('white')
    
    # Adjusted Colors!
    # Natural Area (0): White/Light grey (#F2F2F2)
    # Agriculture (1): Goldenrod/Yellow (#E9C46A)
    # Developed Area (2): Strong Red (#D90000)
    colors = ['#F2F2F2', '#E9C46A', '#D90000']
    cmap = ListedColormap(colors)
    plot_data = np.ma.masked_where(da_reclassed.values == -1, da_reclassed.values)
    
    # Calculate extent [left, right, bottom, top]
    left, bottom, right, top = da.rio.bounds()
    extent = [left, right, bottom, top]
    
    # Plot using imshow. Set zorder=1 to ensure it is behind borders
    img = ax.imshow(plot_data, cmap=cmap, interpolation='none', extent=extent, transform=crs, origin='upper', zorder=1)
    
    # Add Borders and Coastlines
    print("Adding borders and coastlines on top...")
    # Add international borders and coastlines with high zorder
    ax.add_feature(cfeature.BORDERS, linewidth=1.5, edgecolor='black', zorder=10)
    ax.add_feature(cfeature.COASTLINE, linewidth=1.5, edgecolor='black', zorder=10)
    
    # Add Provinces/States with high zorder and darker dashed lines
    states_provinces = cfeature.NaturalEarthFeature(
        category='cultural',
        name='admin_1_states_provinces_lines',
        scale='50m',
        facecolor='none')
    ax.add_feature(states_provinces, edgecolor='#333333', linewidth=1.2, linestyle='--', zorder=10)
    
    # Set extent to exactly match our raster
    ax.set_extent(extent, crs=crs)
    ax.axis('off')
    
    # Add title and legend
    ax.set_title("Canada Land Use and Land Cover (2020)", fontsize=22, fontweight='bold', fontfamily='serif', pad=20)
    
    patches = [
        mpatches.Patch(color=colors[0], label='Natural Area (Forests, Wetlands, Water)', edgecolor='lightgrey'),
        mpatches.Patch(color=colors[1], label='Agricultural Land'),
        mpatches.Patch(color=colors[2], label='Developed / Urban Area')
    ]
    # legend = ax.legend(handles=patches, loc='lower left', frameon=True, fontsize=14, title="Land Cover Category", title_fontsize=16, framealpha=1)
    # # legend.get_frame().set_alpha(1.0)
    # legend.get_frame().set_facecolor('white')
    # legend.get_frame().set_edgecolor('gray')

    legend = ax.legend(
    handles=patches,
    loc='lower left',
    fontsize=14,
    title="Land Cover Category",
    title_fontsize=16,
    frameon=True,
    framealpha=1
)

    legend.get_frame().set_facecolor('white')
    legend.get_frame().set_edgecolor('gray')

    # Make absolutely opaque
    legend.get_frame().set_alpha(1)
    legend.set_zorder(1000)


    
    
    plt.tight_layout()
    print(f"Saving to {out_fig_path}...")
    plt.savefig(out_fig_path, bbox_inches='tight', dpi=300, facecolor=fig.get_facecolor())

    plt.close()
    print("Done!")

if __name__ == '__main__':
    plot_publication_map()
