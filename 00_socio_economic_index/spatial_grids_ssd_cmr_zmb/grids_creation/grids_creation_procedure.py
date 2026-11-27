

#%%
import math

import geopandas as gpd
import numpy as np
import matplotlib.pyplot as plt
from shapely.geometry import Polygon

def km_to_degrees_simple(kilometers, latitude):
    """
    Converts kilometers to degrees of latitude and longitude using simple approximations.

    Args:
        kilometers (float): The distance in kilometers.
        latitude (float): The latitude in decimal degrees (N is positive, S is negative).

    Returns:
        tuple: A tuple containing (degrees_latitude, degrees_longitude).
    """
    # Approximate length of 1 degree of latitude in km (constant)
    km_per_degree_latitude = 111.320

    # Length of 1 degree of longitude varies with latitude
    km_per_degree_longitude = 111.320 * math.cos(math.radians(latitude))

    # Calculate degrees for latitude and longitude
    degrees_latitude = kilometers / km_per_degree_latitude
    degrees_longitude = kilometers / km_per_degree_longitude

    return degrees_latitude, degrees_longitude

# Example usage:
distance_km = 6.72  # kilometers
current_latitude = 0  # Example latitude for country xx

lat_deg, lon_deg = km_to_degrees_simple(distance_km, current_latitude)
print(f"For {distance_km} km at {current_latitude}° latitude:")
print(f"Latitude change: {lat_deg:.10f} degrees")
print(f"Longitude change: {lon_deg:.10f} degrees")

# %%
# For 6.72 km at 15° latitude:
# Latitude change: 0.0603665110 degrees //In GIS, "Horizontal" refers to the Y-axis/Latitude/Vertical change is the same regardless of latitude, as it is based on the constant length of a degree of latitude.
# Longitude change: 0.0624960109 degrees // In GIS, "Horizontal" usually refers to the X-axis/Longitude
# Horizontal Overlay	0.000000	No overlap; cells touch edge-to-edge.
# Vertical Overlay	0.000000	No overlap.

# For 6.72 km at 0° latitude:
# Latitude change: 0.0603665110 degrees //In GIS, "Horizontal" refers to the Y-axis/Latitude/Vertical change is the same regardless of latitude, as it is based on the constant length of a degree of latitude.
# Longitude change: 0.0603665110 degrees // In GIS, "Horizontal" usually refers to the X-axis/Longitude

#
#To avoid calculating degree conversions manually and ensure your squares are perfectly equal in area, 
# Reproject your project: Set your QGIS project CRS to EPSG:32735 (UTM Zone 35S - which covers much of Zambia).
# Run Create Grid: Now, the units in the "Create Grid" menu will change from degrees to meters.Enter 6720: 
# Simply type 6720 in both the Horizontal and Vertical spacing boxes.Result: 
# QGIS handles the curvature of the earth for you, and you get a perfect 6.72 km grid.


#or you can use the following code to create a grid in UTM coordinates and then reproject it back to WGS84 for use in QGIS:
# %%

def create_utm_grid(input_path, output_path, spacing_km=6.72):
    # 1. Load the study area- shapefile or geopackage
    area = gpd.read_file(input_path)
    area_utm = area.to_crs(epsg=32735)
    
    # 2. Get bounds and spacing
    minx, miny, maxx, maxy = area_utm.total_bounds
    spacing = spacing_km * 1000 # convert km to meters
    
    # 3. Generate the grid cordinates
    x_coords = np.arange(minx, maxx, spacing)
    y_coords = np.arange(miny, maxy, spacing)
    grid_cells = [Polygon([(x, y), (x + spacing, y), (x + spacing, y + spacing), (x, y + spacing)]) 
                  for x in x_coords for y in y_coords]
    
    grid = gpd.GeoDataFrame({'geometry': grid_cells}, crs="EPSG:32735")
    
    # 4. Intersect and Save
    grid = gpd.overlay(grid, area_utm, how='intersection')
    grid.to_file(output_path)
    
    # Return both so we can plot them
    return area_utm, grid

# Execution
input_path = "ZMB\gadm41_ZMB.gpkg"
output_path = "zambia_672_grid1.gpkg"

area_utm, grid = create_utm_grid(input_path, output_path)

# 5. Plotting the Overlay
fig, ax = plt.subplots(figsize=(10, 10))

# Plot the base map
area_utm.plot(ax=ax, color='lightgray', edgecolor='white')

# Plot the grid on the same axis (ax=ax)
grid.plot(ax=ax, facecolor='none', edgecolor='red', linewidth=0.5)

plt.title("Zambia 6.72km Grid Overlay")
plt.show()
# %%
