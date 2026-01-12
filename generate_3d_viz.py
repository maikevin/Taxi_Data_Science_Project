"""
Generate 3D Visualizations of NYC Yellow Taxi Data - December 2019
"""
import pandas as pd
import numpy as np
import geopandas as gpd
import plotly.graph_objects as go
import plotly.express as px
from scipy.interpolate import griddata

print("Loading data...")

# Load trip data
trips = pd.read_parquet('yellow_tripdata_2019-12.parquet')
print(f"Loaded {len(trips):,} trips")

# Load taxi zones
taxi_zones = pd.read_csv('taxi_zones_id.csv')

# Load shapefile for coordinates
zones_geo = gpd.read_file('taxi_zones/taxi_zones.shp')
zones_geo['centroid'] = zones_geo.geometry.centroid
zones_geo['longitude'] = zones_geo.centroid.x
zones_geo['latitude'] = zones_geo.centroid.y

# Merge coordinates with zone info
taxi_zones_coords = taxi_zones.merge(
    zones_geo[['LocationID', 'longitude', 'latitude']],
    on='LocationID',
    how='left'
)

# Count trips by pickup and dropoff location
print("Aggregating trip counts...")
pickup_counts = trips['PULocationID'].value_counts().reset_index()
pickup_counts.columns = ['LocationID', 'pickup_count']

dropoff_counts = trips['DOLocationID'].value_counts().reset_index()
dropoff_counts.columns = ['LocationID', 'dropoff_count']

# Merge all data
viz_data = taxi_zones_coords.merge(pickup_counts, on='LocationID', how='left')
viz_data = viz_data.merge(dropoff_counts, on='LocationID', how='left')
viz_data['pickup_count'] = viz_data['pickup_count'].fillna(0)
viz_data['dropoff_count'] = viz_data['dropoff_count'].fillna(0)
viz_data['total_trips'] = viz_data['pickup_count'] + viz_data['dropoff_count']

# Filter valid data
viz_data = viz_data[
    (viz_data['Borough'] != 'Unknown') &
    (viz_data['longitude'].notna()) &
    (viz_data['latitude'].notna())
]

# Normalize for visualization
max_trips = viz_data['total_trips'].max()
viz_data['height_normalized'] = viz_data['total_trips'] / max_trips * 100

# Borough colors
borough_colors = {
    'Manhattan': '#FF6B6B',
    'Brooklyn': '#4ECDC4',
    'Queens': '#45B7D1',
    'Bronx': '#96CEB4',
    'Staten Island': '#FFEAA7',
    'EWR': '#DDA0DD'
}

print("Creating 3D visualizations...")

# ============ VISUALIZATION 1: 3D Scatter ============
fig1 = go.Figure()

for borough in viz_data['Borough'].unique():
    borough_data = viz_data[viz_data['Borough'] == borough]

    fig1.add_trace(go.Scatter3d(
        x=borough_data['longitude'],
        y=borough_data['latitude'],
        z=borough_data['height_normalized'],
        mode='markers',
        marker=dict(
            size=borough_data['height_normalized'] / 5 + 3,
            color=borough_colors.get(borough, '#888888'),
            opacity=0.8,
        ),
        name=borough,
        text=borough_data.apply(
            lambda r: f"{r['Zone']}<br>Borough: {r['Borough']}<br>Pickups: {r['pickup_count']:,.0f}<br>Dropoffs: {r['dropoff_count']:,.0f}<br>Total: {r['total_trips']:,.0f}",
            axis=1
        ),
        hoverinfo='text'
    ))

fig1.update_layout(
    title=dict(
        text='<b>NYC Yellow Taxi Activity - December 2019</b><br><sup>6.9 Million Trips | Height = Trip Volume</sup>',
        x=0.5,
        font=dict(size=20)
    ),
    scene=dict(
        xaxis_title='Longitude',
        yaxis_title='Latitude',
        zaxis_title='Trip Volume (normalized)',
        camera=dict(eye=dict(x=1.5, y=1.5, z=1.2)),
        aspectmode='manual',
        aspectratio=dict(x=1, y=1, z=0.5)
    ),
    legend=dict(title='Borough', yanchor='top', y=0.99, xanchor='left', x=0.01),
    height=700,
    margin=dict(l=0, r=0, b=0, t=80)
)

fig1.write_html('3d_taxi_real_data.html')
print("Saved: 3d_taxi_real_data.html")

# ============ VISUALIZATION 2: 3D Columns (Top 50) ============
top_50 = viz_data.nlargest(50, 'total_trips').copy()

fig2 = go.Figure()

for _, row in top_50.iterrows():
    height = row['height_normalized']
    color = borough_colors.get(row['Borough'], '#888888')

    fig2.add_trace(go.Scatter3d(
        x=[row['longitude'], row['longitude']],
        y=[row['latitude'], row['latitude']],
        z=[0, height],
        mode='lines',
        line=dict(color=color, width=10),
        showlegend=False,
        hoverinfo='skip'
    ))

    fig2.add_trace(go.Scatter3d(
        x=[row['longitude']],
        y=[row['latitude']],
        z=[height],
        mode='markers',
        marker=dict(size=8, color=color),
        showlegend=False,
        text=f"<b>{row['Zone']}</b><br>{row['Borough']}<br>Total: {row['total_trips']:,.0f} trips",
        hoverinfo='text'
    ))

for borough, color in borough_colors.items():
    if borough in top_50['Borough'].values:
        fig2.add_trace(go.Scatter3d(
            x=[None], y=[None], z=[None],
            mode='markers',
            marker=dict(size=10, color=color),
            name=borough
        ))

fig2.update_layout(
    title=dict(
        text='<b>Top 50 Busiest NYC Taxi Zones - December 2019</b>',
        x=0.5,
        font=dict(size=18)
    ),
    scene=dict(
        xaxis_title='Longitude',
        yaxis_title='Latitude',
        zaxis_title='Trip Volume',
        camera=dict(eye=dict(x=1.8, y=1.8, z=1.0)),
        aspectmode='manual',
        aspectratio=dict(x=1.2, y=1, z=0.6)
    ),
    height=700,
    margin=dict(l=0, r=0, b=0, t=80)
)

fig2.write_html('3d_taxi_columns.html')
print("Saved: 3d_taxi_columns.html")

# ============ VISUALIZATION 3: 3D Surface ============
print("Generating surface interpolation (this may take a moment)...")
grid_resolution = 60
lon_range = np.linspace(viz_data['longitude'].min(), viz_data['longitude'].max(), grid_resolution)
lat_range = np.linspace(viz_data['latitude'].min(), viz_data['latitude'].max(), grid_resolution)
lon_grid, lat_grid = np.meshgrid(lon_range, lat_range)

points = viz_data[['longitude', 'latitude']].values
values = viz_data['total_trips'].values

trip_surface = griddata(points, values, (lon_grid, lat_grid), method='cubic', fill_value=0)
trip_surface = np.clip(trip_surface, 0, None)

fig3 = go.Figure(data=[go.Surface(
    x=lon_grid,
    y=lat_grid,
    z=trip_surface,
    colorscale='Turbo',
    colorbar=dict(title='Trip Volume'),
    hovertemplate='Lon: %{x:.4f}<br>Lat: %{y:.4f}<br>Trips: %{z:,.0f}<extra></extra>'
)])

fig3.update_layout(
    title=dict(
        text='<b>NYC Taxi Density Terrain - December 2019</b><br><sup>6.9 Million Trips Interpolated</sup>',
        x=0.5,
        font=dict(size=18)
    ),
    scene=dict(
        xaxis_title='Longitude',
        yaxis_title='Latitude',
        zaxis_title='Trip Density',
        camera=dict(eye=dict(x=1.5, y=1.5, z=1.0)),
        aspectmode='manual',
        aspectratio=dict(x=1.2, y=1, z=0.4)
    ),
    height=700,
    margin=dict(l=0, r=0, b=0, t=80)
)

fig3.write_html('3d_taxi_surface.html')
print("Saved: 3d_taxi_surface.html")

# ============ Print Top Locations ============
print("\n" + "="*60)
print("TOP 20 BUSIEST TAXI ZONES - DECEMBER 2019")
print("="*60)
top_20 = viz_data.nlargest(20, 'total_trips')[['Zone', 'Borough', 'pickup_count', 'dropoff_count', 'total_trips']]
for i, (_, row) in enumerate(top_20.iterrows(), 1):
    zone_name = row['Zone'][:35]
    print(f"{i:2}. {zone_name:<35} ({row['Borough']:<12}) - {row['total_trips']:>10,.0f} trips")

print("\n" + "="*60)
print("BOROUGH SUMMARY")
print("="*60)
borough_summary = viz_data.groupby('Borough')['total_trips'].sum().sort_values(ascending=False)
for borough, total in borough_summary.items():
    pct = total / viz_data['total_trips'].sum() * 100
    print(f"{borough:<15} {total:>12,.0f} trips ({pct:>5.1f}%)")

print("\n" + "="*60)
print("Done! Open these files in your browser:")
print("  - 3d_taxi_real_data.html  (All zones scatter plot)")
print("  - 3d_taxi_columns.html    (Top 50 column chart)")
print("  - 3d_taxi_surface.html    (Terrain/heatmap surface)")
print("="*60)
