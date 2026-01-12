"""
Generate Map-Based Visualizations of NYC Yellow Taxi Data
With density colors, filters, and real map backgrounds
"""
import pandas as pd
import numpy as np
import geopandas as gpd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import json

print("="*60)
print("NYC TAXI MAP VISUALIZATIONS")
print("="*60)

# ============ LOAD DATA ============
print("\n[1/6] Loading data...")

trips = pd.read_parquet('yellow_tripdata_2019-12.parquet')
print(f"  Loaded {len(trips):,} trips")

taxi_zones = pd.read_csv('taxi_zones_id.csv')
zones_geo = gpd.read_file('taxi_zones/taxi_zones.shp')

# Calculate centroids
zones_geo['centroid'] = zones_geo.geometry.centroid
zones_geo['longitude'] = zones_geo.centroid.x
zones_geo['latitude'] = zones_geo.centroid.y

# Convert to WGS84 (lat/lon) if needed
if zones_geo.crs and zones_geo.crs.to_epsg() != 4326:
    zones_geo = zones_geo.to_crs(epsg=4326)
    zones_geo['centroid'] = zones_geo.geometry.centroid
    zones_geo['longitude'] = zones_geo.centroid.x
    zones_geo['latitude'] = zones_geo.centroid.y

# ============ AGGREGATE DATA ============
print("[2/6] Aggregating trip counts...")

pickup_counts = trips['PULocationID'].value_counts().reset_index()
pickup_counts.columns = ['LocationID', 'pickup_count']

dropoff_counts = trips['DOLocationID'].value_counts().reset_index()
dropoff_counts.columns = ['LocationID', 'dropoff_count']

# Merge with zone data
viz_data = zones_geo.merge(taxi_zones[['LocationID', 'Borough', 'Zone', 'service_zone']], on='LocationID', how='left')
viz_data = viz_data.merge(pickup_counts, on='LocationID', how='left')
viz_data = viz_data.merge(dropoff_counts, on='LocationID', how='left')

viz_data['pickup_count'] = viz_data['pickup_count'].fillna(0)
viz_data['dropoff_count'] = viz_data['dropoff_count'].fillna(0)
viz_data['total_trips'] = viz_data['pickup_count'] + viz_data['dropoff_count']

# Filter out unknown
viz_data = viz_data[viz_data['Borough'] != 'Unknown'].copy()

# Create density categories
viz_data['log_trips'] = np.log10(viz_data['total_trips'] + 1)
max_trips = viz_data['total_trips'].max()
viz_data['density_pct'] = (viz_data['total_trips'] / max_trips * 100).round(1)

# Create GeoJSON for choropleth
print("[3/6] Preparing map data...")
# Drop non-serializable columns before converting to GeoJSON
viz_data_for_json = viz_data.drop(columns=['centroid'], errors='ignore')
geojson_data = json.loads(viz_data_for_json.to_json())

# ============ VISUALIZATION 1: CHOROPLETH MAP (Flat Density) ============
print("[4/6] Creating flat density choropleth map...")

fig1 = px.choropleth_mapbox(
    viz_data,
    geojson=geojson_data,
    locations=viz_data.index,
    color='total_trips',
    color_continuous_scale='YlOrRd',
    range_color=[0, viz_data['total_trips'].quantile(0.95)],  # Cap at 95th percentile for better color distribution
    mapbox_style='carto-positron',
    zoom=9.5,
    center={'lat': 40.7128, 'lon': -73.95},
    opacity=0.7,
    hover_name='Zone',
    hover_data={
        'Borough': True,
        'pickup_count': ':,.0f',
        'dropoff_count': ':,.0f',
        'total_trips': ':,.0f',
        'density_pct': ':.1f'
    },
    labels={
        'total_trips': 'Total Trips',
        'pickup_count': 'Pickups',
        'dropoff_count': 'Dropoffs',
        'density_pct': 'Density %'
    }
)

fig1.update_layout(
    title=dict(
        text='<b>NYC Taxi Density Map - December 2019</b><br><sup>Color intensity = Trip volume | Hover for details</sup>',
        x=0.5,
        font=dict(size=18)
    ),
    height=700,
    margin=dict(l=0, r=0, t=80, b=0),
    coloraxis_colorbar=dict(
        title='Trips',
        tickformat=',d'
    )
)

fig1.write_html('map_density_choropleth.html')
print("  Saved: map_density_choropleth.html")

# ============ VISUALIZATION 2: HEATMAP STYLE WITH POINTS ============
print("[5/6] Creating heatmap point map with filters...")

# Create the base figure with dropdown filters
fig2 = go.Figure()

# Define density thresholds for filtering
thresholds = [
    ('All Zones', 0),
    ('> 10,000 trips', 10000),
    ('> 50,000 trips', 50000),
    ('> 100,000 trips', 100000),
    ('> 200,000 trips', 200000),
    ('> 300,000 trips', 300000),
]

# Add a trace for each threshold
for label, threshold in thresholds:
    filtered = viz_data[viz_data['total_trips'] > threshold].copy()

    fig2.add_trace(go.Scattermapbox(
        lat=filtered['latitude'],
        lon=filtered['longitude'],
        mode='markers',
        marker=dict(
            size=filtered['total_trips'] / filtered['total_trips'].max() * 40 + 8,
            color=filtered['total_trips'],
            colorscale='Turbo',
            cmin=0,
            cmax=viz_data['total_trips'].quantile(0.95),
            opacity=0.8,
            colorbar=dict(title='Trips', tickformat=',d') if threshold == 0 else None,
            showscale=(threshold == 0)
        ),
        text=filtered.apply(
            lambda r: f"<b>{r['Zone']}</b><br>{r['Borough']}<br>Pickups: {r['pickup_count']:,.0f}<br>Dropoffs: {r['dropoff_count']:,.0f}<br>Total: {r['total_trips']:,.0f}",
            axis=1
        ),
        hoverinfo='text',
        name=label,
        visible=(threshold == 0)  # Only first trace visible by default
    ))

# Create dropdown buttons
buttons = []
for i, (label, _) in enumerate(thresholds):
    visibility = [j == i for j in range(len(thresholds))]
    buttons.append(dict(
        label=label,
        method='update',
        args=[{'visible': visibility}]
    ))

fig2.update_layout(
    title=dict(
        text='<b>NYC Taxi Hotspots - Interactive Filter</b><br><sup>Use dropdown to filter by trip volume</sup>',
        x=0.5,
        font=dict(size=18)
    ),
    mapbox=dict(
        style='carto-darkmatter',
        center=dict(lat=40.7128, lon=-73.95),
        zoom=10
    ),
    updatemenus=[
        dict(
            active=0,
            buttons=buttons,
            direction='down',
            showactive=True,
            x=0.01,
            xanchor='left',
            y=0.99,
            yanchor='top',
            bgcolor='rgba(255,255,255,0.8)',
            font=dict(size=12)
        )
    ],
    height=700,
    margin=dict(l=0, r=0, t=80, b=0)
)

fig2.write_html('map_heatmap_filtered.html')
print("  Saved: map_heatmap_filtered.html")

# ============ VISUALIZATION 3: 3D BARS ON MAP ============
print("[6/6] Creating 3D columns on map...")

# Get top 100 zones for cleaner 3D view
top_zones = viz_data.nlargest(100, 'total_trips').copy()
max_height = top_zones['total_trips'].max()

# Borough colors
borough_colors = {
    'Manhattan': '#FF6B6B',
    'Brooklyn': '#4ECDC4',
    'Queens': '#45B7D1',
    'Bronx': '#96CEB4',
    'Staten Island': '#FFEAA7',
    'EWR': '#DDA0DD'
}

fig3 = go.Figure()

# Add columns for each zone
for _, row in top_zones.iterrows():
    height = row['total_trips'] / max_height * 0.15  # Scale height for map
    color = borough_colors.get(row['Borough'], '#888888')

    # Create a vertical line from ground to height
    fig3.add_trace(go.Scattermapbox(
        lat=[row['latitude']],
        lon=[row['longitude']],
        mode='markers',
        marker=dict(
            size=row['total_trips'] / max_height * 50 + 5,
            color=color,
            opacity=0.85
        ),
        text=f"<b>{row['Zone']}</b><br>{row['Borough']}<br>Total: {row['total_trips']:,.0f} trips",
        hoverinfo='text',
        showlegend=False
    ))

# Add legend entries
for borough, color in borough_colors.items():
    if borough in top_zones['Borough'].values:
        fig3.add_trace(go.Scattermapbox(
            lat=[None],
            lon=[None],
            mode='markers',
            marker=dict(size=15, color=color),
            name=borough
        ))

fig3.update_layout(
    title=dict(
        text='<b>Top 100 Busiest Taxi Zones on Map</b><br><sup>Bubble size = Trip volume</sup>',
        x=0.5,
        font=dict(size=18)
    ),
    mapbox=dict(
        style='carto-positron',
        center=dict(lat=40.7580, lon=-73.95),
        zoom=11
    ),
    legend=dict(
        title='Borough',
        yanchor='top',
        y=0.99,
        xanchor='right',
        x=0.99,
        bgcolor='rgba(255,255,255,0.8)'
    ),
    height=700,
    margin=dict(l=0, r=0, t=80, b=0)
)

fig3.write_html('map_bubbles.html')
print("  Saved: map_bubbles.html")

# ============ VISUALIZATION 4: MULTI-VIEW DASHBOARD ============
print("\n[BONUS] Creating interactive dashboard with slider...")

# Create figure with slider for density threshold
fig4 = go.Figure()

# Pre-compute data for different thresholds (slider steps)
slider_thresholds = [0, 5000, 10000, 25000, 50000, 100000, 150000, 200000, 250000, 300000]

for i, threshold in enumerate(slider_thresholds):
    filtered = viz_data[viz_data['total_trips'] >= threshold].copy()

    fig4.add_trace(go.Scattermapbox(
        lat=filtered['latitude'],
        lon=filtered['longitude'],
        mode='markers',
        marker=dict(
            size=np.clip(filtered['total_trips'] / 10000, 5, 50),
            color=filtered['total_trips'],
            colorscale='Plasma',
            cmin=0,
            cmax=500000,
            opacity=0.75,
            colorbar=dict(title='Total Trips', tickformat=',d') if i == 0 else None,
            showscale=(i == 0)
        ),
        text=filtered.apply(
            lambda r: f"<b>{r['Zone']}</b><br>{r['Borough']}<br>Total: {r['total_trips']:,.0f} trips",
            axis=1
        ),
        hoverinfo='text',
        visible=(i == 0),
        name=f'>= {threshold:,} trips'
    ))

# Create slider steps
steps = []
for i, threshold in enumerate(slider_thresholds):
    step = dict(
        method='update',
        args=[{'visible': [j == i for j in range(len(slider_thresholds))]}],
        label=f'{threshold//1000}k' if threshold >= 1000 else str(threshold)
    )
    steps.append(step)

fig4.update_layout(
    title=dict(
        text='<b>NYC Taxi Density - Adjustable Threshold</b><br><sup>Drag slider to filter minimum trip count</sup>',
        x=0.5,
        font=dict(size=18)
    ),
    mapbox=dict(
        style='carto-darkmatter',
        center=dict(lat=40.7128, lon=-73.95),
        zoom=10
    ),
    sliders=[dict(
        active=0,
        currentvalue=dict(
            prefix='Min trips: ',
            visible=True,
            xanchor='center',
            font=dict(size=14)
        ),
        pad=dict(t=50, b=10),
        steps=steps,
        len=0.9,
        x=0.05,
        xanchor='left'
    )],
    height=750,
    margin=dict(l=0, r=0, t=80, b=60)
)

fig4.write_html('map_density_slider.html')
print("  Saved: map_density_slider.html")

# ============ VISUALIZATION 5: BOROUGH COMPARISON ============
print("\n[BONUS] Creating borough comparison view...")

fig5 = go.Figure()

for borough in ['Manhattan', 'Brooklyn', 'Queens', 'Bronx', 'Staten Island']:
    borough_data = viz_data[viz_data['Borough'] == borough].copy()
    color = borough_colors.get(borough, '#888888')

    fig5.add_trace(go.Scattermapbox(
        lat=borough_data['latitude'],
        lon=borough_data['longitude'],
        mode='markers',
        marker=dict(
            size=np.clip(borough_data['total_trips'] / 5000, 5, 40),
            color=color,
            opacity=0.7
        ),
        text=borough_data.apply(
            lambda r: f"<b>{r['Zone']}</b><br>Total: {r['total_trips']:,.0f} trips",
            axis=1
        ),
        hoverinfo='text',
        name=f"{borough} ({borough_data['total_trips'].sum():,.0f} trips)"
    ))

fig5.update_layout(
    title=dict(
        text='<b>Taxi Activity by Borough</b><br><sup>Click legend to toggle boroughs</sup>',
        x=0.5,
        font=dict(size=18)
    ),
    mapbox=dict(
        style='carto-positron',
        center=dict(lat=40.7128, lon=-73.95),
        zoom=10
    ),
    legend=dict(
        title='Borough (Total Trips)',
        yanchor='top',
        y=0.99,
        xanchor='left',
        x=0.01,
        bgcolor='rgba(255,255,255,0.9)'
    ),
    height=700,
    margin=dict(l=0, r=0, t=80, b=0)
)

fig5.write_html('map_borough_comparison.html')
print("  Saved: map_borough_comparison.html")

# ============ SUMMARY ============
print("\n" + "="*60)
print("VISUALIZATION FILES CREATED")
print("="*60)
print("""
  1. map_density_choropleth.html  - Flat colored zones on map
  2. map_heatmap_filtered.html    - Heatmap points with dropdown filter
  3. map_bubbles.html             - Top 100 zones as bubbles
  4. map_density_slider.html      - Interactive slider to adjust threshold
  5. map_borough_comparison.html  - Compare boroughs (toggle on/off)

All visualizations are interactive:
  - Scroll to zoom
  - Click and drag to pan
  - Hover for details
  - Use filters/sliders to adjust density view
""")
print("="*60)
