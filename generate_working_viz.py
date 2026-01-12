"""
WORKING Hourly & Fare Visualizations
Fixed coordinate system conversion from EPSG:2263 to WGS84
"""
import pandas as pd
import numpy as np
import geopandas as gpd
import plotly.graph_objects as go

print("="*60)
print("NYC TAXI VISUALIZATIONS - FIXED COORDINATES")
print("="*60)

# ============ LOAD AND FIX COORDINATES ============
print("\n[1/5] Loading and converting coordinates...")

# Load shapefile
zones_geo = gpd.read_file('taxi_zones/taxi_zones.shp')
print(f"  Original CRS: {zones_geo.crs}")

# Convert to WGS84 (lat/lon)
zones_geo = zones_geo.to_crs(epsg=4326)
print(f"  Converted to: {zones_geo.crs}")

# Now get proper lat/lon centroids
zones_geo['longitude'] = zones_geo.geometry.centroid.x
zones_geo['latitude'] = zones_geo.geometry.centroid.y

print(f"\n  Coordinate check (should be around -74, 40):")
print(f"    Longitude range: {zones_geo['longitude'].min():.4f} to {zones_geo['longitude'].max():.4f}")
print(f"    Latitude range: {zones_geo['latitude'].min():.4f} to {zones_geo['latitude'].max():.4f}")

# Load zone info
taxi_zones = pd.read_csv('taxi_zones_id.csv')
zone_info = zones_geo[['LocationID', 'longitude', 'latitude']].merge(
    taxi_zones[['LocationID', 'Borough', 'Zone']],
    on='LocationID',
    how='left'
)
zone_info = zone_info[zone_info['Borough'] != 'Unknown']
print(f"  Loaded {len(zone_info)} zones with coordinates")

# ============ LOAD TRIP DATA ============
print("\n[2/5] Loading trip data...")
trips = pd.read_parquet('yellow_tripdata_2019-12.parquet')
print(f"  Loaded {len(trips):,} trips")

trips['pickup_hour'] = trips['tpep_pickup_datetime'].dt.hour
trips['fare_amount'] = trips['fare_amount'].fillna(0)

# ============ AGGREGATE BY HOUR ============
print("\n[3/5] Aggregating by hour...")
hourly_counts = trips.groupby(['PULocationID', 'pickup_hour']).size().reset_index(name='trips')
hourly_counts = hourly_counts.merge(zone_info, left_on='PULocationID', right_on='LocationID', how='inner')
print(f"  Created {len(hourly_counts):,} hour-location combinations")

# Hour labels
hour_labels = [
    '12 AM', '1 AM', '2 AM', '3 AM', '4 AM', '5 AM',
    '6 AM', '7 AM', '8 AM', '9 AM', '10 AM', '11 AM',
    '12 PM', '1 PM', '2 PM', '3 PM', '4 PM', '5 PM',
    '6 PM', '7 PM', '8 PM', '9 PM', '10 PM', '11 PM'
]

# ============ CREATE HOURLY ANIMATED MAP ============
print("\n[4/5] Creating hourly animated map...")

# Prepare frames
frames = []
max_trips_95 = hourly_counts['trips'].quantile(0.95)

for hour in range(24):
    hour_data = hourly_counts[hourly_counts['pickup_hour'] == hour].copy()

    if len(hour_data) == 0:
        continue

    max_trips_hour = hour_data['trips'].max()

    frame = go.Frame(
        data=[go.Scattermapbox(
            lon=hour_data['longitude'],
            lat=hour_data['latitude'],
            mode='markers',
            marker=dict(
                size=(hour_data['trips'] / max_trips_hour * 30 + 8).clip(8, 45),
                color=hour_data['trips'],
                colorscale='YlOrRd',
                cmin=0,
                cmax=max_trips_95,
                opacity=0.85,
                showscale=True,
                colorbar=dict(title='Trips', tickformat=',d')
            ),
            text=[f"<b>{z}</b><br>{b}<br>Hour: {hour_labels[hour]}<br>Trips: {t:,}"
                  for z, b, t in zip(hour_data['Zone'], hour_data['Borough'], hour_data['trips'])],
            hoverinfo='text'
        )],
        name=str(hour),
        layout=go.Layout(
            title=dict(
                text=f'<b>NYC Taxi Pickups: {hour_labels[hour]}</b><br><sup>December 2019 - 6.9M trips</sup>',
                x=0.5,
                font=dict(size=22, color='white')
            )
        )
    )
    frames.append(frame)

# Initial data (8 AM)
init_hour = 8
init_data = hourly_counts[hourly_counts['pickup_hour'] == init_hour].copy()
max_init = init_data['trips'].max()

fig_hourly = go.Figure(
    data=[go.Scattermapbox(
        lon=init_data['longitude'],
        lat=init_data['latitude'],
        mode='markers',
        marker=dict(
            size=(init_data['trips'] / max_init * 30 + 8).clip(8, 45),
            color=init_data['trips'],
            colorscale='YlOrRd',
            cmin=0,
            cmax=max_trips_95,
            opacity=0.85,
            showscale=True,
            colorbar=dict(title='Trips', tickformat=',d', x=1.02)
        ),
        text=[f"<b>{z}</b><br>{b}<br>Hour: {hour_labels[init_hour]}<br>Trips: {t:,}"
              for z, b, t in zip(init_data['Zone'], init_data['Borough'], init_data['trips'])],
        hoverinfo='text'
    )],
    frames=frames
)

# Slider steps
steps = []
for hour in range(24):
    steps.append(dict(
        args=[[str(hour)], dict(frame=dict(duration=400, redraw=True), mode='immediate')],
        label=hour_labels[hour],
        method='animate'
    ))

fig_hourly.update_layout(
    title=dict(
        text=f'<b>NYC Taxi Pickups: {hour_labels[init_hour]}</b><br><sup>December 2019 - 6.9M trips</sup>',
        x=0.5,
        font=dict(size=22, color='white')
    ),
    mapbox=dict(
        style='carto-darkmatter',
        center=dict(lat=40.75, lon=-73.98),
        zoom=10.5
    ),
    updatemenus=[
        dict(
            type='buttons',
            showactive=False,
            y=1.0,
            x=0.0,
            xanchor='left',
            yanchor='top',
            pad=dict(t=10, r=10),
            buttons=[
                dict(
                    label='Play',
                    method='animate',
                    args=[None, dict(
                        frame=dict(duration=500, redraw=True),
                        fromcurrent=True,
                        mode='immediate'
                    )]
                ),
                dict(
                    label='Pause',
                    method='animate',
                    args=[[None], dict(frame=dict(duration=0, redraw=False), mode='immediate')]
                )
            ],
            bgcolor='#444',
            font=dict(color='white', size=14)
        )
    ],
    sliders=[dict(
        active=init_hour,
        currentvalue=dict(
            prefix='Time: ',
            visible=True,
            xanchor='center',
            font=dict(size=18, color='white')
        ),
        pad=dict(t=60, b=20),
        len=0.9,
        x=0.05,
        y=0,
        steps=steps,
        bgcolor='#333',
        activebgcolor='#FF6B6B',
        font=dict(color='white', size=10),
        tickcolor='white'
    )],
    height=850,
    margin=dict(l=0, r=0, t=80, b=120),
    paper_bgcolor='#1a1a1a',
    plot_bgcolor='#1a1a1a'
)

fig_hourly.write_html('map_hourly_FIXED.html')
print("  Saved: map_hourly_FIXED.html")

# ============ CREATE FARE ANIMATED MAP ============
print("\n[5/5] Creating fare animated map...")

# Fare bins
fare_bins = [0, 5, 10, 15, 20, 30, 50, 100, 9999]
fare_labels = ['$0-5', '$5-10', '$10-15', '$15-20', '$20-30', '$30-50', '$50-100', '$100+']

trips['fare_bin'] = pd.cut(trips['fare_amount'], bins=fare_bins, labels=fare_labels, right=False)

fare_counts = trips.groupby(['PULocationID', 'fare_bin'], observed=True).size().reset_index(name='trips')
fare_counts = fare_counts.merge(zone_info, left_on='PULocationID', right_on='LocationID', how='inner')

# Frames for fare
fare_frames = []
max_fare_95 = fare_counts['trips'].quantile(0.95)

for fare_label in fare_labels:
    fare_data = fare_counts[fare_counts['fare_bin'] == fare_label].copy()

    if len(fare_data) == 0:
        continue

    max_fare = fare_data['trips'].max() if fare_data['trips'].max() > 0 else 1

    frame = go.Frame(
        data=[go.Scattermapbox(
            lon=fare_data['longitude'],
            lat=fare_data['latitude'],
            mode='markers',
            marker=dict(
                size=(fare_data['trips'] / max_fare * 35 + 8).clip(8, 50),
                color=fare_data['trips'],
                colorscale='Viridis',
                cmin=0,
                cmax=max_fare_95,
                opacity=0.85,
                showscale=True,
                colorbar=dict(title='Trips', tickformat=',d')
            ),
            text=[f"<b>{z}</b><br>{b}<br>Fare: {fare_label}<br>Trips: {t:,}"
                  for z, b, t in zip(fare_data['Zone'], fare_data['Borough'], fare_data['trips'])],
            hoverinfo='text'
        )],
        name=fare_label,
        layout=go.Layout(
            title=dict(
                text=f'<b>NYC Taxi Trips: Fare {fare_label}</b><br><sup>December 2019</sup>',
                x=0.5,
                font=dict(size=22, color='#333')
            )
        )
    )
    fare_frames.append(frame)

# Initial fare ($10-15)
init_fare = '$10-15'
init_fare_data = fare_counts[fare_counts['fare_bin'] == init_fare].copy()
max_init_fare = init_fare_data['trips'].max() if len(init_fare_data) > 0 else 1

fig_fare = go.Figure(
    data=[go.Scattermapbox(
        lon=init_fare_data['longitude'],
        lat=init_fare_data['latitude'],
        mode='markers',
        marker=dict(
            size=(init_fare_data['trips'] / max_init_fare * 35 + 8).clip(8, 50),
            color=init_fare_data['trips'],
            colorscale='Viridis',
            cmin=0,
            cmax=max_fare_95,
            opacity=0.85,
            showscale=True,
            colorbar=dict(title='Trips', tickformat=',d', x=1.02)
        ),
        text=[f"<b>{z}</b><br>{b}<br>Fare: {init_fare}<br>Trips: {t:,}"
              for z, b, t in zip(init_fare_data['Zone'], init_fare_data['Borough'], init_fare_data['trips'])],
        hoverinfo='text'
    )],
    frames=fare_frames
)

# Fare slider steps
fare_steps = []
for i, fl in enumerate(fare_labels):
    fare_steps.append(dict(
        args=[[fl], dict(frame=dict(duration=500, redraw=True), mode='immediate')],
        label=fl,
        method='animate'
    ))

fig_fare.update_layout(
    title=dict(
        text=f'<b>NYC Taxi Trips: Fare {init_fare}</b><br><sup>December 2019</sup>',
        x=0.5,
        font=dict(size=22)
    ),
    mapbox=dict(
        style='carto-positron',
        center=dict(lat=40.75, lon=-73.98),
        zoom=10.5
    ),
    updatemenus=[
        dict(
            type='buttons',
            showactive=False,
            y=1.0,
            x=0.0,
            xanchor='left',
            yanchor='top',
            pad=dict(t=10, r=10),
            buttons=[
                dict(
                    label='Play',
                    method='animate',
                    args=[None, dict(frame=dict(duration=700, redraw=True), fromcurrent=True, mode='immediate')]
                ),
                dict(
                    label='Pause',
                    method='animate',
                    args=[[None], dict(frame=dict(duration=0, redraw=False), mode='immediate')]
                )
            ],
            bgcolor='#eee',
            font=dict(color='#333', size=14)
        )
    ],
    sliders=[dict(
        active=2,  # $10-15
        currentvalue=dict(
            prefix='Fare Range: ',
            visible=True,
            xanchor='center',
            font=dict(size=18)
        ),
        pad=dict(t=60, b=20),
        len=0.9,
        x=0.05,
        y=0,
        steps=fare_steps,
        bgcolor='#ddd',
        activebgcolor='#4ECDC4',
        font=dict(size=11)
    )],
    height=850,
    margin=dict(l=0, r=0, t=80, b=120)
)

fig_fare.write_html('map_fare_FIXED.html')
print("  Saved: map_fare_FIXED.html")

# ============ SUMMARY ============
print("\n" + "="*60)
print("SUCCESS! Created working visualizations:")
print("="*60)
print("""
  1. map_hourly_FIXED.html - Hourly animation
     - Play/Pause buttons (top-left)
     - Slider with hour labels (12 AM - 11 PM)
     - Color intensity changes with trips

  2. map_fare_FIXED.html - Fare amount animation
     - Play/Pause buttons
     - Slider: $0-5 through $100+
     - See where cheap vs expensive trips start

Controls:
  - Click 'Play' to auto-animate
  - Click 'Pause' to stop
  - Drag slider to jump to specific hour/fare
  - Scroll to zoom, drag to pan
  - Hover over dots for details
""")
print("="*60)
