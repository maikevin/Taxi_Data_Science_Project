"""
Fixed Hourly Visualization with Play Button + Fare Amount Filter
NYC Yellow Taxi Data - December 2019
"""
import pandas as pd
import numpy as np
import geopandas as gpd
import plotly.graph_objects as go

print("="*60)
print("NYC TAXI - HOURLY & FARE VISUALIZATIONS (FIXED)")
print("="*60)

# ============ LOAD DATA ============
print("\n[1/4] Loading data...")

trips = pd.read_parquet('yellow_tripdata_2019-12.parquet')
print(f"  Loaded {len(trips):,} trips")

# Parse datetime and fare
trips['pickup_hour'] = trips['tpep_pickup_datetime'].dt.hour
trips['fare_amount'] = trips['fare_amount'].fillna(0)

# Load zones
taxi_zones = pd.read_csv('taxi_zones_id.csv')
zones_geo = gpd.read_file('taxi_zones/taxi_zones.shp')
zones_geo['longitude'] = zones_geo.geometry.centroid.x
zones_geo['latitude'] = zones_geo.geometry.centroid.y

# Merge zone info
zone_info = taxi_zones.merge(
    zones_geo[['LocationID', 'longitude', 'latitude']],
    on='LocationID',
    how='left'
)
zone_info = zone_info[zone_info['Borough'] != 'Unknown']

# ============ AGGREGATE BY HOUR ============
print("[2/4] Aggregating by hour...")

hourly_counts = trips.groupby(['PULocationID', 'pickup_hour']).size().reset_index(name='trips')
hourly_counts = hourly_counts.merge(zone_info, left_on='PULocationID', right_on='LocationID', how='inner')

# Hour labels
hour_labels = {
    0: '12:00 AM (Midnight)', 1: '1:00 AM', 2: '2:00 AM', 3: '3:00 AM',
    4: '4:00 AM', 5: '5:00 AM', 6: '6:00 AM', 7: '7:00 AM',
    8: '8:00 AM', 9: '9:00 AM', 10: '10:00 AM', 11: '11:00 AM',
    12: '12:00 PM (Noon)', 13: '1:00 PM', 14: '2:00 PM', 15: '3:00 PM',
    16: '4:00 PM', 17: '5:00 PM', 18: '6:00 PM', 19: '7:00 PM',
    20: '8:00 PM', 21: '9:00 PM', 22: '10:00 PM', 23: '11:00 PM'
}

short_labels = {
    0: '12 AM', 1: '1 AM', 2: '2 AM', 3: '3 AM', 4: '4 AM', 5: '5 AM',
    6: '6 AM', 7: '7 AM', 8: '8 AM', 9: '9 AM', 10: '10 AM', 11: '11 AM',
    12: '12 PM', 13: '1 PM', 14: '2 PM', 15: '3 PM', 16: '4 PM', 17: '5 PM',
    18: '6 PM', 19: '7 PM', 20: '8 PM', 21: '9 PM', 22: '10 PM', 23: '11 PM'
}

# Zoom presets
zoom_presets = {
    'NYC Overview': {'lat': 40.7128, 'lon': -73.95, 'zoom': 10},
    'Manhattan': {'lat': 40.7580, 'lon': -73.9855, 'zoom': 12},
    'Midtown': {'lat': 40.7549, 'lon': -73.9840, 'zoom': 14},
    'Times Square': {'lat': 40.7580, 'lon': -73.9855, 'zoom': 15},
    'Financial District': {'lat': 40.7074, 'lon': -74.0113, 'zoom': 14},
    'JFK Airport': {'lat': 40.6413, 'lon': -73.7781, 'zoom': 13},
    'Brooklyn': {'lat': 40.6782, 'lon': -73.9442, 'zoom': 12},
}

# ============ VISUALIZATION 1: HOURLY WITH PLAY BUTTON ============
print("[3/4] Creating hourly animation with play button...")

# Build frames for animation
frames = []
max_trips_overall = hourly_counts['trips'].quantile(0.95)

for hour in range(24):
    hour_data = hourly_counts[hourly_counts['pickup_hour'] == hour].copy()

    if len(hour_data) > 0:
        max_trips = hour_data['trips'].max()

        frame = go.Frame(
            data=[go.Scattermapbox(
                lat=hour_data['latitude'],
                lon=hour_data['longitude'],
                mode='markers',
                marker=dict(
                    size=np.clip(hour_data['trips'] / max_trips * 35 + 6, 6, 45),
                    color=hour_data['trips'],
                    colorscale='YlOrRd',
                    cmin=0,
                    cmax=max_trips_overall,
                    opacity=0.8,
                    showscale=True,
                    colorbar=dict(
                        title=dict(text='Trips', side='right'),
                        tickformat=',d',
                        len=0.7,
                        y=0.5
                    )
                ),
                text=hour_data.apply(
                    lambda r: f"<b>{r['Zone']}</b><br>{r['Borough']}<br>Trips: {r['trips']:,}",
                    axis=1
                ),
                hoverinfo='text',
                customdata=hour_data['trips']
            )],
            name=str(hour),
            layout=go.Layout(
                title=dict(
                    text=f'<b>NYC Taxi Pickups - {hour_labels[hour]}</b><br><sup>December 2019 | Press Play to animate through 24 hours</sup>',
                    x=0.5,
                    font=dict(size=20)
                )
            )
        )
        frames.append(frame)

# Initial frame (8 AM - busy morning)
initial_hour = 8
initial_data = hourly_counts[hourly_counts['pickup_hour'] == initial_hour].copy()
max_initial = initial_data['trips'].max()

fig1 = go.Figure(
    data=[go.Scattermapbox(
        lat=initial_data['latitude'],
        lon=initial_data['longitude'],
        mode='markers',
        marker=dict(
            size=np.clip(initial_data['trips'] / max_initial * 35 + 6, 6, 45),
            color=initial_data['trips'],
            colorscale='YlOrRd',
            cmin=0,
            cmax=max_trips_overall,
            opacity=0.8,
            showscale=True,
            colorbar=dict(
                title=dict(text='Trips', side='right'),
                tickformat=',d',
                len=0.7,
                y=0.5
            )
        ),
        text=initial_data.apply(
            lambda r: f"<b>{r['Zone']}</b><br>{r['Borough']}<br>Trips: {r['trips']:,}",
            axis=1
        ),
        hoverinfo='text'
    )],
    frames=frames
)

# Create slider steps
slider_steps = []
for hour in range(24):
    step = dict(
        args=[[str(hour)], dict(
            frame=dict(duration=300, redraw=True),
            mode='immediate',
            transition=dict(duration=200)
        )],
        label=short_labels[hour],
        method='animate'
    )
    slider_steps.append(step)

# Zoom buttons
zoom_buttons = []
for name, coords in zoom_presets.items():
    zoom_buttons.append(dict(
        args=[{'mapbox.center': {'lat': coords['lat'], 'lon': coords['lon']},
               'mapbox.zoom': coords['zoom']}],
        label=name,
        method='relayout'
    ))

fig1.update_layout(
    title=dict(
        text=f'<b>NYC Taxi Pickups - {hour_labels[initial_hour]}</b><br><sup>December 2019 | Press Play to animate through 24 hours</sup>',
        x=0.5,
        font=dict(size=20)
    ),
    mapbox=dict(
        style='carto-darkmatter',
        center=dict(lat=40.7580, lon=-73.98),
        zoom=11
    ),
    updatemenus=[
        # Play/Pause buttons
        dict(
            type='buttons',
            showactive=False,
            y=1.15,
            x=0.13,
            xanchor='right',
            yanchor='top',
            pad=dict(t=0, r=10),
            buttons=[
                dict(
                    label='▶ Play',
                    method='animate',
                    args=[None, dict(
                        frame=dict(duration=600, redraw=True),
                        fromcurrent=True,
                        transition=dict(duration=300),
                        mode='immediate'
                    )]
                ),
                dict(
                    label='⏸ Pause',
                    method='animate',
                    args=[[None], dict(
                        frame=dict(duration=0, redraw=False),
                        mode='immediate',
                        transition=dict(duration=0)
                    )]
                )
            ],
            font=dict(size=14),
            bgcolor='rgba(255,255,255,0.9)'
        ),
        # Zoom dropdown
        dict(
            type='dropdown',
            active=0,
            buttons=zoom_buttons,
            direction='down',
            showactive=True,
            x=0.99,
            xanchor='right',
            y=0.99,
            yanchor='top',
            bgcolor='rgba(255,255,255,0.9)',
            font=dict(size=12),
            pad=dict(r=10, t=10)
        )
    ],
    sliders=[dict(
        active=initial_hour,
        yanchor='top',
        xanchor='left',
        currentvalue=dict(
            prefix='<b>Time: </b>',
            visible=True,
            xanchor='center',
            font=dict(size=16, color='#333')
        ),
        transition=dict(duration=300),
        pad=dict(b=10, t=50),
        len=0.9,
        x=0.05,
        y=0,
        steps=slider_steps,
        bgcolor='#ccc',
        activebgcolor='#FF6B6B',
        bordercolor='#666',
        font=dict(size=11)
    )],
    height=850,
    margin=dict(l=10, r=10, t=120, b=100)
)

fig1.write_html('map_hourly_animated.html')
print("  Saved: map_hourly_animated.html")

# ============ AGGREGATE BY FARE ============
print("[4/4] Creating fare amount visualization...")

# Create fare buckets
fare_bins = [0, 5, 10, 15, 20, 30, 50, 100, float('inf')]
fare_labels_list = ['$0-5', '$5-10', '$10-15', '$15-20', '$20-30', '$30-50', '$50-100', '$100+']

trips['fare_bucket'] = pd.cut(trips['fare_amount'], bins=fare_bins, labels=fare_labels_list, right=False)

# Aggregate by fare bucket and location
fare_counts = trips.groupby(['PULocationID', 'fare_bucket']).size().reset_index(name='trips')
fare_counts = fare_counts.merge(zone_info, left_on='PULocationID', right_on='LocationID', how='inner')

# Calculate average fare by location (for another view)
avg_fare = trips.groupby('PULocationID').agg({
    'fare_amount': 'mean',
    'PULocationID': 'count'
}).rename(columns={'PULocationID': 'trip_count', 'fare_amount': 'avg_fare'}).reset_index()
avg_fare = avg_fare.merge(zone_info, left_on='PULocationID', right_on='LocationID', how='inner')

# Build frames for fare animation
fare_frames = []
max_fare_trips = fare_counts['trips'].quantile(0.95)

for i, fare_label in enumerate(fare_labels_list):
    fare_data = fare_counts[fare_counts['fare_bucket'] == fare_label].copy()

    if len(fare_data) > 0:
        max_trips = fare_data['trips'].max() if fare_data['trips'].max() > 0 else 1

        frame = go.Frame(
            data=[go.Scattermapbox(
                lat=fare_data['latitude'],
                lon=fare_data['longitude'],
                mode='markers',
                marker=dict(
                    size=np.clip(fare_data['trips'] / max_trips * 40 + 6, 6, 50),
                    color=fare_data['trips'],
                    colorscale='Viridis',
                    cmin=0,
                    cmax=max_fare_trips,
                    opacity=0.8,
                    showscale=True,
                    colorbar=dict(
                        title=dict(text='Trips', side='right'),
                        tickformat=',d',
                        len=0.7,
                        y=0.5
                    )
                ),
                text=fare_data.apply(
                    lambda r: f"<b>{r['Zone']}</b><br>{r['Borough']}<br>Fare: {fare_label}<br>Trips: {r['trips']:,}",
                    axis=1
                ),
                hoverinfo='text'
            )],
            name=fare_label,
            layout=go.Layout(
                title=dict(
                    text=f'<b>NYC Taxi Trips by Fare Amount: {fare_label}</b><br><sup>December 2019 | Use slider or Play to see fare distribution</sup>',
                    x=0.5,
                    font=dict(size=20)
                )
            )
        )
        fare_frames.append(frame)

# Initial frame ($10-15 - common fare)
initial_fare = '$10-15'
initial_fare_data = fare_counts[fare_counts['fare_bucket'] == initial_fare].copy()
max_init_fare = initial_fare_data['trips'].max() if len(initial_fare_data) > 0 and initial_fare_data['trips'].max() > 0 else 1

fig2 = go.Figure(
    data=[go.Scattermapbox(
        lat=initial_fare_data['latitude'],
        lon=initial_fare_data['longitude'],
        mode='markers',
        marker=dict(
            size=np.clip(initial_fare_data['trips'] / max_init_fare * 40 + 6, 6, 50),
            color=initial_fare_data['trips'],
            colorscale='Viridis',
            cmin=0,
            cmax=max_fare_trips,
            opacity=0.8,
            showscale=True,
            colorbar=dict(
                title=dict(text='Trips', side='right'),
                tickformat=',d',
                len=0.7,
                y=0.5
            )
        ),
        text=initial_fare_data.apply(
            lambda r: f"<b>{r['Zone']}</b><br>{r['Borough']}<br>Fare: {initial_fare}<br>Trips: {r['trips']:,}",
            axis=1
        ),
        hoverinfo='text'
    )],
    frames=fare_frames
)

# Fare slider steps
fare_slider_steps = []
for i, fare_label in enumerate(fare_labels_list):
    step = dict(
        args=[[fare_label], dict(
            frame=dict(duration=400, redraw=True),
            mode='immediate',
            transition=dict(duration=200)
        )],
        label=fare_label,
        method='animate'
    )
    fare_slider_steps.append(step)

fig2.update_layout(
    title=dict(
        text=f'<b>NYC Taxi Trips by Fare Amount: {initial_fare}</b><br><sup>December 2019 | Use slider or Play to see fare distribution</sup>',
        x=0.5,
        font=dict(size=20)
    ),
    mapbox=dict(
        style='carto-positron',
        center=dict(lat=40.7580, lon=-73.98),
        zoom=11
    ),
    updatemenus=[
        # Play/Pause buttons
        dict(
            type='buttons',
            showactive=False,
            y=1.15,
            x=0.13,
            xanchor='right',
            yanchor='top',
            pad=dict(t=0, r=10),
            buttons=[
                dict(
                    label='▶ Play',
                    method='animate',
                    args=[None, dict(
                        frame=dict(duration=800, redraw=True),
                        fromcurrent=True,
                        transition=dict(duration=400),
                        mode='immediate'
                    )]
                ),
                dict(
                    label='⏸ Pause',
                    method='animate',
                    args=[[None], dict(
                        frame=dict(duration=0, redraw=False),
                        mode='immediate',
                        transition=dict(duration=0)
                    )]
                )
            ],
            font=dict(size=14),
            bgcolor='rgba(255,255,255,0.9)'
        ),
        # Zoom dropdown
        dict(
            type='dropdown',
            active=0,
            buttons=zoom_buttons,
            direction='down',
            showactive=True,
            x=0.99,
            xanchor='right',
            y=0.99,
            yanchor='top',
            bgcolor='rgba(255,255,255,0.9)',
            font=dict(size=12)
        )
    ],
    sliders=[dict(
        active=2,  # $10-15
        yanchor='top',
        xanchor='left',
        currentvalue=dict(
            prefix='<b>Fare Range: </b>',
            visible=True,
            xanchor='center',
            font=dict(size=16, color='#333')
        ),
        transition=dict(duration=300),
        pad=dict(b=10, t=50),
        len=0.9,
        x=0.05,
        y=0,
        steps=fare_slider_steps,
        bgcolor='#ccc',
        activebgcolor='#4ECDC4',
        bordercolor='#666',
        font=dict(size=11)
    )],
    height=850,
    margin=dict(l=10, r=10, t=120, b=100)
)

fig2.write_html('map_fare_animated.html')
print("  Saved: map_fare_animated.html")

# ============ BONUS: Average Fare Heatmap ============
print("\n[BONUS] Creating average fare heatmap...")

fig3 = go.Figure()

fig3.add_trace(go.Scattermapbox(
    lat=avg_fare['latitude'],
    lon=avg_fare['longitude'],
    mode='markers',
    marker=dict(
        size=np.clip(avg_fare['trip_count'] / avg_fare['trip_count'].max() * 30 + 8, 8, 40),
        color=avg_fare['avg_fare'],
        colorscale='RdYlGn_r',  # Red = high fares, Green = low
        cmin=5,
        cmax=40,
        opacity=0.8,
        showscale=True,
        colorbar=dict(
            title=dict(text='Avg Fare ($)', side='right'),
            tickprefix='$',
            len=0.7,
            y=0.5
        )
    ),
    text=avg_fare.apply(
        lambda r: f"<b>{r['Zone']}</b><br>{r['Borough']}<br>Avg Fare: ${r['avg_fare']:.2f}<br>Total Trips: {r['trip_count']:,}",
        axis=1
    ),
    hoverinfo='text'
))

fig3.update_layout(
    title=dict(
        text='<b>Average Fare by Pickup Location</b><br><sup>Color = Average fare | Size = Number of trips</sup>',
        x=0.5,
        font=dict(size=20)
    ),
    mapbox=dict(
        style='carto-darkmatter',
        center=dict(lat=40.7580, lon=-73.98),
        zoom=11
    ),
    updatemenus=[
        dict(
            type='dropdown',
            active=0,
            buttons=zoom_buttons,
            direction='down',
            showactive=True,
            x=0.99,
            xanchor='right',
            y=0.99,
            yanchor='top',
            bgcolor='rgba(255,255,255,0.9)',
            font=dict(size=12)
        )
    ],
    height=750,
    margin=dict(l=10, r=10, t=100, b=20)
)

fig3.write_html('map_avg_fare.html')
print("  Saved: map_avg_fare.html")

# ============ SUMMARY ============
print("\n" + "="*60)
print("VISUALIZATIONS CREATED")
print("="*60)
print("""
  1. map_hourly_animated.html  - Hourly pickups with PLAY button
                                 - Slider shows current hour label
                                 - Zoom dropdown for areas

  2. map_fare_animated.html    - Fare amount distribution with PLAY
                                 - $0-5, $5-10, ... $100+
                                 - See where cheap vs expensive trips start

  3. map_avg_fare.html         - Average fare heatmap
                                 - Color = avg fare, Size = trip volume

Controls:
  - ▶ Play: Auto-animate through all frames
  - ⏸ Pause: Stop animation
  - Slider: Jump to specific hour/fare
  - Zoom dropdown: Jump to Manhattan, JFK, etc.
  - Scroll: Zoom in/out
  - Drag: Pan around map
""")
print("="*60)

# Stats
print("\nFARE STATISTICS:")
print(f"  Average fare: ${trips['fare_amount'].mean():.2f}")
print(f"  Median fare: ${trips['fare_amount'].median():.2f}")
print(f"  Most common range: $5-15 (typical Manhattan rides)")

fare_dist = trips['fare_bucket'].value_counts()
print("\n  Fare distribution:")
for label in fare_labels_list:
    count = fare_dist.get(label, 0)
    pct = count / len(trips) * 100
    print(f"    {label:>10}: {count:>10,} trips ({pct:>5.1f}%)")
