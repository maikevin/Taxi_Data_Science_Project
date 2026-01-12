"""
Generate Time-Filtered Map Visualizations with Zoom Presets
NYC Yellow Taxi Data - December 2019
"""
import pandas as pd
import numpy as np
import geopandas as gpd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json

print("="*60)
print("NYC TAXI - TIME-FILTERED MAP VISUALIZATIONS")
print("="*60)

# ============ LOAD DATA ============
print("\n[1/5] Loading data...")

trips = pd.read_parquet('yellow_tripdata_2019-12.parquet')
print(f"  Loaded {len(trips):,} trips")

# Parse datetime
trips['pickup_hour'] = trips['tpep_pickup_datetime'].dt.hour
trips['pickup_dayofweek'] = trips['tpep_pickup_datetime'].dt.dayofweek  # 0=Monday, 6=Sunday
trips['pickup_day_name'] = trips['tpep_pickup_datetime'].dt.day_name()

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

# ============ AGGREGATE BY TIME ============
print("[2/5] Aggregating by time dimensions...")

# By hour
hourly_counts = trips.groupby(['PULocationID', 'pickup_hour']).size().reset_index(name='trips')
hourly_counts = hourly_counts.merge(zone_info, left_on='PULocationID', right_on='LocationID', how='inner')

# By day of week
daily_counts = trips.groupby(['PULocationID', 'pickup_dayofweek']).size().reset_index(name='trips')
daily_counts = daily_counts.merge(zone_info, left_on='PULocationID', right_on='LocationID', how='inner')

# Total counts for reference
total_counts = trips.groupby('PULocationID').size().reset_index(name='total_trips')
total_counts = total_counts.merge(zone_info, left_on='PULocationID', right_on='LocationID', how='inner')

print(f"  Hourly aggregations: {len(hourly_counts):,} rows")
print(f"  Daily aggregations: {len(daily_counts):,} rows")

# ============ DEFINE ZOOM PRESETS ============
zoom_presets = {
    'NYC Overview': {'lat': 40.7128, 'lon': -73.95, 'zoom': 10},
    'Manhattan': {'lat': 40.7580, 'lon': -73.9855, 'zoom': 12},
    'Midtown': {'lat': 40.7549, 'lon': -73.9840, 'zoom': 14},
    'Times Square': {'lat': 40.7580, 'lon': -73.9855, 'zoom': 15},
    'Financial District': {'lat': 40.7074, 'lon': -74.0113, 'zoom': 14},
    'Upper East Side': {'lat': 40.7736, 'lon': -73.9566, 'zoom': 14},
    'JFK Airport': {'lat': 40.6413, 'lon': -73.7781, 'zoom': 13},
    'LaGuardia Airport': {'lat': 40.7769, 'lon': -73.8740, 'zoom': 13},
    'Brooklyn': {'lat': 40.6782, 'lon': -73.9442, 'zoom': 12},
    'Queens': {'lat': 40.7282, 'lon': -73.7949, 'zoom': 11},
}

# Borough colors
borough_colors = {
    'Manhattan': '#FF6B6B',
    'Brooklyn': '#4ECDC4',
    'Queens': '#45B7D1',
    'Bronx': '#96CEB4',
    'Staten Island': '#FFEAA7',
    'EWR': '#DDA0DD'
}

# ============ VISUALIZATION 1: HOURLY FILTER WITH ZOOM ============
print("[3/5] Creating hourly filter visualization...")

fig1 = go.Figure()

# Time period labels
hour_labels = {
    0: '12 AM', 1: '1 AM', 2: '2 AM', 3: '3 AM', 4: '4 AM', 5: '5 AM',
    6: '6 AM', 7: '7 AM', 8: '8 AM', 9: '9 AM', 10: '10 AM', 11: '11 AM',
    12: '12 PM', 13: '1 PM', 14: '2 PM', 15: '3 PM', 16: '4 PM', 17: '5 PM',
    18: '6 PM', 19: '7 PM', 20: '8 PM', 21: '9 PM', 22: '10 PM', 23: '11 PM'
}

# Add trace for each hour
for hour in range(24):
    hour_data = hourly_counts[hourly_counts['pickup_hour'] == hour].copy()
    max_trips = hour_data['trips'].max() if len(hour_data) > 0 else 1

    fig1.add_trace(go.Scattermap(
        lat=hour_data['latitude'],
        lon=hour_data['longitude'],
        mode='markers',
        marker=dict(
            size=np.clip(hour_data['trips'] / max_trips * 40 + 5, 5, 50),
            color=hour_data['trips'],
            colorscale='Turbo',
            cmin=0,
            cmax=hourly_counts['trips'].quantile(0.95),
            opacity=0.75,
            colorbar=dict(title='Trips', tickformat=',d') if hour == 8 else None,
            showscale=(hour == 8)
        ),
        text=hour_data.apply(
            lambda r: f"<b>{r['Zone']}</b><br>{r['Borough']}<br>Hour: {hour_labels[hour]}<br>Trips: {r['trips']:,}",
            axis=1
        ),
        hoverinfo='text',
        visible=(hour == 8),  # Default to 8 AM
        name=hour_labels[hour]
    ))

# Create hour slider
hour_steps = []
for hour in range(24):
    step = dict(
        method='update',
        args=[{'visible': [i == hour for i in range(24)]}],
        label=hour_labels[hour]
    )
    hour_steps.append(step)

# Create zoom buttons
zoom_buttons = []
for name, coords in zoom_presets.items():
    zoom_buttons.append(dict(
        args=[{'map.center': {'lat': coords['lat'], 'lon': coords['lon']},
               'map.zoom': coords['zoom']}],
        label=name,
        method='relayout'
    ))

fig1.update_layout(
    title=dict(
        text='<b>NYC Taxi Activity by Hour</b><br><sup>Drag slider to change hour | Use zoom buttons to navigate</sup>',
        x=0.5,
        font=dict(size=18)
    ),
    map=dict(
        style='carto-darkmatter',
        center=dict(lat=40.7580, lon=-73.9855),
        zoom=11
    ),
    sliders=[dict(
        active=8,
        currentvalue=dict(
            prefix='Time: ',
            visible=True,
            xanchor='center',
            font=dict(size=16, color='white')
        ),
        pad=dict(t=60, b=10),
        steps=hour_steps,
        len=0.9,
        x=0.05,
        xanchor='left',
        bgcolor='rgba(50,50,50,0.8)',
        bordercolor='#666',
        font=dict(color='white')
    )],
    updatemenus=[
        dict(
            type='dropdown',
            active=0,
            buttons=zoom_buttons,
            direction='down',
            showactive=True,
            x=0.01,
            xanchor='left',
            y=0.99,
            yanchor='top',
            bgcolor='rgba(255,255,255,0.9)',
            font=dict(size=11),
            pad=dict(r=10, t=10)
        )
    ],
    height=800,
    margin=dict(l=0, r=0, t=100, b=80)
)

fig1.write_html('map_hourly_filter.html')
print("  Saved: map_hourly_filter.html")

# ============ VISUALIZATION 2: DAY OF WEEK FILTER ============
print("[4/5] Creating day of week filter visualization...")

fig2 = go.Figure()

day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

# Add trace for each day
for day_idx, day_name in enumerate(day_names):
    day_data = daily_counts[daily_counts['pickup_dayofweek'] == day_idx].copy()
    max_trips = day_data['trips'].max() if len(day_data) > 0 else 1

    fig2.add_trace(go.Scattermap(
        lat=day_data['latitude'],
        lon=day_data['longitude'],
        mode='markers',
        marker=dict(
            size=np.clip(day_data['trips'] / max_trips * 40 + 5, 5, 50),
            color=day_data['trips'],
            colorscale='Viridis',
            cmin=0,
            cmax=daily_counts['trips'].quantile(0.95),
            opacity=0.75,
            colorbar=dict(title='Trips', tickformat=',d') if day_idx == 0 else None,
            showscale=(day_idx == 0)
        ),
        text=day_data.apply(
            lambda r: f"<b>{r['Zone']}</b><br>{r['Borough']}<br>Day: {day_name}<br>Trips: {r['trips']:,}",
            axis=1
        ),
        hoverinfo='text',
        visible=(day_idx == 0),
        name=day_name
    ))

# Day buttons (radio style)
day_buttons = []
for i, day_name in enumerate(day_names):
    visibility = [j == i for j in range(7)]
    day_buttons.append(dict(
        label=day_name[:3],  # Mon, Tue, etc.
        method='update',
        args=[{'visible': visibility}]
    ))

# Add weekday vs weekend buttons
day_buttons.append(dict(
    label='Weekdays',
    method='update',
    args=[{'visible': [True, True, True, True, True, False, False]}]
))
day_buttons.append(dict(
    label='Weekend',
    method='update',
    args=[{'visible': [False, False, False, False, False, True, True]}]
))

fig2.update_layout(
    title=dict(
        text='<b>NYC Taxi Activity by Day of Week</b><br><sup>Click buttons to switch days | Zoom with scroll</sup>',
        x=0.5,
        font=dict(size=18)
    ),
    map=dict(
        style='carto-positron',
        center=dict(lat=40.7580, lon=-73.9855),
        zoom=11
    ),
    updatemenus=[
        dict(
            type='buttons',
            active=0,
            buttons=day_buttons,
            direction='right',
            showactive=True,
            x=0.5,
            xanchor='center',
            y=1.12,
            yanchor='top',
            bgcolor='rgba(255,255,255,0.9)',
            font=dict(size=12)
        ),
        dict(
            type='dropdown',
            active=0,
            buttons=zoom_buttons,
            direction='down',
            showactive=True,
            x=0.01,
            xanchor='left',
            y=0.99,
            yanchor='top',
            bgcolor='rgba(255,255,255,0.9)',
            font=dict(size=11)
        )
    ],
    height=800,
    margin=dict(l=0, r=0, t=120, b=20)
)

fig2.write_html('map_daily_filter.html')
print("  Saved: map_daily_filter.html")

# ============ VISUALIZATION 3: TIME PERIODS (Rush Hours, etc.) ============
print("[5/5] Creating time period visualization...")

# Define time periods
time_periods = {
    'Early Morning (4-7 AM)': list(range(4, 7)),
    'Morning Rush (7-10 AM)': list(range(7, 10)),
    'Midday (10 AM-3 PM)': list(range(10, 15)),
    'Evening Rush (3-7 PM)': list(range(15, 19)),
    'Evening (7-10 PM)': list(range(19, 22)),
    'Late Night (10 PM-4 AM)': list(range(22, 24)) + list(range(0, 4)),
}

fig3 = go.Figure()

for period_name, hours in time_periods.items():
    period_data = hourly_counts[hourly_counts['pickup_hour'].isin(hours)].groupby(
        ['PULocationID', 'Zone', 'Borough', 'latitude', 'longitude']
    )['trips'].sum().reset_index()

    max_trips = period_data['trips'].max() if len(period_data) > 0 else 1

    fig3.add_trace(go.Scattermap(
        lat=period_data['latitude'],
        lon=period_data['longitude'],
        mode='markers',
        marker=dict(
            size=np.clip(period_data['trips'] / max_trips * 45 + 5, 5, 55),
            color=period_data['trips'],
            colorscale='Plasma',
            cmin=0,
            cmax=period_data['trips'].quantile(0.95),
            opacity=0.8,
            colorbar=dict(title='Trips', tickformat=',d') if period_name == 'Morning Rush (7-10 AM)' else None,
            showscale=(period_name == 'Morning Rush (7-10 AM)')
        ),
        text=period_data.apply(
            lambda r: f"<b>{r['Zone']}</b><br>{r['Borough']}<br>Period: {period_name}<br>Trips: {r['trips']:,}",
            axis=1
        ),
        hoverinfo='text',
        visible=(period_name == 'Morning Rush (7-10 AM)'),
        name=period_name
    ))

# Time period buttons
period_buttons = []
for i, period_name in enumerate(time_periods.keys()):
    visibility = [j == i for j in range(len(time_periods))]
    # Shorter label
    short_label = period_name.split('(')[0].strip()
    period_buttons.append(dict(
        label=short_label,
        method='update',
        args=[{'visible': visibility}]
    ))

fig3.update_layout(
    title=dict(
        text='<b>NYC Taxi Activity by Time Period</b><br><sup>Compare rush hours vs late night</sup>',
        x=0.5,
        font=dict(size=18)
    ),
    map=dict(
        style='carto-darkmatter',
        center=dict(lat=40.7580, lon=-73.9855),
        zoom=11
    ),
    updatemenus=[
        dict(
            type='buttons',
            active=1,  # Morning Rush default
            buttons=period_buttons,
            direction='right',
            showactive=True,
            x=0.5,
            xanchor='center',
            y=1.12,
            yanchor='top',
            bgcolor='rgba(255,255,255,0.9)',
            font=dict(size=11)
        ),
        dict(
            type='dropdown',
            active=0,
            buttons=zoom_buttons,
            direction='down',
            showactive=True,
            x=0.01,
            xanchor='left',
            y=0.99,
            yanchor='top',
            bgcolor='rgba(255,255,255,0.9)',
            font=dict(size=11)
        )
    ],
    height=800,
    margin=dict(l=0, r=0, t=120, b=20)
)

fig3.write_html('map_time_periods.html')
print("  Saved: map_time_periods.html")

# ============ VISUALIZATION 4: ANIMATED HOURLY HEATMAP ============
print("\n[BONUS] Creating animated 24-hour cycle...")

# Prepare animation frames
frames = []
for hour in range(24):
    hour_data = hourly_counts[hourly_counts['pickup_hour'] == hour].copy()

    frames.append(go.Frame(
        data=[go.Scattermap(
            lat=hour_data['latitude'],
            lon=hour_data['longitude'],
            mode='markers',
            marker=dict(
                size=np.clip(hour_data['trips'] / hour_data['trips'].max() * 40 + 5, 5, 50),
                color=hour_data['trips'],
                colorscale='Turbo',
                cmin=0,
                cmax=hourly_counts['trips'].quantile(0.95),
                opacity=0.75
            ),
            text=hour_data.apply(
                lambda r: f"<b>{r['Zone']}</b><br>{r['Borough']}<br>Trips: {r['trips']:,}",
                axis=1
            ),
            hoverinfo='text'
        )],
        name=str(hour),
        layout=go.Layout(title_text=f'<b>NYC Taxi Activity - {hour_labels[hour]}</b>')
    ))

# Initial data (8 AM)
initial_hour = 8
initial_data = hourly_counts[hourly_counts['pickup_hour'] == initial_hour].copy()

fig4 = go.Figure(
    data=[go.Scattermap(
        lat=initial_data['latitude'],
        lon=initial_data['longitude'],
        mode='markers',
        marker=dict(
            size=np.clip(initial_data['trips'] / initial_data['trips'].max() * 40 + 5, 5, 50),
            color=initial_data['trips'],
            colorscale='Turbo',
            cmin=0,
            cmax=hourly_counts['trips'].quantile(0.95),
            opacity=0.75,
            colorbar=dict(title='Trips', tickformat=',d')
        ),
        text=initial_data.apply(
            lambda r: f"<b>{r['Zone']}</b><br>{r['Borough']}<br>Trips: {r['trips']:,}",
            axis=1
        ),
        hoverinfo='text'
    )],
    frames=frames
)

# Animation controls
fig4.update_layout(
    title=dict(
        text=f'<b>NYC Taxi Activity - {hour_labels[initial_hour]}</b><br><sup>Press Play to see 24-hour cycle</sup>',
        x=0.5,
        font=dict(size=18)
    ),
    map=dict(
        style='carto-darkmatter',
        center=dict(lat=40.7580, lon=-73.9855),
        zoom=11
    ),
    updatemenus=[
        dict(
            type='buttons',
            showactive=False,
            y=1.12,
            x=0.1,
            xanchor='right',
            yanchor='top',
            buttons=[
                dict(
                    label='▶ Play',
                    method='animate',
                    args=[None, dict(
                        frame=dict(duration=500, redraw=True),
                        fromcurrent=True,
                        mode='immediate'
                    )]
                ),
                dict(
                    label='⏸ Pause',
                    method='animate',
                    args=[[None], dict(
                        frame=dict(duration=0, redraw=False),
                        mode='immediate'
                    )]
                )
            ]
        ),
        dict(
            type='dropdown',
            active=1,
            buttons=zoom_buttons,
            direction='down',
            showactive=True,
            x=0.01,
            xanchor='left',
            y=0.99,
            yanchor='top',
            bgcolor='rgba(255,255,255,0.9)',
            font=dict(size=11)
        )
    ],
    sliders=[dict(
        active=initial_hour,
        yanchor='top',
        xanchor='left',
        currentvalue=dict(
            prefix='Hour: ',
            visible=True,
            xanchor='center',
            font=dict(size=14)
        ),
        pad=dict(b=10, t=60),
        len=0.9,
        x=0.05,
        steps=[dict(
            args=[[str(h)], dict(
                frame=dict(duration=300, redraw=True),
                mode='immediate'
            )],
            label=hour_labels[h],
            method='animate'
        ) for h in range(24)]
    )],
    height=850,
    margin=dict(l=0, r=0, t=120, b=100)
)

fig4.write_html('map_animated_24hr.html')
print("  Saved: map_animated_24hr.html")

# ============ SUMMARY ============
print("\n" + "="*60)
print("TIME-FILTERED VISUALIZATIONS CREATED")
print("="*60)
print("""
  1. map_hourly_filter.html   - Filter by hour (0-23) with slider
  2. map_daily_filter.html    - Filter by day of week (Mon-Sun)
  3. map_time_periods.html    - Rush hours, midday, late night
  4. map_animated_24hr.html   - Animated 24-hour cycle (Play/Pause)

All maps include:
  - Zoom dropdown (NYC, Manhattan, Midtown, JFK, etc.)
  - Scroll to zoom
  - Click and drag to pan
  - Hover for zone details
""")
print("="*60)

# Print some stats
print("\nTRIP PATTERNS:")
hourly_totals = trips.groupby('pickup_hour').size()
print(f"  Peak hour: {hour_labels[hourly_totals.idxmax()]} ({hourly_totals.max():,} trips)")
print(f"  Quietest hour: {hour_labels[hourly_totals.idxmin()]} ({hourly_totals.min():,} trips)")

daily_totals = trips.groupby('pickup_dayofweek').size()
print(f"  Busiest day: {day_names[daily_totals.idxmax()]} ({daily_totals.max():,} trips)")
print(f"  Quietest day: {day_names[daily_totals.idxmin()]} ({daily_totals.min():,} trips)")
