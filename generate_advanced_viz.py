"""
Advanced NYC Taxi Visualizations:
1. Origin-Destination Flow Map (arcs)
2. Multi-Filter Dashboard (hour + fare + borough)
3. Revenue Heatmap
"""
import pandas as pd
import numpy as np
import geopandas as gpd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json

print("="*70)
print("ADVANCED NYC TAXI VISUALIZATIONS")
print("="*70)

# ============ LOAD AND PREPARE DATA ============
print("\n[1/6] Loading and preparing data...")

# Load shapefile and convert coordinates
zones_geo = gpd.read_file('taxi_zones/taxi_zones.shp')
zones_geo = zones_geo.to_crs(epsg=4326)
zones_geo['longitude'] = zones_geo.geometry.centroid.x
zones_geo['latitude'] = zones_geo.geometry.centroid.y

# Load zone info
taxi_zones = pd.read_csv('taxi_zones_id.csv')
zone_info = zones_geo[['LocationID', 'longitude', 'latitude']].merge(
    taxi_zones[['LocationID', 'Borough', 'Zone']],
    on='LocationID',
    how='left'
)
zone_info = zone_info[zone_info['Borough'] != 'Unknown']

# Create lookup dictionaries (drop duplicates first)
zone_info_unique = zone_info.drop_duplicates(subset='LocationID')
zone_coords = zone_info_unique.set_index('LocationID')[['longitude', 'latitude', 'Zone', 'Borough']].to_dict('index')

# Load trip data
trips = pd.read_parquet('yellow_tripdata_2019-12.parquet')
print(f"  Loaded {len(trips):,} trips")

# Add derived columns
trips['pickup_hour'] = trips['tpep_pickup_datetime'].dt.hour
trips['fare_amount'] = trips['fare_amount'].fillna(0).clip(lower=0)
trips['total_amount'] = trips['total_amount'].fillna(0).clip(lower=0)

# Fare bins
fare_bins = [0, 10, 20, 30, 50, 100, 9999]
fare_labels = ['$0-10', '$10-20', '$20-30', '$30-50', '$50-100', '$100+']
trips['fare_bin'] = pd.cut(trips['fare_amount'], bins=fare_bins, labels=fare_labels, right=False)

print(f"  Data prepared successfully")

# ============ 1. ORIGIN-DESTINATION FLOW MAP ============
print("\n[2/6] Creating Origin-Destination Flow Map...")

# Aggregate OD pairs
od_pairs = trips.groupby(['PULocationID', 'DOLocationID']).agg({
    'VendorID': 'count',
    'total_amount': 'sum'
}).reset_index()
od_pairs.columns = ['origin', 'destination', 'trip_count', 'total_revenue']

# Filter to top routes (too many pairs otherwise)
top_od = od_pairs.nlargest(200, 'trip_count').copy()

# Add coordinates
def get_coord(loc_id, coord_type):
    if loc_id in zone_coords:
        return zone_coords[loc_id][coord_type]
    return None

top_od['origin_lon'] = top_od['origin'].apply(lambda x: get_coord(x, 'longitude'))
top_od['origin_lat'] = top_od['origin'].apply(lambda x: get_coord(x, 'latitude'))
top_od['dest_lon'] = top_od['destination'].apply(lambda x: get_coord(x, 'longitude'))
top_od['dest_lat'] = top_od['destination'].apply(lambda x: get_coord(x, 'latitude'))
top_od['origin_zone'] = top_od['origin'].apply(lambda x: get_coord(x, 'Zone'))
top_od['dest_zone'] = top_od['destination'].apply(lambda x: get_coord(x, 'Zone'))

# Remove rows with missing coordinates
top_od = top_od.dropna()

# Remove self-loops (same origin and destination)
top_od = top_od[top_od['origin'] != top_od['destination']]

print(f"  Top {len(top_od)} OD pairs prepared")

# Create flow lines with curvature
fig_od = go.Figure()

# Normalize for line width
max_trips = top_od['trip_count'].max()
min_trips = top_od['trip_count'].min()

# Color scale based on trip count
top_od['color_val'] = (top_od['trip_count'] - min_trips) / (max_trips - min_trips)

# Add flow lines
for _, row in top_od.iterrows():
    # Create curved line using bezier-like points
    lon1, lat1 = row['origin_lon'], row['origin_lat']
    lon2, lat2 = row['dest_lon'], row['dest_lat']

    # Calculate midpoint with offset for curve
    mid_lon = (lon1 + lon2) / 2
    mid_lat = (lat1 + lat2) / 2

    # Add perpendicular offset for curve effect
    dx = lon2 - lon1
    dy = lat2 - lat1
    dist = np.sqrt(dx**2 + dy**2)
    offset = dist * 0.15  # Curve amount

    # Perpendicular offset
    mid_lon_curved = mid_lon - dy/dist * offset if dist > 0 else mid_lon
    mid_lat_curved = mid_lat + dx/dist * offset if dist > 0 else mid_lat

    # Create smooth curve with multiple points
    t = np.linspace(0, 1, 20)
    curve_lon = (1-t)**2 * lon1 + 2*(1-t)*t * mid_lon_curved + t**2 * lon2
    curve_lat = (1-t)**2 * lat1 + 2*(1-t)*t * mid_lat_curved + t**2 * lat2

    # Line width based on trip count
    width = 1 + (row['trip_count'] / max_trips) * 6

    # Color based on trip count (yellow to red)
    color_intensity = row['color_val']
    r = int(255)
    g = int(255 * (1 - color_intensity * 0.7))
    b = int(100 * (1 - color_intensity))
    color = f'rgba({r},{g},{b},0.6)'

    fig_od.add_trace(go.Scattermapbox(
        lon=curve_lon,
        lat=curve_lat,
        mode='lines',
        line=dict(width=width, color=color),
        hoverinfo='text',
        text=f"<b>{row['origin_zone']}</b> → <b>{row['dest_zone']}</b><br>Trips: {row['trip_count']:,}<br>Revenue: ${row['total_revenue']:,.0f}",
        showlegend=False
    ))

# Add origin points
origins = top_od.groupby('origin').agg({
    'trip_count': 'sum',
    'origin_lon': 'first',
    'origin_lat': 'first',
    'origin_zone': 'first'
}).reset_index()

fig_od.add_trace(go.Scattermapbox(
    lon=origins['origin_lon'],
    lat=origins['origin_lat'],
    mode='markers',
    marker=dict(
        size=10,
        color='#00ff88',
        opacity=0.9
    ),
    text=[f"<b>{z}</b><br>Outgoing trips: {t:,}" for z, t in zip(origins['origin_zone'], origins['trip_count'])],
    hoverinfo='text',
    name='Origins'
))

# Add destination points
dests = top_od.groupby('destination').agg({
    'trip_count': 'sum',
    'dest_lon': 'first',
    'dest_lat': 'first',
    'dest_zone': 'first'
}).reset_index()

fig_od.add_trace(go.Scattermapbox(
    lon=dests['dest_lon'],
    lat=dests['dest_lat'],
    mode='markers',
    marker=dict(
        size=10,
        color='#ff6b6b',
        opacity=0.9
    ),
    text=[f"<b>{z}</b><br>Incoming trips: {t:,}" for z, t in zip(dests['dest_zone'], dests['trip_count'])],
    hoverinfo='text',
    name='Destinations'
))

fig_od.update_layout(
    title=dict(
        text='<b>NYC Taxi Flow: Top 200 Routes</b><br><sup>Green = Origins | Red = Destinations | Line thickness = Trip volume</sup>',
        x=0.5,
        font=dict(size=20, color='white')
    ),
    mapbox=dict(
        style='carto-darkmatter',
        center=dict(lat=40.75, lon=-73.98),
        zoom=11
    ),
    legend=dict(
        yanchor='top',
        y=0.99,
        xanchor='left',
        x=0.01,
        bgcolor='rgba(0,0,0,0.7)',
        font=dict(color='white')
    ),
    height=800,
    margin=dict(l=0, r=0, t=80, b=0),
    paper_bgcolor='#1a1a1a'
)

fig_od.write_html('map_od_flow.html')
print("  Saved: map_od_flow.html")

# ============ 2. MULTI-FILTER DASHBOARD ============
print("\n[3/6] Creating Multi-Filter Dashboard...")

# Pre-aggregate data for all combinations
print("  Aggregating data for all filter combinations...")

# Aggregate by location, hour, fare_bin, and borough
agg_data = trips.groupby(['PULocationID', 'pickup_hour', 'fare_bin'], observed=True).agg({
    'VendorID': 'count',
    'total_amount': 'sum',
    'fare_amount': 'mean'
}).reset_index()
agg_data.columns = ['LocationID', 'hour', 'fare_bin', 'trips', 'revenue', 'avg_fare']

# Merge with zone info
agg_data = agg_data.merge(zone_info, on='LocationID', how='inner')

# Create the dashboard figure
fig_dash = go.Figure()

# Hour labels
hour_labels = ['12 AM', '1 AM', '2 AM', '3 AM', '4 AM', '5 AM',
               '6 AM', '7 AM', '8 AM', '9 AM', '10 AM', '11 AM',
               '12 PM', '1 PM', '2 PM', '3 PM', '4 PM', '5 PM',
               '6 PM', '7 PM', '8 PM', '9 PM', '10 PM', '11 PM']

boroughs = ['All', 'Manhattan', 'Brooklyn', 'Queens', 'Bronx', 'Staten Island']

# For the dashboard, we'll create a simpler approach with dropdown menus
# Initial view: All boroughs, 8 AM, All fares
init_data = agg_data[(agg_data['hour'] == 8)].groupby(['LocationID', 'Zone', 'Borough', 'longitude', 'latitude']).agg({
    'trips': 'sum',
    'revenue': 'sum'
}).reset_index()

max_trips = init_data['trips'].quantile(0.95)

fig_dash.add_trace(go.Scattermapbox(
    lon=init_data['longitude'],
    lat=init_data['latitude'],
    mode='markers',
    marker=dict(
        size=(init_data['trips'] / init_data['trips'].max() * 35 + 8).clip(8, 50),
        color=init_data['trips'],
        colorscale='YlOrRd',
        cmin=0,
        cmax=max_trips,
        opacity=0.85,
        showscale=True,
        colorbar=dict(title='Trips', tickformat=',d', x=1.02)
    ),
    text=[f"<b>{z}</b><br>{b}<br>Trips: {t:,}<br>Revenue: ${r:,.0f}"
          for z, b, t, r in zip(init_data['Zone'], init_data['Borough'], init_data['trips'], init_data['revenue'])],
    hoverinfo='text'
))

# Create hour slider steps
hour_steps = []
for hour in range(24):
    hour_data = agg_data[agg_data['hour'] == hour].groupby(['LocationID', 'Zone', 'Borough', 'longitude', 'latitude']).agg({
        'trips': 'sum', 'revenue': 'sum'
    }).reset_index()

    step = dict(
        method='update',
        args=[{
            'lon': [hour_data['longitude']],
            'lat': [hour_data['latitude']],
            'marker.size': [(hour_data['trips'] / hour_data['trips'].max() * 35 + 8).clip(8, 50)],
            'marker.color': [hour_data['trips']],
            'text': [[f"<b>{z}</b><br>{b}<br>Trips: {t:,}<br>Revenue: ${r:,.0f}"
                      for z, b, t, r in zip(hour_data['Zone'], hour_data['Borough'], hour_data['trips'], hour_data['revenue'])]]
        }],
        label=hour_labels[hour]
    )
    hour_steps.append(step)

# Borough filter buttons
borough_buttons = []
for borough in boroughs:
    if borough == 'All':
        filtered = agg_data[agg_data['hour'] == 8].groupby(['LocationID', 'Zone', 'Borough', 'longitude', 'latitude']).agg({
            'trips': 'sum', 'revenue': 'sum'
        }).reset_index()
    else:
        filtered = agg_data[(agg_data['hour'] == 8) & (agg_data['Borough'] == borough)].groupby(['LocationID', 'Zone', 'Borough', 'longitude', 'latitude']).agg({
            'trips': 'sum', 'revenue': 'sum'
        }).reset_index()

    if len(filtered) == 0:
        filtered = pd.DataFrame({'longitude': [], 'latitude': [], 'trips': [], 'Zone': [], 'Borough': [], 'revenue': []})

    borough_buttons.append(dict(
        method='update',
        args=[{
            'lon': [filtered['longitude'] if len(filtered) > 0 else []],
            'lat': [filtered['latitude'] if len(filtered) > 0 else []],
            'marker.size': [(filtered['trips'] / filtered['trips'].max() * 35 + 8).clip(8, 50) if len(filtered) > 0 else []],
            'marker.color': [filtered['trips'] if len(filtered) > 0 else []],
            'text': [[f"<b>{z}</b><br>{b}<br>Trips: {t:,}<br>Revenue: ${r:,.0f}"
                      for z, b, t, r in zip(filtered['Zone'], filtered['Borough'], filtered['trips'], filtered['revenue'])] if len(filtered) > 0 else []]
        }],
        label=borough
    ))

# Fare filter buttons
fare_buttons = []
fare_options = ['All Fares'] + list(fare_labels)
for fare in fare_options:
    if fare == 'All Fares':
        filtered = agg_data[agg_data['hour'] == 8].groupby(['LocationID', 'Zone', 'Borough', 'longitude', 'latitude']).agg({
            'trips': 'sum', 'revenue': 'sum'
        }).reset_index()
    else:
        filtered = agg_data[(agg_data['hour'] == 8) & (agg_data['fare_bin'] == fare)].groupby(['LocationID', 'Zone', 'Borough', 'longitude', 'latitude']).agg({
            'trips': 'sum', 'revenue': 'sum'
        }).reset_index()

    if len(filtered) == 0:
        filtered = pd.DataFrame({'longitude': [], 'latitude': [], 'trips': [], 'Zone': [], 'Borough': [], 'revenue': []})

    fare_buttons.append(dict(
        method='update',
        args=[{
            'lon': [filtered['longitude'] if len(filtered) > 0 else []],
            'lat': [filtered['latitude'] if len(filtered) > 0 else []],
            'marker.size': [(filtered['trips'] / filtered['trips'].max() * 35 + 8).clip(8, 50) if len(filtered) > 0 else []],
            'marker.color': [filtered['trips'] if len(filtered) > 0 else []],
            'text': [[f"<b>{z}</b><br>{b}<br>Trips: {t:,}<br>Revenue: ${r:,.0f}"
                      for z, b, t, r in zip(filtered['Zone'], filtered['Borough'], filtered['trips'], filtered['revenue'])] if len(filtered) > 0 else []]
        }],
        label=fare
    ))

fig_dash.update_layout(
    title=dict(
        text='<b>NYC Taxi Dashboard</b><br><sup>Filter by Hour (slider) | Borough (top buttons) | Fare (right buttons)</sup>',
        x=0.5,
        font=dict(size=20)
    ),
    mapbox=dict(
        style='carto-positron',
        center=dict(lat=40.75, lon=-73.98),
        zoom=10.5
    ),
    updatemenus=[
        # Borough buttons (top)
        dict(
            type='buttons',
            direction='right',
            active=0,
            x=0.5,
            xanchor='center',
            y=1.12,
            yanchor='top',
            buttons=borough_buttons,
            bgcolor='rgba(255,255,255,0.9)',
            font=dict(size=11),
            pad=dict(r=5, t=5)
        ),
        # Fare buttons (right side)
        dict(
            type='buttons',
            direction='down',
            active=0,
            x=1.01,
            xanchor='left',
            y=0.8,
            yanchor='top',
            buttons=fare_buttons,
            bgcolor='rgba(255,255,255,0.9)',
            font=dict(size=10),
            pad=dict(r=5, t=5)
        )
    ],
    sliders=[dict(
        active=8,
        currentvalue=dict(
            prefix='Hour: ',
            visible=True,
            xanchor='center',
            font=dict(size=16)
        ),
        pad=dict(t=50, b=20),
        len=0.75,
        x=0.1,
        y=0,
        steps=hour_steps,
        bgcolor='#ddd',
        activebgcolor='#FF6B6B',
        font=dict(size=10)
    )],
    height=850,
    margin=dict(l=0, r=100, t=130, b=100),
    annotations=[
        dict(
            text="<b>Borough:</b>",
            x=0.1,
            y=1.12,
            xref='paper',
            yref='paper',
            showarrow=False,
            font=dict(size=12)
        ),
        dict(
            text="<b>Fare:</b>",
            x=1.01,
            y=0.88,
            xref='paper',
            yref='paper',
            showarrow=False,
            font=dict(size=12)
        )
    ]
)

fig_dash.write_html('map_dashboard.html')
print("  Saved: map_dashboard.html")

# ============ 3. REVENUE HEATMAP ============
print("\n[4/6] Creating Revenue Heatmap...")

# Aggregate revenue by zone
revenue_data = trips.groupby('PULocationID').agg({
    'total_amount': 'sum',
    'fare_amount': 'sum',
    'tip_amount': 'sum',
    'VendorID': 'count'
}).reset_index()
revenue_data.columns = ['LocationID', 'total_revenue', 'fare_revenue', 'tip_revenue', 'trip_count']

# Calculate averages
revenue_data['avg_fare'] = revenue_data['fare_revenue'] / revenue_data['trip_count']
revenue_data['avg_tip'] = revenue_data['tip_revenue'] / revenue_data['trip_count']
revenue_data['avg_total'] = revenue_data['total_revenue'] / revenue_data['trip_count']

# Merge with zone info
revenue_data = revenue_data.merge(zone_info, on='LocationID', how='inner')

print(f"  Total revenue: ${revenue_data['total_revenue'].sum():,.0f}")
print(f"  Top zone: {revenue_data.loc[revenue_data['total_revenue'].idxmax(), 'Zone']} (${revenue_data['total_revenue'].max():,.0f})")

# Create revenue figure with multiple views
fig_rev = go.Figure()

# Trace 1: Total Revenue
fig_rev.add_trace(go.Scattermapbox(
    lon=revenue_data['longitude'],
    lat=revenue_data['latitude'],
    mode='markers',
    marker=dict(
        size=(revenue_data['total_revenue'] / revenue_data['total_revenue'].max() * 40 + 8).clip(8, 55),
        color=revenue_data['total_revenue'],
        colorscale='Greens',
        cmin=0,
        cmax=revenue_data['total_revenue'].quantile(0.95),
        opacity=0.85,
        showscale=True,
        colorbar=dict(title='Revenue ($)', tickformat='$,.0f', x=1.02)
    ),
    text=[f"<b>{z}</b><br>{b}<br>Total Revenue: ${tr:,.0f}<br>Trips: {tc:,}<br>Avg per trip: ${at:.2f}"
          for z, b, tr, tc, at in zip(revenue_data['Zone'], revenue_data['Borough'],
                                       revenue_data['total_revenue'], revenue_data['trip_count'],
                                       revenue_data['avg_total'])],
    hoverinfo='text',
    name='Total Revenue',
    visible=True
))

# Trace 2: Average Fare
fig_rev.add_trace(go.Scattermapbox(
    lon=revenue_data['longitude'],
    lat=revenue_data['latitude'],
    mode='markers',
    marker=dict(
        size=(revenue_data['trip_count'] / revenue_data['trip_count'].max() * 35 + 8).clip(8, 45),
        color=revenue_data['avg_fare'],
        colorscale='RdYlGn_r',
        cmin=5,
        cmax=35,
        opacity=0.85,
        showscale=True,
        colorbar=dict(title='Avg Fare ($)', tickprefix='$', x=1.02)
    ),
    text=[f"<b>{z}</b><br>{b}<br>Avg Fare: ${af:.2f}<br>Trips: {tc:,}"
          for z, b, af, tc in zip(revenue_data['Zone'], revenue_data['Borough'],
                                   revenue_data['avg_fare'], revenue_data['trip_count'])],
    hoverinfo='text',
    name='Average Fare',
    visible=False
))

# Trace 3: Tip Amount
fig_rev.add_trace(go.Scattermapbox(
    lon=revenue_data['longitude'],
    lat=revenue_data['latitude'],
    mode='markers',
    marker=dict(
        size=(revenue_data['trip_count'] / revenue_data['trip_count'].max() * 35 + 8).clip(8, 45),
        color=revenue_data['avg_tip'],
        colorscale='Blues',
        cmin=0,
        cmax=revenue_data['avg_tip'].quantile(0.95),
        opacity=0.85,
        showscale=True,
        colorbar=dict(title='Avg Tip ($)', tickprefix='$', x=1.02)
    ),
    text=[f"<b>{z}</b><br>{b}<br>Avg Tip: ${at:.2f}<br>Trips: {tc:,}"
          for z, b, at, tc in zip(revenue_data['Zone'], revenue_data['Borough'],
                                   revenue_data['avg_tip'], revenue_data['trip_count'])],
    hoverinfo='text',
    name='Average Tip',
    visible=False
))

# Trace 4: Revenue per Trip (efficiency)
revenue_data['revenue_efficiency'] = revenue_data['total_revenue'] / revenue_data['trip_count']
fig_rev.add_trace(go.Scattermapbox(
    lon=revenue_data['longitude'],
    lat=revenue_data['latitude'],
    mode='markers',
    marker=dict(
        size=(revenue_data['trip_count'] / revenue_data['trip_count'].max() * 35 + 8).clip(8, 45),
        color=revenue_data['revenue_efficiency'],
        colorscale='Plasma',
        cmin=10,
        cmax=revenue_data['revenue_efficiency'].quantile(0.95),
        opacity=0.85,
        showscale=True,
        colorbar=dict(title='$/Trip', tickprefix='$', x=1.02)
    ),
    text=[f"<b>{z}</b><br>{b}<br>Avg Revenue/Trip: ${re:.2f}<br>Total Revenue: ${tr:,.0f}<br>Trips: {tc:,}"
          for z, b, re, tr, tc in zip(revenue_data['Zone'], revenue_data['Borough'],
                                       revenue_data['revenue_efficiency'], revenue_data['total_revenue'],
                                       revenue_data['trip_count'])],
    hoverinfo='text',
    name='Revenue/Trip',
    visible=False
))

# Metric buttons
metric_buttons = [
    dict(label='Total Revenue', method='update',
         args=[{'visible': [True, False, False, False]},
               {'title.text': '<b>Total Revenue by Zone</b><br><sup>Size = Revenue amount | Color intensity = Revenue</sup>'}]),
    dict(label='Average Fare', method='update',
         args=[{'visible': [False, True, False, False]},
               {'title.text': '<b>Average Fare by Zone</b><br><sup>Red = High fares (airports, long trips) | Green = Low fares</sup>'}]),
    dict(label='Average Tip', method='update',
         args=[{'visible': [False, False, True, False]},
               {'title.text': '<b>Average Tip by Zone</b><br><sup>Which zones tip the best?</sup>'}]),
    dict(label='Revenue/Trip', method='update',
         args=[{'visible': [False, False, False, True]},
               {'title.text': '<b>Revenue Efficiency by Zone</b><br><sup>Average revenue per trip - find the lucrative zones</sup>'}])
]

fig_rev.update_layout(
    title=dict(
        text='<b>Total Revenue by Zone</b><br><sup>Size = Revenue amount | Color intensity = Revenue</sup>',
        x=0.5,
        font=dict(size=20)
    ),
    mapbox=dict(
        style='carto-darkmatter',
        center=dict(lat=40.75, lon=-73.98),
        zoom=10.5
    ),
    updatemenus=[
        dict(
            type='buttons',
            direction='right',
            active=0,
            x=0.5,
            xanchor='center',
            y=1.13,
            yanchor='top',
            buttons=metric_buttons,
            bgcolor='rgba(255,255,255,0.9)',
            font=dict(size=12),
            pad=dict(r=10, t=10)
        )
    ],
    legend=dict(
        yanchor='top',
        y=0.99,
        xanchor='left',
        x=0.01,
        bgcolor='rgba(0,0,0,0.7)',
        font=dict(color='white')
    ),
    height=800,
    margin=dict(l=0, r=0, t=100, b=0),
    paper_bgcolor='#1a1a1a'
)

fig_rev.write_html('map_revenue.html')
print("  Saved: map_revenue.html")

# ============ BONUS: TOP ROUTES TABLE ============
print("\n[5/6] Creating Top Routes Summary...")

# Get top 20 routes with details
top_routes = od_pairs.nlargest(20, 'trip_count').copy()
top_routes['origin_zone'] = top_routes['origin'].apply(lambda x: zone_coords.get(x, {}).get('Zone', 'Unknown'))
top_routes['dest_zone'] = top_routes['destination'].apply(lambda x: zone_coords.get(x, {}).get('Zone', 'Unknown'))
top_routes['avg_revenue'] = top_routes['total_revenue'] / top_routes['trip_count']

print("\n  TOP 20 ROUTES:")
print("  " + "-"*80)
for i, row in top_routes.iterrows():
    print(f"  {row['origin_zone'][:25]:<25} -> {row['dest_zone'][:25]:<25} | {row['trip_count']:>8,} trips | ${row['avg_revenue']:>6.2f}/trip")

# ============ REVENUE SUMMARY ============
print("\n[6/6] Revenue Statistics...")

top_revenue = revenue_data.nlargest(10, 'total_revenue')
print("\n  TOP 10 REVENUE ZONES:")
print("  " + "-"*70)
for _, row in top_revenue.iterrows():
    print(f"  {row['Zone'][:35]:<35} | ${row['total_revenue']:>12,.0f} | {row['trip_count']:>8,} trips")

print(f"\n  Total December 2019 Revenue: ${revenue_data['total_revenue'].sum():,.0f}")
print(f"  Average fare: ${trips['fare_amount'].mean():.2f}")
print(f"  Average tip: ${trips['tip_amount'].mean():.2f}")

# ============ SUMMARY ============
print("\n" + "="*70)
print("ADVANCED VISUALIZATIONS CREATED")
print("="*70)
print("""
  1. map_od_flow.html     - Origin-Destination flow map
                            - Curved lines show trip routes
                            - Line thickness = trip volume
                            - Green dots = origins, Red dots = destinations

  2. map_dashboard.html   - Multi-filter dashboard
                            - Hour slider (12 AM - 11 PM)
                            - Borough buttons (All, Manhattan, Brooklyn, etc.)
                            - Fare buttons ($0-10, $10-20, etc.)

  3. map_revenue.html     - Revenue heatmap
                            - Toggle: Total Revenue / Avg Fare / Avg Tip / Revenue per Trip
                            - Find the most lucrative pickup zones

Controls:
  - Click buttons to filter
  - Drag sliders to change time
  - Scroll to zoom, drag to pan
  - Hover for detailed info
""")
print("="*70)
