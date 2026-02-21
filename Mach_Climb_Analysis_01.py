
# This script plots the FL240 to Cruise climb of collected
# flight data, sorted by flight corridor and aircraft type

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from geopy.distance import geodesic

# Flight data folder path C:\Users\kythr\Desktop\SortedData\SomewhereToSomewhere
base_dir = Path(r"C:\Users\kythr\Desktop\SortedData\Syd to Melb")

# ICAO24 codes CSV path for aircraft type and engine config
icao24_csv = Path(r"C:\Users\kythr\Desktop\icao24_codes.csv")

# Altitude range for analysis (7315m = FL240, 10000m = ~FL328)
MIN_ALTITUDE = 7315  # FL240 (24000ft)
MAX_ALTITUDE = 10000  # Approximate cruise altitude (~33000ft)

def calculate_distance(df):
    # Calculate distance travelled from latitude and longitude in metres
    
    distances = [0]
    for i in range(1, len(df)):
        lat1, lon1 = df.iloc[i-1]['lat'], df.iloc[i-1]['lon']
        lat2, lon2 = df.iloc[i]['lat'], df.iloc[i]['lon']
        
        if pd.isna(lat1) or pd.isna(lon1) or pd.isna(lat2) or pd.isna(lon2):
            distances.append(distances[-1])
        else:
            dist = geodesic((lat1, lon1), (lat2, lon2)).meters
            distances.append(distances[-1] + dist)
    
    return distances

def is_valid_flight(distance, altitude):
    # Check if a flight trajectory is valid (not an outlier)
    # Updated for 7315m-10000m altitude range (FL240 to cruise)
    # Very relaxed validation to minimize filtering - only exclude truly invalid data
    
    if len(distance) < 10 or len(altitude) < 10:
        return False
    
    altitude_diff = np.diff(altitude)
    max_altitude_gain = np.max(altitude) - np.min(altitude)
    total_distance = distance[-1] - distance[0]
    
    # Only filter extreme descents
    descent_ratio = np.sum(altitude_diff < -20) / len(altitude_diff)
    if descent_ratio > 0.35 or np.any(altitude_diff < -500):
        return False
    
    # Very wide altitude gain range - accommodate all variations
    if not (1000 <= max_altitude_gain <= 5000):
        return False
    
    # Very wide altitude range bounds
    if altitude[0] < 6500 or altitude[0] > 8000:  # Should start near 7315m (FL240)
        return False
    
    if altitude[-1] < 8500 or altitude[-1] > 11500:  # Should end near 10000m (cruise)
        return False
    
    # Very wide distance range
    if not (5000 <= total_distance <= 200000):  # 5-200km
        return False
    
    avg_climb_rate = max_altitude_gain / total_distance
    if not (0.002 <= avg_climb_rate <= 0.15):  # Very wide gradient range
        return False
    
    # More tolerance for altitude variability
    if np.std(altitude_diff) > 250:
        return False
    
    return True

def process_flight_data(csv_file):
    # Process a single flight CSV file and return distance and altitude data.
    # Extracts climb segment between 7315m (FL240) and 10000m (cruise)
    # Normalizes distance so that the 7315m point is at distance 0
    
    try:
        df = pd.read_csv(csv_file)
        
        if not all(col in df.columns for col in ['lat', 'lon', 'baroaltitude']):
            return None, None, "missing_columns"
        
        df = df.dropna(subset=['baroaltitude'])
        if len(df) == 0:
            return None, None, "no_data"
        
        # Use raw barometric altitude
        df['altitude'] = df['baroaltitude']
        
        # Find where altitude first reaches MIN_ALTITUDE (7315m)
        min_alt_mask = df['altitude'] >= MIN_ALTITUDE
        if not min_alt_mask.any():
            return None, None, "no_min_altitude_data"
        
        min_alt_idx = df[min_alt_mask].index[0]
        
        # Find where altitude first reaches MAX_ALTITUDE (10000m)
        max_alt_mask = df['altitude'] >= MAX_ALTITUDE
        if not max_alt_mask.any():
            return None, None, "no_max_altitude_data"
        
        max_alt_idx = df[max_alt_mask].index[0]
        
        # Extract segment between MIN and MAX altitude
        df_segment = df.loc[min_alt_idx:max_alt_idx].copy()
        
        if len(df_segment) < 10:
            return None, None, "insufficient_segment_data"
        
        # Calculate distance for the entire segment
        df_segment['distance'] = calculate_distance(df_segment)
        
        # Normalize distance so that the first point (at 7315m) is at distance 0
        distance_offset = df_segment['distance'].iloc[0]
        df_segment['distance'] = df_segment['distance'] - distance_offset
        
        distance = df_segment['distance'].values
        altitude = df_segment['altitude'].values
        
        if not is_valid_flight(distance, altitude):
            return distance, altitude, "outlier"
        
        return distance, altitude, "success"
    
    except Exception as e:
        print(f"Error processing {csv_file.name}: {e}")
        return None, None, "error"

def interpolate_to_common_grid(distance, altitude, common_distances):
    # Interpolate altitude values to a common distance grid
    
    valid_mask = (common_distances >= distance[0]) & (common_distances <= distance[-1])
    interpolated = np.full(len(common_distances), np.nan)
    interpolated[valid_mask] = np.interp(common_distances[valid_mask], distance, altitude)
    return interpolated

def main():
    # Process all flight data and create the visualisation
    
    print("Scanning for flight data...")
    print(f"Analyzing climb segment: {MIN_ALTITUDE}m (FL240) to {MAX_ALTITUDE}m (Cruise)")
    
    # Load aircraft type data from icao24_codes.csv
    print("Loading aircraft type information...")
    try:
        icao24_df = pd.read_csv(icao24_csv)
        # Create a mapping from icao24 to aircraft type
        icao24_to_aircraft = dict(zip(icao24_df['icao24'], icao24_df['aircraft']))
        print(f"Loaded {len(icao24_to_aircraft)} aircraft records")
    except Exception as e:
        print(f"Error loading icao24 codes: {e}")
        icao24_to_aircraft = {}
    
    # Colour map for different aircraft types
    aircraft_colours = {
        'A320': '#0173B2',    # Blue (Okabe-Ito)
        'A320n': '#56B4E9',   # Sky Blue/Cyan (Okabe-Ito)
        'A321': '#D55E00',    # Vermillion/Red-Orange (Okabe-Ito)
        'A321n': '#DE8F05',   # Orange (Okabe-Ito)
        'Unknown': '#999999'  # Grey
    }
    
    # Find all organised CSV files in all subdirectories
    organised_files = list(base_dir.rglob("*_organised.csv"))
    
    print(f"Found {len(organised_files)} organised files")
    
    if len(organised_files) == 0:
        print("No organised files found!")
        return
    
    # Create the figure
    plt.figure(figsize=(14, 8))
    
    # Process each flight and collect data for averaging
    successful_plots = 0
    filtered_outliers = 0
    other_errors = 0
    aircraft_type_counts = {}
    
    # Store all profiles grouped by aircraft type
    aircraft_profiles = {}
    
    for csv_file in organised_files:
        distance, altitude, status = process_flight_data(csv_file)
        
        if status == "success":
            # Extract icao24 code from filename (e.g., "7c045d_flight1_organised.csv" -> "7c045d")
            icao24_code = csv_file.stem.split('_')[0]
            
            # Get aircraft type from the mapping
            aircraft_type = icao24_to_aircraft.get(icao24_code, 'Unknown')
            
            # Get colour for this aircraft type
            colour = aircraft_colours.get(aircraft_type, aircraft_colours['Unknown'])
            
            # Plot individual flight with lower alpha
            plt.plot(distance, altitude, alpha=0.15, linewidth=0.5, color=colour)
            
            # Store profile for averaging
            if aircraft_type not in aircraft_profiles:
                aircraft_profiles[aircraft_type] = []
            aircraft_profiles[aircraft_type].append((distance, altitude))
            
            # Track aircraft type counts
            aircraft_type_counts[aircraft_type] = aircraft_type_counts.get(aircraft_type, 0) + 1
            
            successful_plots += 1
        elif status == "outlier":
            filtered_outliers += 1
        elif status in ["error", "missing_columns", "no_data", "no_climb_data"]:
            other_errors += 1
    
    print(f"Total files processed:      {len(organised_files)}")
    print(f"Successfully plotted:       {successful_plots}")
    print(f"Filtered as outliers:       {filtered_outliers}")
    print(f"Other errors/skipped:       {other_errors}")
    print(f"\nAircraft type breakdown:")
    for aircraft_type, count in sorted(aircraft_type_counts.items()):
        print(f"  {aircraft_type}: {count}")
    
    # Compute and plot averaged profiles with deviation
    print("\nComputing averaged profiles...")
    
    # Define a common distance grid for interpolation (0-120km range)
    common_distances = np.linspace(0, 120000, 2000)
    
    for aircraft_type, profiles in aircraft_profiles.items():
        if len(profiles) < 1:
            print(f"Skipping {aircraft_type}: insufficient data (n={len(profiles)})")
            continue
        
        print(f"Processing {aircraft_type}: {len(profiles)} flight(s)")
        
        # Interpolate all profiles to the common grid
        interpolated_profiles = []
        for distance, altitude in profiles:
            interpolated = interpolate_to_common_grid(distance, altitude, common_distances)
            interpolated_profiles.append(interpolated)
        
        # Compute statistics and apply smoothing
        interpolated_array = np.array(interpolated_profiles)
        valid_count = np.sum(~np.isnan(interpolated_array), axis=0)
        mean_altitude = np.nanmean(interpolated_array, axis=0)
        std_altitude = np.nanstd(interpolated_array, axis=0)
        
        # Apply smoothing using moving average
        window_size = 25
        mean_altitude_smooth = np.convolve(np.nan_to_num(mean_altitude, nan=0), 
                                          np.ones(window_size)/window_size, mode='same')
        mean_altitude_smooth[np.isnan(mean_altitude)] = np.nan
        
        # Only plot where we have sufficient data (at least 30% of flights)
        min_required = max(2, int(0.3 * len(profiles)))
        valid_mask = (valid_count >= min_required) & (~np.isnan(mean_altitude_smooth))
        
        colour = aircraft_colours.get(aircraft_type, aircraft_colours['Unknown'])
        
        # Plot averaged line with standard deviation band
        plt.plot(common_distances[valid_mask], mean_altitude_smooth[valid_mask], 
                color=colour, linewidth=3, alpha=1.0, label=f'{aircraft_type} (avg)')
        
        plt.fill_between(common_distances[valid_mask], 
                        mean_altitude_smooth[valid_mask] - std_altitude[valid_mask],
                        mean_altitude_smooth[valid_mask] + std_altitude[valid_mask],
                        color=colour, alpha=0.25, edgecolor='none')

    # Customise the plot
    plt.xlabel('Distance Travelled from FL240 (m)', fontsize=12)
    plt.ylabel('Altitude (m)', fontsize=12)
    plt.title(f'Climb Analysis (FL240 to Cruise): {base_dir.name} - Averaged by Aircraft Type', 
              fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.xlim(0, 120000)  # Limit x-axis to 120km
    plt.ylim(7100, 10300)   # Limit y-axis to show 7100-10300m range
    
    # Add reference lines at min and max altitude
    plt.axhline(y=MIN_ALTITUDE, color='green', linestyle='--', linewidth=1.5, 
                alpha=0.5, label=f'FL240 ({MIN_ALTITUDE}m)')
    plt.axhline(y=MAX_ALTITUDE, color='red', linestyle='--', linewidth=1.5, 
                alpha=0.5, label=f'Cruise ({MAX_ALTITUDE}m)')
    
    # Create legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='green', linestyle='--', linewidth=1.5, 
               label=f'FL240 ({MIN_ALTITUDE}m)'),
        Line2D([0], [0], color='red', linestyle='--', linewidth=1.5, 
               label=f'Cruise ({MAX_ALTITUDE}m)')
    ]
    for aircraft_type in sorted(aircraft_type_counts.keys()):
        if len(aircraft_profiles.get(aircraft_type, [])) >= 2:
            colour = aircraft_colours.get(aircraft_type, aircraft_colours['Unknown'])
            legend_elements.append(Line2D([0], [0], color=colour, linewidth=3, 
                                         label=f'{aircraft_type} (n={aircraft_type_counts[aircraft_type]})'))
    
    plt.legend(handles=legend_elements, loc='lower right')
    plt.tight_layout()
    
    # Save the figure
    output_filename = f"{base_dir.name.replace(' ', '_')}_FL240_to_Cruise_Climb_Averaged.png"
    output_file = Path(r"C:\Users\kythr\Desktop\Code") / output_filename
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Graph saved to: {output_file}")
    
    # Display the plot
    plt.show()

if __name__ == "__main__":
    main()
