
# This script plots the initial climb of collected A320 
# flight data, sorted by flight corridor and aircraft

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from geopy.distance import geodesic

# Flight data folder path C:\Users\kythr\Desktop\SortedData\SomewhereToSomewhere
base_dir = Path(r"C:\Users\kythr\Desktop\SortedData\Melb to Bris")

# ICAO24 codes CSV path for aircraft type and engine config
icao24_csv = Path(r"C:\Users\kythr\Desktop\icao24_codes.csv")

# Airport elevations in metres
AIRPORT_ELEVATIONS = {
    'YMML': 132,  # Melbourne
    'YSSY': 21,   # Sydney
    'YBBN': 4,    # Brisbane
}

# Map common airport names to ICAO codes
AIRPORT_NAME_TO_ICAO = {
    'Melb': 'YMML',
    'Syd': 'YSSY',
    'Bris': 'YBBN',
}

# Max altitude that I care about for this analysis (1524m = 5000ft)
MAX_ALTITUDE = 1524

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
    
    if len(distance) < 10 or len(altitude) < 10:
        return False
    
    altitude_diff = np.diff(altitude)
    max_altitude_gain = np.max(altitude) - np.min(altitude)
    total_distance = distance[-1] - distance[0]
    
    # Validate climb characteristics
    descent_ratio = np.sum(altitude_diff < -10) / len(altitude_diff)
    if descent_ratio > 0.15 or np.any(altitude_diff < -100):
        return False
    
    # Validate altitude gain and range
    if not (100 <= max_altitude_gain <= MAX_ALTITUDE * 1.2):
        return False
    
    if altitude[-1] < 350 or altitude[len(altitude) // 2] < 250 or altitude[len(altitude) // 2] > 1000:
        return False
    
    # Validate distance and climb rate
    if not (500 <= total_distance <= 30000):
        return False
    
    avg_climb_rate = max_altitude_gain / total_distance
    if not (0.01 <= avg_climb_rate <= 0.20):
        return False
    
    # Validate altitude consistency
    if np.std(altitude_diff) > 75:
        return False
    
    return True

def process_flight_data(csv_file, airport_elevation):
    # Process a single flight CSV file and return distance and altitude data.
    
    try:
        df = pd.read_csv(csv_file)
        
        if not all(col in df.columns for col in ['lat', 'lon', 'baroaltitude']):
            return None, None, "missing_columns"
        
        df = df.dropna(subset=['baroaltitude'])
        if len(df) == 0:
            return None, None, "no_data"
        
        # Normalise altitude to start from departure airport elevation
        df['normalised_altitude'] = (df['baroaltitude'] - df['baroaltitude'].iloc[0]) + airport_elevation
        
        # Find where climb begins (50m above airport elevation)
        climb_start_altitude = airport_elevation + 50
        climb_mask = df['normalised_altitude'] >= climb_start_altitude
        
        if not climb_mask.any():
            return None, None, "no_climb_data"
        
        climb_start_idx = df[climb_mask].index[0]
        df_climb = df.loc[climb_start_idx:].copy()
        
        if len(df_climb) < 10:
            return None, None, "insufficient_climb_data"
        
        # Extract data up to first point reaching MAX_ALTITUDE
        max_alt_reached = df_climb['normalised_altitude'] >= MAX_ALTITUDE
        if max_alt_reached.any():
            first_max_idx = df_climb[max_alt_reached].index[0]
            df_filtered = df_climb.loc[:first_max_idx].copy()
        else:
            df_filtered = df_climb.copy()
        
        if len(df_filtered) < 10:
            return None, None, "no_climb_data"
        
        df_filtered['distance'] = calculate_distance(df_filtered)
        distance = df_filtered['distance'].values
        altitude = df_filtered['normalised_altitude'].values
        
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
    
    # Determine departure airport from folder path
    folder_name = base_dir.name
    departure_airport = folder_name.split(' to ')[0] if ' to ' in folder_name else 'Melb'
    
    # Get airport ICAO code and elevation
    airport_icao = AIRPORT_NAME_TO_ICAO.get(departure_airport, 'YMML')
    airport_elevation = AIRPORT_ELEVATIONS.get(airport_icao, 132)
    
    print(f"Departure airport: {departure_airport} ({airport_icao}) - Elevation: {airport_elevation}m")
    
    # Load aircraft type data from icao24_codes.csv
    print("Loading aircraft type information...")
    try:
        icao24_df = pd.read_csv(icao24_csv)
        # Create a mapping from icao24 to aircraft type
        icao24_to_aircraft = dict(zip(icao24_df['icao24'], icao24_df['aircraft']))
        print(f"Loaded {len(icao24_to_aircraft)} aircraft records")
        
        # Filter to only A320 aircraft (excludes A320n)
        a320_icao24s = set(icao24_df[icao24_df['aircraft'] == 'A320']['icao24'])
        print(f"Filtered to {len(a320_icao24s)} A320 aircraft")
    except Exception as e:
        print(f"Error loading icao24 codes: {e}")
        icao24_to_aircraft = {}
        a320_icao24s = set()
    
    # Find all organised CSV files in all subdirectories
    organised_files = list(base_dir.rglob("*_organised.csv"))
    
    print(f"Found {len(organised_files)} organised files")
    
    if len(organised_files) == 0:
        print("No organised files found!")
        return
    
    # First pass: count flights per ICAO24 code
    print("Counting flights per ICAO24 code...")
    icao24_file_counts = {}
    for csv_file in organised_files:
        icao24_code = csv_file.stem.split('_')[0]
        if icao24_code in a320_icao24s:
            icao24_file_counts[icao24_code] = icao24_file_counts.get(icao24_code, 0) + 1
    
    # Filter to only ICAO24 codes with 5+ flights
    filtered_icao24s = {code for code, count in icao24_file_counts.items() if count >= 5}
    print(f"ICAO24 codes with 5+ flights: {len(filtered_icao24s)} out of {len(icao24_file_counts)}")
    
    # Generate a colormap for filtered ICAO24 codes
    import matplotlib.cm as cm
    unique_icao24s = sorted(filtered_icao24s)
    n_colors = len(unique_icao24s)
    colors = cm.tab20(np.linspace(0, 1, n_colors)) if n_colors <= 20 else cm.turbo(np.linspace(0, 1, n_colors))
    icao24_colours = dict(zip(unique_icao24s, colors))
    
    # Create the figure
    plt.figure(figsize=(14, 8))
    
    # Process each flight
    successful_plots = 0
    filtered_outliers = 0
    other_errors = 0
    icao24_counts = {}
    icao24_profiles = {}  # Store profiles for averaging
    
    for csv_file in organised_files:
        distance, altitude, status = process_flight_data(csv_file, airport_elevation)
        
        if status == "success":
            # Extract icao24 code from filename (e.g., "7c045d_flight1_organised.csv" -> "7c045d")
            icao24_code = csv_file.stem.split('_')[0]
            
            # Skip if not an A320 with 3+ flights
            if icao24_code not in filtered_icao24s:
                continue
            
            # Get colour for this ICAO24 code
            colour = icao24_colours.get(icao24_code, '#999999')
            
            # Apply smoothing to individual flight
            window_size = 5
            if len(altitude) >= window_size:
                altitude_smooth = np.convolve(altitude, np.ones(window_size)/window_size, mode='same')
            else:
                altitude_smooth = altitude
            
            # Plot individual flight with distinct color per ICAO24
            plt.plot(distance, altitude_smooth, alpha=0.4, linewidth=0.8, color=colour)
            
            # Store original profile for median computation
            if icao24_code not in icao24_profiles:
                icao24_profiles[icao24_code] = []
            icao24_profiles[icao24_code].append((distance, altitude))
            
            # Track ICAO24 counts
            icao24_counts[icao24_code] = icao24_counts.get(icao24_code, 0) + 1
            
            successful_plots += 1
        elif status == "outlier":
            filtered_outliers += 1
        elif status in ["error", "missing_columns", "no_data", "no_climb_data"]:
            other_errors += 1
    
    print(f"Total files processed:      {len(organised_files)}")
    print(f"Successfully plotted:       {successful_plots}")
    print(f"Filtered as outliers:       {filtered_outliers}")
    print(f"Other errors/skipped:       {other_errors}")
    print(f"\nICAO24 breakdown:")
    for icao24_code, count in sorted(icao24_counts.items()):
        print(f"  {icao24_code}: {count}")
    
    # Compute and plot median profiles for each ICAO24
    print("\nComputing median profiles per ICAO24...")
    
    # Define a common distance grid for interpolation
    common_distances = np.linspace(0, 20000, 2000)
    
    for icao24_code, profiles in icao24_profiles.items():
        if len(profiles) < 2:
            continue
        
        print(f"Computing median for {icao24_code}: {len(profiles)} flights")
        
        # Interpolate all profiles to the common grid
        interpolated_profiles = []
        for distance, altitude in profiles:
            interpolated = interpolate_to_common_grid(distance, altitude, common_distances)
            interpolated_profiles.append(interpolated)
        
        # Compute median altitude
        interpolated_array = np.array(interpolated_profiles)
        valid_count = np.sum(~np.isnan(interpolated_array), axis=0)
        median_altitude = np.nanmedian(interpolated_array, axis=0)
        
        # Only plot where we have sufficient data (at least 50% of flights for better quality)
        min_required = max(5, int(0.5 * len(profiles)))
        valid_mask = (valid_count >= min_required) & (~np.isnan(median_altitude))
        
        colour = icao24_colours.get(icao24_code, '#999999')
        
        # Plot median line
        plt.plot(common_distances[valid_mask], median_altitude[valid_mask], 
                color=colour, linewidth=2.5, alpha=1.0, linestyle='-', zorder=10)
    
    # Customise the plot
    plt.xlabel('Distance Travelled (m)', fontsize=12)
    plt.ylabel('Altitude (m)', fontsize=12)
    plt.title(f'Initial Climb: {base_dir.name} - A320', 
              fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.xlim(0, 20000)  # Limit x-axis to 20km
    plt.ylim(0, 1600)   # Limit y-axis to 1600m
    
    # Add reference line at max altitude
    plt.axhline(y=MAX_ALTITUDE, color='black', linestyle='--', linewidth=1.5, 
                alpha=0.5, label=f'5000ft ({MAX_ALTITUDE}m)')
    
    # Create legend
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], color='black', linestyle='--', linewidth=1.5, 
                             label=f'5000ft ({MAX_ALTITUDE}m)')]
    for icao24_code in sorted(icao24_counts.keys()):
        colour = icao24_colours.get(icao24_code, '#999999')
        legend_elements.append(Line2D([0], [0], color=colour, linewidth=1.2, 
                                     label=f'{icao24_code} (n={icao24_counts[icao24_code]})'))
    
    plt.legend(handles=legend_elements, loc='lower right', fontsize=8)
    plt.tight_layout()
    
    # Save the figure
    output_filename = f"{base_dir.name.replace(' ', '_')}_Initial_Climb_A320.png"
    output_file = Path(r"C:\Users\kythr\Desktop\Code") / output_filename
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Graph saved to: {output_file}")
    
    # Display the plot
    plt.show()

if __name__ == "__main__":
    main()
