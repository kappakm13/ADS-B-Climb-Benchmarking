
# This script plots the entire climb of collected flight 
# data, sorted by flight corridor and aircraft type

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from geopy.distance import geodesic

# Flight data folder path C:\Users\kythr\Desktop\SortedData\SomewhereToSomewhere
base_dir = Path(r"C:\Users\kythr\Desktop\SortedData\Syd to Melb")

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

# Max altitude that I care about for this analysis (11000m = ~36000ft, typical cruise)
MAX_ALTITUDE = 11000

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


def process_flight_data(csv_file, airport_elevation):
    # Process a single flight CSV file and return distance and altitude data.
    
    try:
        df = pd.read_csv(csv_file)
        
        if not all(col in df.columns for col in ['lat', 'lon', 'baroaltitude']):
            return None, None, "missing_columns"
        
        df = df.dropna(subset=['baroaltitude', 'lat', 'lon'])
        if len(df) < 10:
            return None, None, "insufficient_data"
        
        # Normalise altitude to start from departure airport elevation
        df['normalised_altitude'] = (df['baroaltitude'] - df['baroaltitude'].iloc[0]) + airport_elevation
        
        # Calculate distance for entire climb
        df['distance'] = calculate_distance(df)
        distance = df['distance'].values
        altitude = df['normalised_altitude'].values
        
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
    
    # Find all climb CSV files in all subdirectories
    climb_files = list(base_dir.rglob("*_climb.csv"))
    
    print(f"Found {len(climb_files)} climb files")
    
    if len(climb_files) == 0:
        print("No climb files found!")
        return
    
    # Create the figure
    plt.figure(figsize=(14, 8))
    
    # Process each flight and collect data for averaging
    successful_plots = 0
    other_errors = 0
    aircraft_type_counts = {}
    
    # Store all profiles grouped by aircraft type
    aircraft_profiles = {}
    
    for csv_file in climb_files:
        distance, altitude, status = process_flight_data(csv_file, airport_elevation)
        
        if status == "success":
            # Extract icao24 code from filename (e.g., "7c045d_flight1_climb.csv" -> "7c045d")
            icao24_code = csv_file.stem.split('_')[0]
            
            # Get aircraft type from the mapping
            aircraft_type = icao24_to_aircraft.get(icao24_code, 'Unknown')
            
            # Get colour for this aircraft type
            colour = aircraft_colours.get(aircraft_type, aircraft_colours['Unknown'])
            
            # Plot individual flight with lower alpha (convert distance to km)
            plt.plot(distance / 1000, altitude, alpha=0.15, linewidth=0.5, color=colour)
            
            # Store profile for averaging
            if aircraft_type not in aircraft_profiles:
                aircraft_profiles[aircraft_type] = []
            aircraft_profiles[aircraft_type].append((distance, altitude))
            
            # Track aircraft type counts
            aircraft_type_counts[aircraft_type] = aircraft_type_counts.get(aircraft_type, 0) + 1
            
            successful_plots += 1
        else:
            other_errors += 1
    
    print(f"Total files processed:      {len(climb_files)}")
    print(f"Successfully plotted:       {successful_plots}")
    print(f"Errors/skipped:             {other_errors}")
    print(f"\nAircraft type breakdown:")
    for aircraft_type, count in sorted(aircraft_type_counts.items()):
        print(f"  {aircraft_type}: {count}")
    
    # Compute and plot averaged profiles with deviation
    print("\nComputing averaged profiles...")
    
    # Define a common distance grid for interpolation (increased resolution)
    common_distances = np.linspace(0, 250000, 3000)
    
    for aircraft_type, profiles in aircraft_profiles.items():
        if len(profiles) < 2:
            print(f"Skipping {aircraft_type}: insufficient data (n={len(profiles)})")
            continue
        
        print(f"Averaging {aircraft_type}: {len(profiles)} flights")
        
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
        
        # Plot averaged line with standard deviation band (convert distance to km)
        plt.plot(common_distances[valid_mask] / 1000, mean_altitude_smooth[valid_mask], 
                color=colour, linewidth=3, alpha=1.0, label=f'{aircraft_type} (avg)')
        
        plt.fill_between(common_distances[valid_mask] / 1000, 
                        mean_altitude_smooth[valid_mask] - std_altitude[valid_mask],
                        mean_altitude_smooth[valid_mask] + std_altitude[valid_mask],
                        color=colour, alpha=0.25, edgecolor='none')

    # Customise the plot
    plt.xlabel('Distance Travelled (km)', fontsize=12)
    plt.ylabel('Altitude (m)', fontsize=12)
    plt.title(f'Complete Climb Profile: {base_dir.name} - Averaged by Aircraft Type', 
              fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.xlim(0, 250)  # Limit x-axis to 250km
    plt.ylim(0, 12000)   # Limit y-axis to 12000m
    
    # Add reference lines at common altitude milestones
    plt.axhline(y=3048, color='gray', linestyle=':', linewidth=1, 
                alpha=0.4, label='FL100 (10,000ft)')
    plt.axhline(y=7620, color='gray', linestyle=':', linewidth=1, 
                alpha=0.4, label='FL250 (25,000ft)')
    plt.axhline(y=10668, color='black', linestyle='--', linewidth=1.5, 
                alpha=0.5, label='FL350 (35,000ft)')
    
    # Create legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='gray', linestyle=':', linewidth=1, label='FL100 (10,000ft)'),
        Line2D([0], [0], color='gray', linestyle=':', linewidth=1, label='FL250 (25,000ft)'),
        Line2D([0], [0], color='black', linestyle='--', linewidth=1.5, label='FL350 (35,000ft)')
    ]
    for aircraft_type in sorted(aircraft_type_counts.keys()):
        if len(aircraft_profiles.get(aircraft_type, [])) >= 2:
            colour = aircraft_colours.get(aircraft_type, aircraft_colours['Unknown'])
            legend_elements.append(Line2D([0], [0], color=colour, linewidth=3, 
                                         label=f'{aircraft_type} (n={aircraft_type_counts[aircraft_type]})'))
    
    plt.legend(handles=legend_elements, loc='lower right')
    plt.tight_layout()
    
    # Save the figure
    output_filename = f"{base_dir.name.replace(' ', '_')}_Complete_Climb_Averaged.png"
    output_file = Path(r"C:\Users\kythr\Desktop\Code") / output_filename
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Graph saved to: {output_file}")
    
    # Display the plot
    plt.show()

if __name__ == "__main__":
    main()
