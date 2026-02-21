# This script plots the Specific Excess Power (SEP) against time during the 
# initial climb of each flight, sorted by flight corridor and aircraft type
# SEP = ROC + (v/g) * acceleration

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from datetime import datetime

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

# Gravitational acceleration constant
g = 9.81  # m/s²

def apply_airframe_constraints(values, time_diffs, max_change_rate):

    # Apply airframe constraints to limit value changes.
    
    # Args:
    #     values: Array of values to constrain
    #     time_diffs: Array of time differences between measurements (seconds)
    #     max_change_rate: Maximum allowable change per second
    
    # Returns:
    #     Array of smoothed values that respect airframe limitations

    smoothed = np.copy(values)
    
    for i in range(1, len(smoothed)):
        if not np.isnan(smoothed[i-1]) and not np.isnan(smoothed[i]) and time_diffs[i] > 0:
            # Calculate the change
            actual_change = smoothed[i] - smoothed[i-1]
            
            # Maximum allowable change based on time interval
            max_allowable_change = max_change_rate * time_diffs[i]
            
            # Constrain the change to be within allowable limits
            if abs(actual_change) > max_allowable_change:
                constrained_change = np.sign(actual_change) * max_allowable_change
                smoothed[i] = smoothed[i-1] + constrained_change
    
    return smoothed

def calculate_vertical_rate(df):

    # Calculate vertical rate (rate of climb) in metres per second.

    # Calculate time differences in seconds
    df['time_diff'] = df['time'].diff().dt.total_seconds()
    
    # Calculate altitude differences in metres
    df['altitude_diff'] = df['baroaltitude'].diff()
    
    # Calculate vertical rate (m/s)
    df['vertical_rate'] = df['altitude_diff'] / df['time_diff']
    
    # Apply smoothing to reduce noise (moving average with window of 5)
    df['vertical_rate_smooth'] = df['vertical_rate'].rolling(window=5, center=True, min_periods=1).mean()
    
    # Apply airframe constraints to limit vertical rate change (m/s²)
    df['vertical_rate_smooth'] = apply_airframe_constraints(
        df['vertical_rate_smooth'].values, 
        df['time_diff'].fillna(0).values,
        max_change_rate=20
    )
    
    return df

def calculate_acceleration(df):

    # Calculate aircraft acceleration (rate of velocity change) in metres per second squared.

    # Try to calculate acceleration from groundspeed
    if 'velocity' in df.columns:
        # velocity is in m/s in OpenSky data
        df['velocity_diff'] = df['velocity'].diff()
        df['acceleration'] = df['velocity_diff'] / df['time_diff']
    elif 'groundspeed' in df.columns:
        # Convert knots to m/s if needed (1 knot = 0.514444 m/s)
        df['groundspeed_ms'] = df['groundspeed'] * 0.514444
        df['velocity_diff'] = df['groundspeed_ms'].diff()
        df['acceleration'] = df['velocity_diff'] / df['time_diff']
    else:
        print("Warning: No velocity or groundspeed data found. Cannot calculate acceleration.")
        df['acceleration'] = np.nan
        return df
    
    # Apply smoothing to reduce noise (moving average with window of 5)
    df['acceleration_smooth'] = df['acceleration'].rolling(window=5, center=True, min_periods=1).mean()
    
    # Apply airframe constraints to limit acceleration change (m/s³)
    df['acceleration_smooth'] = apply_airframe_constraints(
        df['acceleration_smooth'].values, 
        df['time_diff'].fillna(0).values,
        max_change_rate=2.0
    )
    
    return df

def calculate_velocity(df):

    # Extract velocity (groundspeed) data in metres per second.

    # Try to get velocity from available columns
    if 'velocity' in df.columns:
        # velocity is in m/s in OpenSky data
        df['velocity_ms'] = df['velocity']
    elif 'groundspeed' in df.columns:
        # Convert knots to m/s if needed (1 knot = 0.514444 m/s)
        df['velocity_ms'] = df['groundspeed'] * 0.514444
    else:
        print("Warning: No velocity or groundspeed data found.")
        df['velocity_ms'] = np.nan
        return df
    
    # Apply smoothing to reduce noise (moving average with window of 5)
    df['velocity_smooth'] = df['velocity_ms'].rolling(window=5, center=True, min_periods=1).mean()
    
    return df

def calculate_sep(df):

    # Calculate Specific Excess Power (SEP) using the formula:
    # SEP = ROC + (v/g) * acceleration
    
    # Where:
    # - ROC = Rate of Climb (vertical rate) in m/s
    # - v = velocity in m/s
    # - g = gravitational acceleration (9.81 m/s²)
    # - acceleration = change in velocity over time (m/s²)

    # Calculate vertical rate (ROC)
    df = calculate_vertical_rate(df)
    
    # Calculate acceleration
    df = calculate_acceleration(df)
    
    # Calculate velocity
    df = calculate_velocity(df)
    
    # Calculate SEP
    # SEP = ROC + (v/g) * acceleration
    df['sep'] = df['vertical_rate_smooth'] + (df['velocity_smooth'] / g) * df['acceleration_smooth']
    
    return df

def process_flight_data(csv_file, departure_airport='YBBN'):

    # Process a single flight CSV file and return time and SEP data.

    try:
        df = pd.read_csv(csv_file)
        
        # Check for required columns
        required_cols = ['time', 'baroaltitude']
        if not all(col in df.columns for col in required_cols):
            return None, None, None, "missing_columns"
        
        # Check for velocity/groundspeed
        if 'velocity' not in df.columns and 'groundspeed' not in df.columns:
            return None, None, None, "no_velocity_data"
        
        # Drop rows with missing altitude or velocity data
        velocity_col = 'velocity' if 'velocity' in df.columns else 'groundspeed'
        df = df.dropna(subset=['baroaltitude', velocity_col])
        if len(df) < 10:
            return None, None, None, "insufficient_data"
        
        # Convert time to datetime for filtering
        df['time'] = pd.to_datetime(df['time'])
        
        # Calculate preliminary vertical rate to detect take-off
        df_temp = df.copy()
        df_temp['time_diff'] = df_temp['time'].diff().dt.total_seconds()
        df_temp['altitude_diff'] = df_temp['baroaltitude'].diff()
        df_temp['vertical_rate_prelim'] = df_temp['altitude_diff'] / df_temp['time_diff']
        
        # Find take-off point: when aircraft has consistently positive vertical rate
        takeoff_idx = None
        vertical_rate_threshold = 0.5  # m/s - small positive threshold to avoid noise
        
        for i in range(len(df_temp) - 2):
            vr = df_temp['vertical_rate_prelim'].iloc[i]
            # Check if vertical rate is positive and sustained for next 2 points
            if not pd.isna(vr) and vr > vertical_rate_threshold:
                vr_next1 = df_temp['vertical_rate_prelim'].iloc[i+1]
                vr_next2 = df_temp['vertical_rate_prelim'].iloc[i+2]
                # Confirm it's not just noise - check next 2 points are also positive or slightly declining
                if (not pd.isna(vr_next1) and vr_next1 > -0.5 and 
                    not pd.isna(vr_next2) and vr_next2 > -0.5):
                    takeoff_idx = i
                    break
        
        # If no clear take-off point found, return error
        if takeoff_idx is None:
            return None, None, None, "no_takeoff_detected"
        
        # Filter data to start from take-off point
        df = df.iloc[takeoff_idx:].reset_index(drop=True)
        
        if len(df) < 10:
            return None, None, None, "insufficient_data_after_takeoff"
        
        # Now set time relative to take-off
        start_time = df['time'].iloc[0]
        df['time_relative'] = (df['time'] - start_time).dt.total_seconds()
        
        # Filter to only keep data until barometric altitude FIRST reaches 1524m (5000ft)
        # Find the first index where altitude exceeds 1524m
        above_1524_idx = df[df['baroaltitude'] > 1524].index
        if len(above_1524_idx) > 0:
            # Keep data up to the first point above 1524m
            df = df.loc[:above_1524_idx[0]]
        # If aircraft never reaches 1524m, keep all data
        
        if len(df) < 10:
            return None, None, None, "insufficient_data_after_filtering"
        
        # Calculate SEP
        df = calculate_sep(df)
        
        # Drop any remaining NaN values
        df = df.dropna(subset=['sep'])
        
        if len(df) < 5:
            return None, None, None, "insufficient_data_after_processing"
        
        time_relative = df['time_relative'].values
        sep = df['sep'].values
        altitude = df['baroaltitude'].values
        
        return time_relative, sep, altitude, "success"
    
    except Exception as e:
        print(f"Error processing {csv_file.name}: {e}")
        return None, None, None, "error"

def load_icao24_data(icao24_csv):
    # Load the ICAO24 codes and aircraft type information
    try:
        df = pd.read_csv(icao24_csv)
        # Create a dictionary mapping icao24 to aircraft type
        return dict(zip(df['icao24'], df['aircraft']))
    except Exception as e:
        print(f"Warning: Could not load ICAO24 data: {e}")
        return {}

def main():
    # Process all flight data and create the visualisations
    
    print("Scanning for flight data...")
    
    # Extract airport codes from base_dir folder name
    departure_airport = "UNKNOWN"
    arrival_airport = "UNKNOWN"
    
    subdirs = [d for d in base_dir.iterdir() if d.is_dir()]
    if subdirs:
        # Get the first subdirectory name and extract airport codes
        subdir_name = subdirs[0].name
        # Pattern: 2025-07-01_2025-07-06_YBBN_YMML
        parts = subdir_name.split('_')
        if len(parts) >= 4:
            departure_airport = parts[-2]  # Second to last part
            arrival_airport = parts[-1]     # Last part
    
    print(f"Flight corridor: {departure_airport} to {arrival_airport}")
    
    # Load aircraft type data
    icao24_to_type = load_icao24_data(icao24_csv)
    
    # Collect all organised CSV files
    climb_files = list(base_dir.glob("*/*_organised.csv"))
    
    if not climb_files:
        print(f"No organised files found in {base_dir}")
        return
    
    print(f"Found {len(climb_files)} organised files")
    
    # Group files by aircraft type
    flights_by_type = {}
    
    for csv_file in climb_files:
        # Extract ICAO24 from filename (e.g., "7c6b37_flight1_climb.csv")
        icao24 = csv_file.stem.split('_')[0]
        aircraft_type = icao24_to_type.get(icao24, "Unknown")
        
        time_rel, sep, altitude, status = process_flight_data(csv_file, departure_airport)
        
        if status != "success":
            continue
        
        if aircraft_type not in flights_by_type:
            flights_by_type[aircraft_type] = []
        
        flights_by_type[aircraft_type].append({
            'filename': csv_file.name,
            'time': time_rel,
            'sep': sep,
            'altitude': altitude,
            'icao24': icao24
        })
    
    print(f"Successfully processed {sum(len(v) for v in flights_by_type.values())} flights")
    print(f"Aircraft types found: {list(flights_by_type.keys())}")
    
    # Create an aggregate plot showing all aircraft types
    if len(flights_by_type) >= 1:
        print("\nCreating aggregate plot for all aircraft types...")
        
        fig, ax1 = plt.subplots(1, 1, figsize=(14, 8))
        fig.suptitle(f'Specific Excess Power During Initial Climb to 5,000ft ({departure_airport} to {arrival_airport} Corridor)', fontsize=16, fontweight='bold')
        
        # Colourblind accessible palette
        colorblind_safe_colours = [
            '#0173B2',  # Blue
            '#DE8F05',  # Orange
            '#029E73',  # Bluish green
            '#CC78BC',  # Purple/Magenta
            '#ECE133',  # Yellow
            '#56B4E9',  # Sky blue
            '#CA9161',  # Brown
            '#949494',  # Gray
            '#000000',  # Black
            '#FBAFE4',  # Pink
        ]
        colours = [colorblind_safe_colours[i % len(colorblind_safe_colours)] for i in range(len(flights_by_type))]
        
        # Dictionary to store average SEP for each aircraft type
        average_sep_by_type = {}
        
        for idx, (aircraft_type, flights) in enumerate(flights_by_type.items()):
            # Plot mean for this aircraft type
            if len(flights) > 0:
                # Find the maximum time across all flights to 1524m
                max_time = max(flight['time'][-1] for flight in flights)
                # Use more granular time points for better resolution
                common_time = np.linspace(0, max_time, 200)
                
                mean_sep = []
                for t in common_time:
                    sep_at_t = []
                    for flight in flights:
                        if t <= flight['time'][-1]:
                            sep_interp = np.interp(t, flight['time'], flight['sep'])
                            sep_at_t.append(sep_interp)
                    if sep_at_t:
                        mean_sep.append(np.mean(sep_at_t))
                    else:
                        mean_sep.append(np.nan)
                
                # Calculate overall average SEP for this aircraft type
                mean_sep_array = np.array(mean_sep)
                overall_avg_sep = np.nanmean(mean_sep_array)
                average_sep_by_type[aircraft_type] = overall_avg_sep
                
                ax1.plot(common_time, mean_sep, color=colours[idx], 
                        linewidth=3, label=f'{aircraft_type} (mean)', alpha=0.9)
        
        # Print average SEP for each aircraft type
        print("\n" + "="*70)
        print("AVERAGE SPECIFIC EXCESS POWER (SEP) DURING INITIAL CLIMB TO 5,000ft")
        print("="*70)
        for aircraft_type, avg_sep in sorted(average_sep_by_type.items(), key=lambda x: x[1], reverse=True):
            num_flights = len(flights_by_type[aircraft_type])
            print(f"{aircraft_type:25s}: {avg_sep:6.2f} m/s  ({num_flights} flights)")
        print("="*70 + "\n")
        
        ax1.set_xlabel('T+ Takeoff (seconds)', fontsize=12)
        ax1.set_ylabel('Specific Excess Power (m/s)', fontsize=12)
        ax1.set_ylim(0, 30)
        ax1.set_xlim(0, 175)
        ax1.grid(True, alpha=0.3)
        ax1.axhline(y=0, color='black', linestyle='--', linewidth=0.8)
        ax1.legend(fontsize=10)
        
        plt.tight_layout()
        
        output_dir = Path(r"C:\Users\kythr\Desktop\Code\Initial SEP")
        output_dir.mkdir(exist_ok=True)
        output_filename = output_dir / f"sep_all_types_{departure_airport}_{arrival_airport}.png"
        plt.savefig(output_filename, dpi=300, bbox_inches='tight')
        print(f"Saved aggregate plot: {output_filename}")
        
        plt.show()
    
    print("\nAnalysis complete!")

if __name__ == "__main__":
    main()
