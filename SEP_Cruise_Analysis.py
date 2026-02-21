# This script plots the Specific Excess Power (SEP) against time during the 
# climb from FL240 (24,000ft) to Cruise altitude of each flight, sorted by flight corridor and aircraft type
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

# Altitude thresholds (in metres)
ALT_FL240 = 7315   # 24,000 feet (FL240) in metres
ALT_FL400 = 12192  # 40,000 feet (FL400) - upper reasonable bound for cruise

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

def detect_cruise_altitude(df):
    """
    Detect when aircraft reaches cruise altitude by identifying sustained level flight.
    Returns the index where cruise begins, or None if not detected.
    """
    # Cruise is detected when vertical rate is consistently low (near zero) for a sustained period
    cruise_vr_threshold = 1.0  # m/s - vertical rate threshold for cruise
    cruise_duration = 60  # seconds - must maintain low vertical rate for this duration
    
    for i in range(len(df) - 10):
        # Check if vertical rate is low for the next several points
        window_end = min(i + 10, len(df))
        vr_window = df['vertical_rate_smooth'].iloc[i:window_end]
        time_window = df['time_relative'].iloc[window_end-1] - df['time_relative'].iloc[i]
        
        # If vertical rate stays below threshold and we have enough time data
        if time_window >= cruise_duration and all(abs(vr_window) < cruise_vr_threshold):
            return i
    
    return None

def process_flight_data(csv_file, departure_airport='YBBN'):

    # Process a single flight CSV file and return time and SEP data for FL240 to Cruise.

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
        
        # Find the point where aircraft first reaches FL240 (7315m)
        above_fl240_idx = df[df['baroaltitude'] >= ALT_FL240].index
        if len(above_fl240_idx) == 0:
            return None, None, None, "never_reached_FL240"
        
        # Start from first point at or above FL240
        start_idx = above_fl240_idx[0]
        df = df.iloc[start_idx:].reset_index(drop=True)
        
        if len(df) < 10:
            return None, None, None, "insufficient_data_after_FL240"
        
        # Now set time relative to reaching FL240
        start_time = df['time'].iloc[0]
        df['time_relative'] = (df['time'] - start_time).dt.total_seconds()
        
        # Calculate preliminary vertical rate for cruise detection
        df = calculate_vertical_rate(df)
        
        # Try to detect cruise altitude
        cruise_idx = detect_cruise_altitude(df)
        
        if cruise_idx is not None:
            # Keep data up to cruise
            df = df.iloc[:cruise_idx + 1]
        else:
            # If no cruise detected, limit to FL400 or end of data
            above_fl400_idx = df[df['baroaltitude'] > ALT_FL400].index
            if len(above_fl400_idx) > 0:
                df = df.loc[:above_fl400_idx[0]]
            # Otherwise keep all data after FL240
            
            # Check if aircraft at least climbed significantly above FL240
            max_alt = df['baroaltitude'].max()
            if max_alt < ALT_FL240 + 500:  # Less than FL240 + 500m
                return None, None, None, "insufficient_climb_above_FL240"
        
        if len(df) < 10:
            return None, None, None, "insufficient_data_after_filtering"
        
        # Calculate SEP (recalculate to ensure we have all components)
        df = calculate_acceleration(df)
        df = calculate_velocity(df)
        df['sep'] = df['vertical_rate_smooth'] + (df['velocity_smooth'] / g) * df['acceleration_smooth']
        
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
        fig.suptitle(f'Specific Excess Power During Climb from FL240 to Cruise ({departure_airport} to {arrival_airport} Corridor)', fontsize=16, fontweight='bold')
        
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
                # Find the maximum time across all flights to cruise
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
        print("AVERAGE SPECIFIC EXCESS POWER (SEP) DURING CLIMB FROM FL240 TO CRUISE")
        print("="*70)
        for aircraft_type, avg_sep in sorted(average_sep_by_type.items(), key=lambda x: x[1], reverse=True):
            num_flights = len(flights_by_type[aircraft_type])
            print(f"{aircraft_type:25s}: {avg_sep:6.2f} m/s  ({num_flights} flights)")
        print("="*70 + "\n")
        
        ax1.set_xlabel('Time since FL240 (seconds)', fontsize=12)
        ax1.set_ylabel('Specific Excess Power (m/s)', fontsize=12)
        ax1.set_ylim(-15, 15)
        ax1.grid(True, alpha=0.3)
        ax1.axhline(y=0, color='black', linestyle='--', linewidth=0.8)
        ax1.legend(fontsize=10)
        
        plt.tight_layout()
        
        output_dir = Path(r"C:\Users\kythr\Desktop\Code\Mach SEP")
        output_dir.mkdir(exist_ok=True)
        output_filename = output_dir / f"sep_climb_FL240_to_Cruise_{departure_airport}_{arrival_airport}.png"
        plt.savefig(output_filename, dpi=300, bbox_inches='tight')
        print(f"Saved aggregate plot: {output_filename}")
        
        plt.show()
    
    print("\nAnalysis complete!")

if __name__ == "__main__":
    main()
