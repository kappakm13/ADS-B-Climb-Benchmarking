
# This is an attempt to fetch flight data based upon arrival and departure airports

import os
import pandas as pd
import numpy as np
from pyopensky.schema import StateVectorsData4
from pyopensky.trino import Trino

trino = Trino()

# Airports to analyse flights between

# ('YMML', 'YSSY'),  # Melbourne to Sydney      || COMPLETE ||
# ('YSSY', 'YMML'),  # Sydney to Melbourne      || COMPLETE ||

# ('YMML', 'YBBN'),  # Melbourne to Brisbane    || COMPLETE ||
# ('YBBN', 'YMML'),  # Brisbane to Melbourne    || COMPLETE ||

# ('YSSY', 'YBBN'),  # Sydney to Brisbane       || COMPLETE ||
# ('YBBN', 'YSSY'),  # Brisbane to Sydney       || COMPLETE ||

# Week 1 - 01 - 06
# Week 2 - 07 - 13
# Week 3 - 14 - 20
# Week 4 - 21 - 27
# Week 5 - 28 - 31

# Departure and arrival airport
airportA = "YBBN"
airportB = "YSSY"

# Recording window
record_start = "2025-07-28"             # Particularly busy period for eastern Australia domestic flights
record_stop = "2025-07-31"              # ^^ Cited as [3] on my paper

# Dataframe for specific aircraft @ specific time
df = trino.history(

    start = record_start,
    stop = record_stop,

    departure_airport = airportA,       # Departures from the three busiest domestic airports
    arrival_airport = airportB,         # Arrivals to the three busiest domestic airports         [6][7]

    callsign="JST%",                    # Specific airline callsign - Jetstar

    selected_columns=(
        "time",
        "icao24",
        "callsign",
        "lat",
        "lon",                          # Obtaining data that's relevant to my analysis
        "baroaltitude",
        "velocity",
    ),
)

def detect_flight_segments(flight_df):

    # Detect multiple flight segments based on time gaps.
    # Returns a list of indices marking the start of each new flight.
    # Assumes that a gap in timestamps indicates a landing and new takeoff.

    if len(flight_df) < 100:
        return [0]
    
    times = pd.to_datetime(flight_df['time']).values
    if len(times) < 2:
        return [0]
    
    # Calculate time differences between consecutive points (in seconds)
    # Gap threshold: 120 seconds (2 minutes) indicates landing and new takeoff

    time_diffs = np.diff(times).astype('timedelta64[s]').astype(float)
    gap_threshold = 120
    
    flight_starts = [0] + [i + 1 for i in range(len(time_diffs)) if time_diffs[i] > gap_threshold]
    return sorted(set(flight_starts))

def classify_flight_phases(flight_df):

    # Classify a flight into climb, cruise, and descent phases

    if len(flight_df) == 0:
        return []
    
    altitudes = pd.to_numeric(flight_df['baroaltitude'], errors='coerce').bfill().ffill().values
    n = len(altitudes)
    
    if n < 50:
        return ['climb'] * n
    
    # Remove altitude outliers using IQR method

    q1, q3 = np.nanpercentile(altitudes, [25, 75])
    iqr = q3 - q1
    outlier_mask = (altitudes < q1 - 1.5 * iqr) | (altitudes > q3 + 1.5 * iqr)
    
    # Find takeoff: first non-outlier point

    takeoff_idx = next((i for i in range(n) if not np.isnan(altitudes[i]) and not outlier_mask[i]), 0)
    
    # Determine cruise altitude range

    valid_alts = altitudes[~outlier_mask]
    min_cruise_altitude = np.nanpercentile(valid_alts if len(valid_alts) > 0 else altitudes, 75)
    
    # Find cruise start: stable altitude at high level

    window_size = 30
    cruise_start_idx = _find_cruise_start(altitudes, outlier_mask, takeoff_idx, n, min_cruise_altitude, window_size)
    
    # Find descent start: sustained altitude loss after cruise

    descent_start_idx = _find_descent_start(altitudes, outlier_mask, cruise_start_idx, n, window_size)
    
    # Ensure proper ordering

    if descent_start_idx <= cruise_start_idx:
        descent_start_idx = max(cruise_start_idx + 1, n - 500)
    
    # Assign phases based on boundaries

    phases = ['climb' if i < cruise_start_idx else 'cruise' if i < descent_start_idx else 'descent' 
              for i in range(n)]
    return phases


def _find_cruise_start(altitudes, outlier_mask, takeoff_idx, n, min_cruise_altitude, window_size):

    # Find where climb ends and cruise begins

    for i in range(takeoff_idx + window_size, n):
        window_alts = altitudes[i-window_size:i]
        clean_window = window_alts[~outlier_mask[i-window_size:i]]
        
        if len(clean_window) > 10:
            mean_alt = np.nanmean(clean_window)
            if mean_alt >= min_cruise_altitude * 0.90:
                alt_std = np.nanstd(clean_window)
                
                # Calculate climb rate

                valid_indices = [j for j in range(i - window_size, i) 
                                if not outlier_mask[j] and not np.isnan(altitudes[j])]
                if len(valid_indices) > 1:
                    climb_rate = (altitudes[valid_indices[-1]] - altitudes[valid_indices[0]]) / len(valid_indices)
                else:
                    climb_rate = 0
                
                if alt_std < 250 and abs(climb_rate) < 5:
                    return i
    return n - 1


def _find_descent_start(altitudes, outlier_mask, cruise_start_idx, n, window_size):

    # Find where descent begins

    cruise_alts = altitudes[max(cruise_start_idx - window_size, 0):cruise_start_idx]
    cruise_alts_clean = cruise_alts[~outlier_mask[max(cruise_start_idx - window_size, 0):cruise_start_idx]]
    cruise_alt_level = np.nanmean(cruise_alts_clean if len(cruise_alts_clean) > 0 else cruise_alts)
    descent_threshold = cruise_alt_level * 0.92
    
    for i in range(cruise_start_idx + window_size, n):
        window_alts = altitudes[max(i - window_size, 0):i]
        window_clean = window_alts[~outlier_mask[max(i - window_size, 0):i]]
        
        if len(window_clean) > 10:
            window_mean = np.nanmean(window_clean)
            if window_mean < descent_threshold and i + window_size < n:
                next_window = altitudes[i:i + window_size]
                next_clean = next_window[~outlier_mask[i:i + window_size]]
                if len(next_clean) > 5 and np.nanmean(next_clean) < window_mean:
                    return i
    return n - 1


# Apply classification per flight

def process_flight_segments(df):

    # Process all flights and assign phases and flight numbers

    all_phases, all_flight_numbers = [], []
    df_sorted = df.sort_values(['icao24', 'time']).reset_index(drop=True)
    
    current_icao24 = None
    flight_start_idx = 0
    
    for i in range(len(df_sorted)):
        icao24 = df_sorted.iloc[i]['icao24']
        
        if icao24 != current_icao24 and current_icao24 is not None:
            _process_aircraft_flights(df_sorted, flight_start_idx, i, all_phases, all_flight_numbers)
            flight_start_idx = i
        
        current_icao24 = icao24
    
    # Process last aircraft

    if flight_start_idx < len(df_sorted):
        _process_aircraft_flights(df_sorted, flight_start_idx, len(df_sorted), all_phases, all_flight_numbers)
    
    return df_sorted, all_phases, all_flight_numbers


def _process_aircraft_flights(df_sorted, start_idx, end_idx, all_phases, all_flight_numbers):

    # Process flights for a single aircraft

    aircraft_data = df_sorted.iloc[start_idx:end_idx]
    segment_starts = detect_flight_segments(aircraft_data)
    
    for seg_idx, seg_num in enumerate(segment_starts):
        segment_end = segment_starts[seg_idx + 1] if seg_idx + 1 < len(segment_starts) else len(aircraft_data)
        flight_data = aircraft_data.iloc[seg_num:segment_end]
        flight_phases = classify_flight_phases(flight_data)
        
        all_phases.extend(flight_phases)
        all_flight_numbers.extend([seg_idx + 1] * len(flight_data))


df_sorted_by_flight, all_phases, all_flight_numbers = process_flight_segments(df)
df_sorted_by_flight['phase'] = all_phases
df_sorted_by_flight['flight_number'] = all_flight_numbers
df = df_sorted_by_flight


# Export data organized by aircraft and flight

def export_flight_data(df, record_start, record_stop, airportA, airportB):

    # Export flight data to CSV files organized by aircraft and phase

    output_directory = os.path.expanduser(f"~/Desktop/{record_start}_{record_stop}_{airportA}_{airportB}")
    os.makedirs(output_directory, exist_ok=True)
    
    total_flights = 0
    for icao24 in sorted(df['icao24'].unique()):
        aircraft_data = df[df['icao24'] == icao24].sort_values('time')
        
        for flight_num in sorted(aircraft_data['flight_number'].unique()):
            flight_data = aircraft_data[aircraft_data['flight_number'] == flight_num]
            
            # Export complete flight

            filename = os.path.join(output_directory, f"{icao24}_flight{flight_num}_organised.csv")
            flight_data.to_csv(filename, index=False)
            total_flights += 1
            
            # Export phase-separated files

            for phase in ['climb', 'descent']:
                phase_data = flight_data[flight_data['phase'] == phase]
                if len(phase_data) > 0:
                    filename = os.path.join(output_directory, f"{icao24}_flight{flight_num}_{phase}.csv")
                    phase_data.to_csv(filename, index=False)
    
    return total_flights

total_flights = export_flight_data(df, record_start, record_stop, airportA, airportB)


# Print completion message to console so I can keep my sanity lol

print(f"\nSuccessfully exported {total_flights} flights between {airportA} and {airportB}! :D")
print(f"Check your desktop folder '{record_start}_{record_stop}_{airportA}_{airportB}' for the CSV files")
print("\nHappy analysing! :)\n")
