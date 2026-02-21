
# Extract unique ICAO24 aircraft identification codes from Data_Collector.py output folder.
# Scans the output folder for CSV files and records all unique ICAO24 codes to a CSV file.

import os
import re
import pandas as pd
from pathlib import Path

def extract_icao24_from_files(output_folder):

    # Extract unique ICAO24 codes and count flights for each from all subfolders.
    
    # Recursively scans all subfolders within the SortedData directory.
    # The files are named like: {icao24}_flight{num}_{phase}.csv
    # This function extracts the ICAO24 code and counts unique flight files for each code.
    # Note: Each flight can have multiple CSV files (climb, cruise, descent, organised) per route.
    # We count each {icao24}_flight{num} combination only once per route.
    
    # Args:
    #     output_folder (str): Path to the root folder containing route subfolders
        
    # Returns:
    #     dict: Dictionary with ICAO24 codes as keys and flight counts as values

    icao24_flights = {}  # Dict to store {icao24_code: set of (route, flight_num) tuples}
    
    # Check if folder exists
    if not os.path.isdir(output_folder):
        print(f"Error: Output folder '{output_folder}' not found!")
        return icao24_flights
    
    # Regex pattern to match ICAO24 codes and flight numbers from filenames
    # Pattern: {icao24}_flight{num}_{phase}.csv (count all phase files, not just climb)
    pattern = r'^([a-fA-F0-9]{6})_flight(\d+)_(?:climb|cruise|descent|organised)\.csv$'
    
    # Recursively walk through all subdirectories
    for root, dirs, files in os.walk(output_folder):
        # Extract route name from path (e.g., "Bris to Syd")
        path_parts = root.split(os.sep)
        route_name = None
        for i, part in enumerate(path_parts):
            if part in ['Bris to Melb', 'Bris to Syd', 'Melb to Bris', 'Melb to Syd', 'Syd to Bris', 'Syd to Melb']:
                route_name = part
                break
        
        for filename in files:
            if filename.endswith('.csv'):
                match = re.match(pattern, filename)
                if match:
                    icao24_code = match.group(1).lower()  # Normalize to lowercase
                    flight_num = int(match.group(2))  # Extract flight number
                    
                    # Create unique key: (route, flight_num) to count each flight once per route
                    flight_key = (route_name, flight_num)
                    
                    # Initialize set for this ICAO24 code if not seen before
                    if icao24_code not in icao24_flights:
                        icao24_flights[icao24_code] = set()
                    
                    # Add flight key to the set for this code (set prevents duplicates)
                    icao24_flights[icao24_code].add(flight_key)
    
    # Convert sets of tuples to counts
    icao24_counts = {code: len(flights) for code, flights in icao24_flights.items()}
    
    return icao24_counts  # Return dictionary with flight counts


def save_icao24_to_csv(icao24_counts, output_file):

    # Save extracted ICAO24 codes with flight counts to a CSV file.
    
    # Args:
    #     icao24_counts (dict): Dictionary with ICAO24 codes as keys and flight counts as values
    #     output_file (str): Path where the CSV file will be saved

    if not icao24_counts:
        print("No ICAO24 codes found!")
        return
    
    # Create lists for DataFrame columns
    icao24_codes = sorted(icao24_counts.keys())
    flight_counts = [icao24_counts[code] for code in icao24_codes]
    total_flights = sum(flight_counts)
    
    # Create DataFrame
    df = pd.DataFrame({
        'icao24': icao24_codes,
        'aircraft': '',
        'engine config': '',
        'recorded flights': flight_counts
    })
    
    # Save to CSV
    df.to_csv(output_file, index=False)
    print(f"Successfully saved {len(icao24_codes)} unique ICAO24 codes to '{output_file}'")
    print(f"Total recorded flights: {total_flights}")

if __name__ == "__main__":
    # Path to the output folder from Data_Collector.py on the desktop
    output_folder = os.path.normpath(os.path.expanduser("~/Desktop/SortedData")) # <-- input analysis folder dir
    output_file = os.path.normpath(os.path.expanduser("~/Desktop/icao24_codes.csv"))
    
    print(f"Scanning folder: {output_folder}")
    icao24_counts = extract_icao24_from_files(output_folder)
    
    if icao24_counts:
        save_icao24_to_csv(icao24_counts, output_file)
    else:
        print("No ICAO24 codes were extracted.")
