#!/usr/bin/env python3
# filepath: analyze_all_profiles.py

import os
import pstats
from pstats import SortKey
import argparse


def analyze_profile(profile_path, top_n=100):
    """Analyze a single profile file and return summary stats"""
    if not os.path.exists(profile_path):
        print(f"Error: Profile {profile_path} not found!")
        return

    print(f"\n{'='*80}")
    print(f"ANALYZING: {profile_path}")
    print(f"{'='*80}")

    # Load the profile data
    p = pstats.Stats(profile_path)
    p.strip_dirs()

    # Get the total time
    total_time = sum(stat[3] for stat in p.stats.values())
    print(f"Total time: {total_time:.4f} seconds")

    # Sort by cumulative time
    print(f"\nTOP {top_n} FUNCTIONS BY CUMULATIVE TIME:")
    p.sort_stats(SortKey.CUMULATIVE).print_stats(top_n)

    # # Sort by total time
    # print(f"\nTOP {top_n} FUNCTIONS BY TOTAL TIME:")
    # p.sort_stats(SortKey.TIME).print_stats(top_n)


def find_profiles(directory):
    """Find all .prof files in the specified directory"""
    prof_files = []
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith(".prof"):
                prof_files.append(os.path.join(root, file))
    return prof_files


def main():
    parser = argparse.ArgumentParser(description="Analyze cProfile data files")
    parser.add_argument(
        "--dir", default="./prof/ros_profiles", help="Directory containing .prof files"
    )
    parser.add_argument(
        "--top", type=int, default=100, help="Number of top functions to show"
    )
    args = parser.parse_args()

    # Find all profile files
    prof_files = find_profiles(args.dir)

    if not prof_files:
        print(f"No profile files found in {args.dir}")
        return

    print(f"Found {len(prof_files)} profile files:")
    for i, file in enumerate(prof_files):
        print(f"{i+1}. {file}")

    # Analyze each file
    for file in prof_files:
        analyze_profile(file, args.top)


if __name__ == "__main__":
    main()
