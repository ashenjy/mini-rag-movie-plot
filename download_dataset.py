#!/usr/bin/env python3
"""
Download and preprocess the Wikipedia Movie Plots dataset.

This script downloads the full dataset and creates a curated subset
of 200-500 movies for the RAG system.
"""

import kagglehub
import pandas as pd
import numpy as np
from pathlib import Path
import os

def download_full_dataset():
    """Download the complete Wikipedia Movie Plots dataset."""
    print("Downloading Wikipedia Movie Plots dataset...")
    
    # Download the dataset
    dataset_path = kagglehub.dataset_download("jrobischon/wikipedia-movie-plots")
    print(f"Dataset downloaded to: {dataset_path}")
    
    # Find the CSV file
    csv_files = list(Path(dataset_path).glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError("No CSV files found in the dataset")
    
    csv_file = csv_files[0]  # Take the first CSV file
    print(f"Found CSV file: {csv_file}")
    
    return str(csv_file)

def load_and_explore_dataset(csv_path):
    """Load the dataset and explore its structure."""
    print(f"\nLoading dataset from: {csv_path}")
    
    # Load the dataset
    df = pd.read_csv(csv_path)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nFirst few rows:")
    print(df.head())
    
    print(f"\nData types:")
    print(df.dtypes)
    
    print(f"\nMissing values:")
    print(df.isnull().sum())
    
    return df

def create_curated_subset(df, target_size=400):
    """Create a curated subset of movies."""
    print(f"\nCreating curated subset of ~{target_size} movies...")
    
    # Clean the data
    df_clean = df.dropna(subset=['Title', 'Plot'])
    df_clean = df_clean[df_clean['Plot'].str.len() > 100]  # Remove very short plots
    
    print(f"After cleaning: {len(df_clean)} movies")
    
    # Create a balanced subset
    subset_movies = []
    
    # 1. Get popular/well-known movies (by year range and genre diversity)
    recent_movies = df_clean[df_clean['Release Year'] >= 1990].sample(min(100, len(df_clean[df_clean['Release Year'] >= 1990])))
    classic_movies = df_clean[(df_clean['Release Year'] >= 1970) & (df_clean['Release Year'] < 1990)].sample(min(100, len(df_clean[(df_clean['Release Year'] >= 1970) & (df_clean['Release Year'] < 1990)])))
    older_movies = df_clean[df_clean['Release Year'] < 1970].sample(min(50, len(df_clean[df_clean['Release Year'] < 1970])))
    
    # 2. Add diverse genres
    genre_diversity = df_clean.groupby('Genre').apply(lambda x: x.sample(min(5, len(x)))).reset_index(drop=True)
    
    # 3. Add movies with longer plots (more content for RAG)
    long_plots = df_clean[df_clean['Plot'].str.len() > 500].sample(min(50, len(df_clean[df_clean['Plot'].str.len() > 500])))
    
    # Combine all subsets
    all_subsets = [recent_movies, classic_movies, older_movies, genre_diversity, long_plots]
    combined_df = pd.concat(all_subsets, ignore_index=True)
    
    # Remove duplicates
    combined_df = combined_df.drop_duplicates(subset=['Title'])
    
    # If we have too many, sample down
    if len(combined_df) > target_size:
        combined_df = combined_df.sample(n=target_size, random_state=42)
    
    print(f"Final subset size: {len(combined_df)} movies")
    
    # Show distribution
    print(f"\nYear distribution:")
    print(combined_df['Release Year'].value_counts().sort_index().head(10))
    
    print(f"\nGenre distribution:")
    print(combined_df['Genre'].value_counts().head(10))
    
    return combined_df

def save_subset(df, output_path="data/movie_plots_subset.csv"):
    """Save the curated subset."""
    # Ensure data directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Select relevant columns
    columns_to_keep = ['Release Year', 'Title', 'Origin/Ethnicity', 'Director', 'Cast', 'Genre', 'Wiki Page', 'Plot']
    available_columns = [col for col in columns_to_keep if col in df.columns]
    
    subset_df = df[available_columns].copy()
    
    # Clean up the data
    subset_df = subset_df.fillna('Unknown')
    
    # Save to CSV
    subset_df.to_csv(output_path, index=False)
    print(f"\nSaved subset to: {output_path}")
    print(f"Final dataset shape: {subset_df.shape}")
    
    return subset_df

def main():
    """Main function to download and process the dataset."""
    try:
        # Download the full dataset
        csv_path = download_full_dataset()
        
        # Load and explore
        df = load_and_explore_dataset(csv_path)
        
        # Create curated subset
        subset_df = create_curated_subset(df, target_size=400)
        
        # Save subset
        final_df = save_subset(subset_df)
        
        print(f"\n✅ Successfully created movie plots subset!")
        print(f"   Total movies: {len(final_df)}")
        print(f"   Year range: {final_df['Release Year'].min()} - {final_df['Release Year'].max()}")
        print(f"   Average plot length: {final_df['Plot'].str.len().mean():.0f} characters")
        
        # Show sample movies
        print(f"\nSample movies in the subset:")
        for i, row in final_df.head(5).iterrows():
            print(f"  - {row['Title']} ({row['Release Year']}) - {row['Genre']}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False
    
    return True

if __name__ == "__main__":
    main()
