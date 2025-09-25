"""
Data processing module for Reading Comprehension Assessment via Eye-Tracking (RCA-ET).
Handles loading and preprocessing of PoTeC eye-tracking data.
"""

import os
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from pathlib import Path
import logging
import json

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PoTeCDataProcessor:
    """
    Data processor for PoTeC eye-tracking dataset.
    
    Each TSV file represents one reading session (one reader, one text).
    Files contain word-level data with eye-gaze metrics and comprehension scores.
    """
    
    def __init__(self, data_dir: str):
        """
        Initialize the data processor.
        
        Args:
            data_dir: Path to directory containing TSV files
        """
        self.data_dir = Path(data_dir)
        self.eye_gaze_columns = ['FFD', 'FPRT', 'TFT', 'TFC', 'RRT']
        self.text_columns = ['word', 'text_id']
        self.target_column = 'mean_acc_tq'
        self.comprehension_threshold = 0.67
        
    def load_single_file(self, file_path: str) -> pd.DataFrame:
        """
        Load a single TSV file.
        
        Args:
            file_path: Path to the TSV file
            
        Returns:
            DataFrame with the loaded data
        """
        try:

            df = pd.read_csv(
                file_path, sep='\t',
                keep_default_na=False,
                na_values=['#N/A', '#N/A N/A', '#NA', '-1.#IND', '-1.#QNAN', '-NaN', '-nan',
                       '1.#IND', '1.#QNAN', '<NA>', 'N/A', 'NA', 'NaN', 'None', 'n/a',
                       'nan', ''],
                encoding='utf-8'
            )

            logger.info(f"Loaded {file_path} with {len(df)} rows")
            return df
        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
            return pd.DataFrame()
    
    def extract_features_from_file(self, file_path: str) -> Dict:
        """
        Extract features from a single TSV file.
        
        Args:
            file_path: Path to the TSV file
            
        Returns:
            Dictionary containing:
            - text: List of words
            - eye_gaze_features: Array of eye-gaze metrics
            - comprehension_score: Mean accuracy score
            - label: Binary comprehension label (0 or 1)
            - text_id: Text identifier
            - reader_id: Reader identifier
        """
        df = self.load_single_file(file_path)
        
        if df.empty:
            return None
            
        # Extract text sequence
        text_sequence = df['word'].tolist()
        
        # Extract eye-gaze features
        eye_gaze_data = df[self.eye_gaze_columns].values
        
        # Get comprehension score and create label
        comprehension_score = df[self.target_column].iloc[0]  # Same for all rows in file
        label = 1 if comprehension_score >= self.comprehension_threshold else 0
        
        # Get metadata
        text_id = df['text_id'].iloc[0]
        reader_id = df['reader_id'].iloc[0] if 'reader_id' in df.columns else None
        
        return {
            'text': text_sequence,
            'eye_gaze_features': eye_gaze_data,
            'comprehension_score': comprehension_score,
            'label': label,
            'text_id': text_id,
            'reader_id': reader_id,
            'file_path': file_path
        }
    
    def get_all_file_paths(self) -> List[str]:
        """
        Get all TSV file paths in the data directory.
        
        Returns:
            List of file paths
        """
        tsv_files = list(self.data_dir.glob("*.tsv"))
        logger.info(f"Found {len(tsv_files)} TSV files")
        return [str(f) for f in tsv_files]
    
    def process_all_files(self) -> List[Dict]:
        """
        Process all TSV files in the data directory.
        
        Returns:
            List of feature dictionaries
        """
        file_paths = self.get_all_file_paths()
        processed_data = []
        
        for file_path in file_paths:
            features = self.extract_features_from_file(file_path)
            if features is not None:
                processed_data.append(features)
        
        logger.info(f"Successfully processed {len(processed_data)} files")
        return processed_data
    
    def normalize_eye_gaze_features(self, features_list: List[Dict]) -> List[Dict]:
        """
        Normalize eye-gaze features across all samples.
        
        Args:
            features_list: List of feature dictionaries
            
        Returns:
            List of feature dictionaries with normalized eye-gaze features
        """
        # Collect all eye-gaze data for normalization
        all_eye_gaze = np.concatenate([f['eye_gaze_features'] for f in features_list])
        
        # Calculate normalization parameters
        mean = np.nanmean(all_eye_gaze, axis=0)
        std = np.nanstd(all_eye_gaze, axis=0)
        
        # Avoid division by zero
        std = np.where(std == 0, 1, std)
        
        # Normalize each sample
        for features in features_list:
            eye_gaze = features['eye_gaze_features']
            # Handle NaN values by replacing with mean
            eye_gaze = np.where(np.isnan(eye_gaze), mean, eye_gaze)
            # Normalize
            normalized_eye_gaze = (eye_gaze - mean) / std
            features['eye_gaze_features'] = normalized_eye_gaze
        
        logger.info("Normalized eye-gaze features")
        return features_list
    
    def get_data_statistics(self, features_list: List[Dict]) -> Dict:
        """
        Get statistics about the processed data.
        
        Args:
            features_list: List of feature dictionaries
            
        Returns:
            Dictionary with data statistics
        """
        labels = [f['label'] for f in features_list]
        comprehension_scores = [f['comprehension_score'] for f in features_list]
        text_lengths = [len(f['text']) for f in features_list]
        
        stats = {
            'total_samples': len(features_list),
            'high_comprehension_samples': sum(labels),
            'low_comprehension_samples': len(labels) - sum(labels),
            'comprehension_score_mean': np.mean(comprehension_scores),
            'comprehension_score_std': np.std(comprehension_scores),
            'text_length_mean': np.mean(text_lengths),
            'text_length_std': np.std(text_lengths),
            'text_length_min': np.min(text_lengths),
            'text_length_max': np.max(text_lengths)
        }
        
        return stats
    
    def create_json_file(self, features_list: List[Dict], file_path: str):
        """
        Create a JSON file from the features list.
        """
        def convert(obj):
            # Convert numpy arrays to lists
            if isinstance(obj, np.ndarray):
                return obj.tolist()


            # Convert numpy scalar types to Python scalars
            if isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)

            if isinstance(obj, (np.floating, np.float32, np.float64)):
                return float(obj)

            if isinstance(obj, (np.bool_)):
                return bool(obj)


            # Anything else will raise an error
            raise TypeError(f"Type {type(obj)} not serializable")

        with open(file_path, 'w') as f:
            json.dump(features_list, f, indent=2, default=convert)


def main():
    """Example usage of the data processor."""


    data_dir = "/Users/divyanshu/Projects/rca_et/data/reading_measures_merged"
    json_file_path = "/Users/divyanshu/Projects/rca_et/data/json/features_list.json"

    processor = PoTeCDataProcessor(data_dir)
    
    single_file_df = processor.load_single_file(data_dir + "/reader0_p3_merged.tsv")

    non_strings = single_file_df[~single_file_df['word'].apply(lambda x: isinstance(x, str))]

    print(f"Number of non-string entries: {len(non_strings)}")
    print(non_strings)
    


if __name__ == "__main__":
    main()
