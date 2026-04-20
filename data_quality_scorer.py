"""
Data Quality Scoring System for INSAT-3DR LST Dataset

Computes multi-dimensional quality scores for LST files:
1. Valid pixel count (inside India boundary)
2. LST temperature range validity
3. File size check
4. Statistical stability (z-score analysis)
5. Data distribution trend
6. Cloud cover pattern (missing pixel clustering)
7. Temporal consistency (day-to-day variations)

Usage:
  python data_quality_scorer.py file.tif India_Country.shp
  python data_quality_scorer.py file.tif India_Country.shp --batch-dir ./converted_files
"""

import argparse
import json
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import rasterio
from rasterio.features import geometry_mask
import geopandas as gpd
from scipy import stats
from collections import defaultdict


class QualityScorer:
    """Computes quality scores for LST files."""
    
    # Thresholds and acceptable ranges
    LST_MIN = 250.0  # Kelvin (~-23°C)
    LST_MAX = 330.0  # Kelvin (~57°C)
    LST_MEAN_EXPECTED_MIN = 270.0  # Expected mean for India region
    LST_MEAN_EXPECTED_MAX = 320.0
    
    FILE_SIZE_MIN_MB = 5.0
    FILE_SIZE_MAX_MB = 20.0
    
    VALID_PIXEL_MIN_PERCENT = 20.0  # At least 20% valid pixels
    
    def __init__(self):
        """Initialize scorer."""
        self.results = {}
        self.all_daily_means = defaultdict(list)  # For temporal consistency
    
    def score_valid_pixels(self, tif_file, boundary_file):
        """
        Score 1: Valid pixel count inside India boundary.
        
        Args:
            tif_file: Path to clipped TIF file
            boundary_file: Path to India boundary shapefile
            
        Returns:
            Dictionary with metric and score (0-100)
        """
        try:
            with rasterio.open(tif_file) as src:
                data = src.read(1)
                nodata = src.nodata
                transform = src.transform
                crs = src.crs
            
            # Load boundary and reproject to match TIF CRS
            boundary = gpd.read_file(boundary_file)
            if boundary.crs != crs:
                boundary = boundary.to_crs(crs)
            
            # Create mask for pixels inside boundary (invert=True means inside geometry)
            boundary_mask = geometry_mask(
                boundary.geometry,
                out_shape=data.shape,
                transform=transform,
                invert=True
            )
            
            # Count pixels only inside boundary
            total_pixels_inside = np.sum(boundary_mask)
            valid_pixels = np.sum(~np.isnan(data[boundary_mask]) & (data[boundary_mask] != nodata))
            invalid_pixels = total_pixels_inside - valid_pixels
            valid_percent = (valid_pixels / total_pixels_inside * 100) if total_pixels_inside > 0 else 0
            
            # Score: 100 if >80% valid, decreases linearly to 0 at <20%
            if valid_percent >= 80:
                score = 100
            elif valid_percent >= self.VALID_PIXEL_MIN_PERCENT:
                score = ((valid_percent - self.VALID_PIXEL_MIN_PERCENT) / (80 - self.VALID_PIXEL_MIN_PERCENT)) * 100
            else:
                score = 0
            
            return {
                'metric': 'Valid Pixels Inside Boundary',
                'valid_pixels': int(valid_pixels),
                'invalid_pixels': int(invalid_pixels),
                'total_pixels_inside_boundary': int(total_pixels_inside),
                'valid_percent': round(valid_percent, 2),
                'score': round(score, 2),
                'threshold': f"{self.VALID_PIXEL_MIN_PERCENT}%-80%"
            }
        except Exception as e:
            return {
                'metric': 'Valid Pixels Inside Boundary',
                'error': str(e),
                'score': 0
            }
    
    def score_temperature_range(self, tif_file):
        """
        Score 2: LST temperature range validity.
        
        Checks:
        - All values within physical limits (LST_MIN to LST_MAX)
        - Mean is in expected range for India
        - Standard deviation reasonable
        
        Args:
            tif_file: Path to clipped TIF file
            
        Returns:
            Dictionary with metric and score
        """
        try:
            with rasterio.open(tif_file) as src:
                data = src.read(1)
                nodata = src.nodata
            
            # Get valid data
            valid_data = data[~np.isnan(data) & (data != nodata)]
            
            if len(valid_data) == 0:
                return {'metric': 'Temperature Range', 'error': 'No valid data', 'score': 0}
            
            temp_min = float(np.min(valid_data))
            temp_max = float(np.max(valid_data))
            temp_mean = float(np.mean(valid_data))
            temp_std = float(np.std(valid_data))
            
            # Violations
            violations = []
            score = 100
            
            # Check physical limits
            out_of_range = np.sum((valid_data < self.LST_MIN) | (valid_data > self.LST_MAX))
            if out_of_range > 0:
                violations.append(f"{out_of_range} pixels outside physical range")
                score -= 20
            
            # Check mean is reasonable
            if temp_mean < self.LST_MEAN_EXPECTED_MIN or temp_mean > self.LST_MEAN_EXPECTED_MAX:
                violations.append(f"Mean {temp_mean:.2f}K outside expected range")
                score -= 15
            
            # Check std is reasonable (not too high)
            if temp_std > 20:
                violations.append(f"High std dev {temp_std:.2f}K (possible artifacts)")
                score -= 10
            
            score = max(0, score)
            
            return {
                'metric': 'Temperature Range Validity',
                'min_temp_K': round(temp_min, 2),
                'max_temp_K': round(temp_max, 2),
                'mean_temp_K': round(temp_mean, 2),
                'std_temp_K': round(temp_std, 2),
                'mean_temp_C': round(temp_mean - 273.15, 2),
                'violations': violations,
                'score': round(score, 2),
                'expected_range': f"{self.LST_MEAN_EXPECTED_MIN}K-{self.LST_MEAN_EXPECTED_MAX}K"
            }
        except Exception as e:
            return {'metric': 'Temperature Range', 'error': str(e), 'score': 0}
    
    def score_file_size(self, tif_file):
        """
        Score 3: File size validity.
        
        Checks:
        - File is within expected size range (indicates proper compression/no corruption)
        
        Args:
            tif_file: Path to clipped TIF file
            
        Returns:
            Dictionary with metric and score
        """
        try:
            file_size_mb = Path(tif_file).stat().st_size / (1024 * 1024)
            
            # Score: 100 if within range, 50 if slightly outside, 0 if far outside
            if self.FILE_SIZE_MIN_MB <= file_size_mb <= self.FILE_SIZE_MAX_MB:
                score = 100
            elif 3 <= file_size_mb <= 30:
                score = 50
            else:
                score = 20
            
            status = "Normal" if score == 100 else ("Marginal" if score == 50 else "Suspicious")
            
            return {
                'metric': 'File Size Validity',
                'file_size_mb': round(file_size_mb, 2),
                'status': status,
                'score': round(score, 2),
                'expected_range': f"{self.FILE_SIZE_MIN_MB}-{self.FILE_SIZE_MAX_MB} MB"
            }
        except Exception as e:
            return {'metric': 'File Size', 'error': str(e), 'score': 0}
    
    def score_statistical_stability(self, tif_file):
        """
        Score 4: Statistical stability using z-score analysis.
        
        Checks:
        - Outliers detected via z-score (|z| > 3)
        - Skewness and kurtosis (should be close to normal)
        
        Args:
            tif_file: Path to clipped TIF file
            
        Returns:
            Dictionary with metric and score
        """
        try:
            with rasterio.open(tif_file) as src:
                data = src.read(1)
                nodata = src.nodata
            
            valid_data = data[~np.isnan(data) & (data != nodata)]
            
            if len(valid_data) < 100:
                return {'metric': 'Statistical Stability', 'error': 'Insufficient data', 'score': 0}
            
            # Z-score analysis
            z_scores = np.abs(stats.zscore(valid_data))
            outliers_3sigma = np.sum(z_scores > 3)
            outliers_2sigma = np.sum(z_scores > 2)
            outlier_percent = (outliers_3sigma / len(valid_data)) * 100
            
            # Skewness and kurtosis (should be close to 0 for normal)
            skewness = float(stats.skew(valid_data))
            kurtosis = float(stats.kurtosis(valid_data))
            
            # Score
            score = 100
            issues = []
            
            if outlier_percent > 2:
                score -= min(30, outlier_percent * 5)
                issues.append(f"High outliers: {outlier_percent:.2f}% (>3σ)")
            
            if abs(skewness) > 1:
                score -= 15
                issues.append(f"Skewed distribution: {skewness:.2f}")
            
            if abs(kurtosis) > 2:
                score -= 10
                issues.append(f"Heavy tails: kurtosis {kurtosis:.2f}")
            
            score = max(0, score)
            
            return {
                'metric': 'Statistical Stability',
                'outliers_3sigma_count': int(outliers_3sigma),
                'outliers_3sigma_percent': round(outlier_percent, 2),
                'outliers_2sigma_count': int(outliers_2sigma),
                'skewness': round(skewness, 3),
                'kurtosis': round(kurtosis, 3),
                'issues': issues,
                'score': round(score, 2),
                'interpretation': 'Normal' if abs(skewness) < 0.5 and abs(kurtosis) < 1 else 'Anomalous'
            }
        except Exception as e:
            return {'metric': 'Statistical Stability', 'error': str(e), 'score': 0}
    
    def score_distribution_trend(self, tif_file):
        """
        Score 5: Data distribution trend analysis.
        
        Checks:
        - Histogram shows expected unimodal or bimodal pattern
        - Avoids flat/uniform distribution (indicates potential issues)
        
        Args:
            tif_file: Path to clipped TIF file
            
        Returns:
            Dictionary with metric and score
        """
        try:
            with rasterio.open(tif_file) as src:
                data = src.read(1)
                nodata = src.nodata
            
            valid_data = data[~np.isnan(data) & (data != nodata)]
            
            if len(valid_data) < 100:
                return {'metric': 'Distribution Trend', 'error': 'Insufficient data', 'score': 0}
            
            # Create histogram
            hist, bin_edges = np.histogram(valid_data, bins=50)
            
            # Analyze distribution
            max_bin_count = np.max(hist)
            bins_with_data = np.sum(hist > 0)
            occupancy = bins_with_data / len(hist) * 100
            
            # Check for modes (peaks)
            # Calculate gradient to find peaks
            hist_smooth = np.convolve(hist, np.ones(3)/3, mode='same')
            peaks = np.sum((hist_smooth[1:-1] > hist_smooth[:-2]) & (hist_smooth[1:-1] > hist_smooth[2:]))
            
            # Score: prefer concentrated distribution (few peaks) over spread out
            score = 100
            issues = []
            
            if occupancy > 80:
                score -= 20
                issues.append(f"Flat distribution: {occupancy:.1f}% bins occupied")
            elif peaks > 3:
                score -= 15
                issues.append(f"Multiple peaks ({peaks}): irregular pattern")
            
            # Entropy-like measure (spread)
            normalized_hist = hist / np.sum(hist)
            entropy = -np.sum(normalized_hist[normalized_hist > 0] * np.log2(normalized_hist[normalized_hist > 0]))
            max_entropy = np.log2(len(hist))
            entropy_ratio = entropy / max_entropy
            
            if entropy_ratio > 0.7:
                score -= 10
                issues.append(f"High entropy: flat/uniform pattern")
            
            score = max(0, score)
            
            return {
                'metric': 'Data Distribution Trend',
                'num_bins_with_data': int(bins_with_data),
                'total_bins': len(hist),
                'occupancy_percent': round(occupancy, 2),
                'num_peaks': int(peaks),
                'entropy_ratio': round(entropy_ratio, 3),
                'issues': issues,
                'score': round(score, 2),
                'pattern': 'Concentrated' if score > 75 else ('Normal' if score > 50 else 'Flat/Anomalous')
            }
        except Exception as e:
            return {'metric': 'Distribution Trend', 'error': str(e), 'score': 0}
    
    def score_cloud_cover_pattern(self, tif_file, boundary_file=None):
        """
        Score 6: Cloud cover pattern analysis (missing pixel clustering).
        
        Checks:
        - Whether missing pixels are clustered (likely clouds) or scattered (likely corrupted)
        - Uses spatial clustering analysis
        
        Args:
            tif_file: Path to clipped TIF file
            boundary_file: Optional boundary for masking
            
        Returns:
            Dictionary with metric and score
        """
        try:
            with rasterio.open(tif_file) as src:
                data = src.read(1)
                nodata = src.nodata
            
            # Create missing pixel mask
            missing_mask = np.isnan(data) | (data == nodata)
            missing_percent = (np.sum(missing_mask) / data.size) * 100
            
            if missing_percent < 1:
                return {
                    'metric': 'Cloud Cover Pattern',
                    'missing_percent': round(missing_percent, 2),
                    'pattern': 'Minimal clouds',
                    'score': 100
                }
            
            if missing_percent > 95:
                return {
                    'metric': 'Cloud Cover Pattern',
                    'missing_percent': round(missing_percent, 2),
                    'pattern': 'Mostly missing (corrupted?)',
                    'score': 10
                }
            
            # Analyze clustering via connected components
            from scipy import ndimage
            labeled_array, num_clusters = ndimage.label(missing_mask)
            cluster_sizes = np.bincount(labeled_array.flatten())
            cluster_sizes = cluster_sizes[cluster_sizes > 0]  # Remove background
            
            # Statistics
            num_missing_clusters = len(cluster_sizes)
            avg_cluster_size = np.mean(cluster_sizes) if len(cluster_sizes) > 0 else 0
            max_cluster_size = np.max(cluster_sizes) if len(cluster_sizes) > 0 else 0
            max_cluster_percent = (max_cluster_size / np.sum(missing_mask) * 100) if np.sum(missing_mask) > 0 else 0
            
            # Score: prefer large clusters (clouds) over scattered
            score = 100
            pattern = "Scattered"
            issues = []
            
            # If clusters are very fragmented (many small clusters), likely data corruption
            if num_missing_clusters > 50 and avg_cluster_size < 10:
                score -= 30
                pattern = "Scattered (corruption?)"
                issues.append(f"Many small clusters: {num_missing_clusters} clusters, avg size {avg_cluster_size:.0f}")
            elif num_missing_clusters > 20:
                score -= 15
                pattern = "Moderate clustering"
                issues.append(f"Moderate fragmentation: {num_missing_clusters} clusters")
            else:
                pattern = "Clustered (typical clouds)"
            
            if max_cluster_percent > 30:
                score -= 10
                issues.append(f"Large single cloud: {max_cluster_percent:.1f}%")
            
            score = max(0, score)
            
            return {
                'metric': 'Cloud Cover Pattern',
                'missing_percent': round(missing_percent, 2),
                'num_clusters': int(num_missing_clusters),
                'avg_cluster_size': round(avg_cluster_size, 1),
                'max_cluster_size': int(max_cluster_size),
                'max_cluster_percent': round(max_cluster_percent, 2),
                'pattern': pattern,
                'issues': issues,
                'score': round(score, 2)
            }
        except Exception as e:
            return {'metric': 'Cloud Cover Pattern', 'error': str(e), 'score': 0}
    
    def score_temporal_consistency(self, tif_files, dates=None):
        """
        Score 7: Temporal consistency across files.
        
        Checks:
        - Day-to-day temperature variations are reasonable
        - No huge jumps between consecutive days
        
        Args:
            tif_files: List of TIF file paths (should be sorted chronologically)
            dates: Optional list of dates for each file
            
        Returns:
            Dictionary with metric and score
        """
        try:
            if len(tif_files) < 2:
                return {'metric': 'Temporal Consistency', 'files_analyzed': len(tif_files), 'score': 100}
            
            daily_means = []
            valid_files = []
            
            for tif_file in tif_files:
                with rasterio.open(tif_file) as src:
                    data = src.read(1)
                    nodata = src.nodata
                
                valid_data = data[~np.isnan(data) & (data != nodata)]
                if len(valid_data) > 0:
                    daily_means.append(float(np.mean(valid_data)))
                    valid_files.append(tif_file)
            
            if len(daily_means) < 2:
                return {'metric': 'Temporal Consistency', 'error': 'Insufficient valid files', 'score': 0}
            
            # Compute day-to-day differences
            diffs = np.diff(daily_means)
            abs_diffs = np.abs(diffs)
            
            max_diff = float(np.max(abs_diffs))
            mean_diff = float(np.mean(abs_diffs))
            std_diff = float(np.std(abs_diffs))
            
            # Count anomalies (huge jumps > 10K)
            anomalies = np.sum(abs_diffs > 10)
            anomaly_percent = (anomalies / len(diffs)) * 100
            
            # Score
            score = 100
            issues = []
            
            if max_diff > 15:
                score -= 20
                issues.append(f"Large jump detected: {max_diff:.2f}K")
            
            if anomaly_percent > 10:
                score -= 30
                issues.append(f"Multiple anomalies: {anomaly_percent:.1f}% of comparisons > 10K")
            
            score = max(0, score)
            
            return {
                'metric': 'Temporal Consistency',
                'files_analyzed': len(valid_files),
                'daily_mean_range_K': (round(np.min(daily_means), 2), round(np.max(daily_means), 2)),
                'max_day_to_day_diff_K': round(max_diff, 2),
                'mean_day_to_day_diff_K': round(mean_diff, 2),
                'std_day_to_day_diff_K': round(std_diff, 2),
                'anomalies_count': int(anomalies),
                'anomaly_percent': round(anomaly_percent, 2),
                'issues': issues,
                'score': round(score, 2),
                'stability': 'Stable' if score > 75 else ('Moderate' if score > 50 else 'Unstable')
            }
        except Exception as e:
            return {'metric': 'Temporal Consistency', 'error': str(e), 'score': 0}
    
    def compute_overall_score(self, individual_scores):
        """
        Compute overall quality score from individual metric scores.
        
        Weights can be adjusted based on priority.
        
        Args:
            individual_scores: Dictionary of {metric_name: score}
            
        Returns:
            Overall score (0-100) and weighted breakdown
        """
        # Default equal weights, can be customized
        weights = {
            'Valid Pixels Inside Boundary': 0.20,
            'Temperature Range Validity': 0.20,
            'File Size Validity': 0.10,
            'Statistical Stability': 0.15,
            'Data Distribution Trend': 0.10,
            'Cloud Cover Pattern': 0.15,
            'Temporal Consistency': 0.10  # Only if available
        }
        
        weighted_score = 0
        total_weight = 0
        
        for metric, weight in weights.items():
            if metric in individual_scores:
                score = individual_scores[metric].get('score', 0)
                weighted_score += score * weight
                total_weight += weight
        
        # Normalize if not all metrics present
        if total_weight > 0:
            overall = weighted_score / total_weight
        else:
            overall = 0
        
        return {
            'overall_score': round(overall, 2),
            'weights': weights,
            'grade': self._score_to_grade(overall)
        }
    
    @staticmethod
    def _score_to_grade(score):
        """Convert numerical score to letter grade."""
        if score >= 90:
            return 'A (Excellent)'
        elif score >= 80:
            return 'B (Good)'
        elif score >= 70:
            return 'C (Acceptable)'
        elif score >= 60:
            return 'D (Poor)'
        else:
            return 'F (Failed)'


def analyze_single_file(tif_file, boundary_file, output_file=None):
    """Analyze a single file."""
    print("\n" + "="*70)
    print("DATA QUALITY SCORING - SINGLE FILE")
    print("="*70)
    print(f"File: {tif_file}\n")
    
    scorer = QualityScorer()
    results = {}
    
    # Compute all scores
    print("[1/6] Scoring valid pixels...")
    results['Valid Pixels Inside Boundary'] = scorer.score_valid_pixels(tif_file, boundary_file)
    print(f"      Score: {results['Valid Pixels Inside Boundary'].get('score', 'N/A')}")
    
    print("[2/6] Scoring temperature range...")
    results['Temperature Range Validity'] = scorer.score_temperature_range(tif_file)
    print(f"      Score: {results['Temperature Range Validity'].get('score', 'N/A')}")
    
    print("[3/6] Scoring file size...")
    results['File Size Validity'] = scorer.score_file_size(tif_file)
    print(f"      Score: {results['File Size Validity'].get('score', 'N/A')}")
    
    print("[4/6] Scoring statistical stability...")
    results['Statistical Stability'] = scorer.score_statistical_stability(tif_file)
    print(f"      Score: {results['Statistical Stability'].get('score', 'N/A')}")
    
    print("[5/6] Scoring distribution trend...")
    results['Data Distribution Trend'] = scorer.score_distribution_trend(tif_file)
    print(f"      Score: {results['Data Distribution Trend'].get('score', 'N/A')}")
    
    print("[6/6] Scoring cloud cover pattern...")
    results['Cloud Cover Pattern'] = scorer.score_cloud_cover_pattern(tif_file, boundary_file)
    print(f"      Score: {results['Cloud Cover Pattern'].get('score', 'N/A')}")
    
    # Overall score
    individual_scores = {k: v for k, v in results.items() if isinstance(v, dict)}
    overall = scorer.compute_overall_score(individual_scores)
    
    # Print report
    print("\n" + "="*70)
    print("QUALITY REPORT")
    print("="*70)
    
    for metric, data in results.items():
        print(f"\n{metric}:")
        if 'error' not in data:
            for key, value in data.items():
                if key == 'score':
                    print(f"  ► SCORE: {value}")
                elif key not in ['metric']:
                    print(f"  {key}: {value}")
        else:
            print(f"  Error: {data['error']}")
    
    print("\n" + "="*70)
    print(f"OVERALL SCORE: {overall['overall_score']} ({overall['grade']})")
    print("="*70)
    
    # Export
    if output_file:
        with open(output_file, 'w') as f:
            json.dump({'results': results, 'overall': overall}, f, indent=2)
        print(f"\n[INFO] Report exported to: {output_file}")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Data Quality Scoring for LST files"
    )
    parser.add_argument("tif_file", help="Path to clipped TIF file")
    parser.add_argument("boundary_file", help="Path to India boundary shapefile")
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output JSON report file"
    )
    parser.add_argument(
        "--batch-dir",
        default=None,
        help="Batch process all TIF files in directory"
    )
    return parser


def main():
    args = build_parser().parse_args()
    
    if args.batch_dir:
        print("[TODO] Batch processing not yet implemented")
        print("Starting with single file analysis...")
    
    # Analyze single file
    output_file = args.output or f"quality_score_{Path(args.tif_file).stem}.json"
    analyze_single_file(args.tif_file, args.boundary_file, output_file)


if __name__ == "__main__":
    main()
