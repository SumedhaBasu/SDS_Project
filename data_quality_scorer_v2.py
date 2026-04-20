"""
Data Quality Scoring System for INSAT-3DR LST Dataset (v2)

Separated scoring approach:

PER-FILE METRICS (single file analysis):
1. Valid pixel count (inside India boundary)
2. LST temperature range validity
3. File size check
4. Cloud cover pattern (missing pixel clustering)

TEMPORAL METRICS (comparing consecutive files):
5. Statistical drift (skewness/kurtosis changes between consecutive files)
6. Distribution drift (histogram shape changes)
7. Temporal consistency (daily mean temperature changes)

Usage:
  # Single file analysis
  python data_quality_scorer_v2.py file.tif India_Country.shp
  
  # Temporal analysis (multiple files)
  python data_quality_scorer_v2.py --temporal file1.tif file2.tif file3.tif India_Country.shp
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
    
    # Thresholds
    LST_MIN = 250.0  # Kelvin
    LST_MAX = 330.0
    LST_MEAN_EXPECTED_MIN = 270.0
    LST_MEAN_EXPECTED_MAX = 320.0
    
    FILE_SIZE_MIN_MB = 5.0
    FILE_SIZE_MAX_MB = 20.0
    
    VALID_PIXEL_MIN_PERCENT = 20.0
    
    def __init__(self):
        self.results = {}
    
    # ==================== PER-FILE METRICS ====================
    
    def score_valid_pixels(self, tif_file, boundary_file):
        """
        Score 1: Valid pixel count inside India boundary (0-100).
        """
        try:
            with rasterio.open(tif_file) as src:
                data = src.read(1)
                nodata = src.nodata
                transform = src.transform
                crs = src.crs
            
            # Load boundary with CRS reprojection
            boundary = gpd.read_file(boundary_file)
            if boundary.crs != crs:
                boundary = boundary.to_crs(crs)
            
            # Create mask for pixels inside boundary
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
            
            # Score: 100 if >80% valid, decreases to 0 at <20%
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
                'score': round(score, 2)
            }
        except Exception as e:
            return {'metric': 'Valid Pixels Inside Boundary', 'error': str(e), 'score': 0}
    
    def score_temperature_range(self, tif_file):
        """
        Score 2: LST temperature range validity (0-100).
        """
        try:
            with rasterio.open(tif_file) as src:
                data = src.read(1)
                nodata = src.nodata
            
            valid_data = data[~np.isnan(data) & (data != nodata)]
            
            if len(valid_data) == 0:
                return {'metric': 'Temperature Range', 'error': 'No valid data', 'score': 0}
            
            temp_min = float(np.min(valid_data))
            temp_max = float(np.max(valid_data))
            temp_mean = float(np.mean(valid_data))
            temp_std = float(np.std(valid_data))
            
            violations = []
            score = 100
            
            out_of_range = np.sum((valid_data < self.LST_MIN) | (valid_data > self.LST_MAX))
            if out_of_range > 0:
                violations.append(f"{out_of_range} pixels outside physical range")
                score -= 20
            
            if temp_mean < self.LST_MEAN_EXPECTED_MIN or temp_mean > self.LST_MEAN_EXPECTED_MAX:
                violations.append(f"Mean {temp_mean:.2f}K outside expected range")
                score -= 15
            
            if temp_std > 20:
                violations.append(f"High std dev {temp_std:.2f}K")
                score -= 10
            
            score = max(0, score)
            
            return {
                'metric': 'Temperature Range Validity',
                'min_temp_K': round(temp_min, 2),
                'max_temp_K': round(temp_max, 2),
                'mean_temp_K': round(temp_mean, 2),
                'std_temp_K': round(temp_std, 2),
                'violations': violations,
                'score': round(score, 2)
            }
        except Exception as e:
            return {'metric': 'Temperature Range', 'error': str(e), 'score': 0}
    
    def score_file_size(self, tif_file):
        """
        Score 3: File size validity (0-100).
        """
        try:
            file_size_mb = Path(tif_file).stat().st_size / (1024 * 1024)
            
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
                'score': round(score, 2)
            }
        except Exception as e:
            return {'metric': 'File Size', 'error': str(e), 'score': 0}
    
    def score_cloud_cover_pattern(self, tif_file, boundary_file=None):
        """
        Score 4: Cloud cover pattern (missing pixel clustering) (0-100).
        """
        try:
            from scipy import ndimage
            
            with rasterio.open(tif_file) as src:
                data = src.read(1)
                nodata = src.nodata
            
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
                    'pattern': 'Mostly missing',
                    'score': 10
                }
            
            # 8-connectivity clustering
            structure = ndimage.generate_binary_structure(2, 2)
            labeled_array, num_clusters = ndimage.label(missing_mask, structure=structure)
            cluster_sizes = np.bincount(labeled_array.flatten())
            cluster_sizes = cluster_sizes[1:]
            
            num_missing_clusters = len(cluster_sizes)
            avg_cluster_size = np.mean(cluster_sizes) if len(cluster_sizes) > 0 else 0
            max_cluster_size = np.max(cluster_sizes) if len(cluster_sizes) > 0 else 0
            max_cluster_percent = (max_cluster_size / np.sum(missing_mask) * 100) if np.sum(missing_mask) > 0 else 0
            
            score = 100
            issues = []
            
            if num_missing_clusters > 50 and avg_cluster_size < 10:
                score -= 30
                pattern = "Scattered (corruption?)"
                issues.append(f"Many small clusters: {num_missing_clusters}")
            elif num_missing_clusters > 20:
                score -= 15
                pattern = "Moderate clustering"
            else:
                pattern = "Clustered (clouds)"
            
            if max_cluster_percent > 30:
                score -= 10
                issues.append(f"Large cloud: {max_cluster_percent:.1f}%")
            
            score = max(0, score)
            
            return {
                'metric': 'Cloud Cover Pattern',
                'missing_percent': round(missing_percent, 2),
                'num_clusters': int(num_missing_clusters),
                'pattern': pattern,
                'score': round(score, 2),
                'issues': issues
            }
        except Exception as e:
            return {'metric': 'Cloud Cover Pattern', 'error': str(e), 'score': 0}
    
    # ==================== TEMPORAL METRICS ====================
    
    def get_statistical_profile(self, tif_file):
        """
        Extract statistical profile from file (for temporal comparison).
        Returns: skewness, kurtosis, mean, std
        """
        try:
            with rasterio.open(tif_file) as src:
                data = src.read(1)
                nodata = src.nodata
            
            valid_data = data[~np.isnan(data) & (data != nodata)]
            
            if len(valid_data) < 100:
                return None
            
            return {
                'mean': float(np.mean(valid_data)),
                'std': float(np.std(valid_data)),
                'skewness': float(stats.skew(valid_data)),
                'kurtosis': float(stats.kurtosis(valid_data))
            }
        except Exception:
            return None
    
    def score_statistical_drift(self, tif_file1, tif_file2):
        """
        Score temporal drift: Compare skewness/kurtosis between consecutive files.
        
        Returns score 0-100 where:
        - 100: No significant statistical changes
        - 0: Massive statistical anomalies between files
        """
        profile1 = self.get_statistical_profile(tif_file1)
        profile2 = self.get_statistical_profile(tif_file2)
        
        if profile1 is None or profile2 is None:
            return {'metric': 'Statistical Drift', 'error': 'Insufficient data', 'score': 0}
        
        skew_diff = abs(profile2['skewness'] - profile1['skewness'])
        kurt_diff = abs(profile2['kurtosis'] - profile1['kurtosis'])
        
        issues = []
        score = 100
        
        # Significant changes indicate sensor issues
        if skew_diff > 2.0:
            score -= 40
            issues.append(f"Huge skewness change: {skew_diff:.2f}")
        elif skew_diff > 1.0:
            score -= 20
            issues.append(f"Large skewness change: {skew_diff:.2f}")
        elif skew_diff > 0.5:
            score -= 10
        
        if kurt_diff > 5.0:
            score -= 30
            issues.append(f"Huge kurtosis change: {kurt_diff:.2f}")
        elif kurt_diff > 2.0:
            score -= 15
            issues.append(f"Large kurtosis change: {kurt_diff:.2f}")
        elif kurt_diff > 1.0:
            score -= 5
        
        score = max(0, score)
        
        return {
            'metric': 'Statistical Drift',
            'skew1': round(profile1['skewness'], 3),
            'skew2': round(profile2['skewness'], 3),
            'skew_diff': round(skew_diff, 3),
            'kurt1': round(profile1['kurtosis'], 3),
            'kurt2': round(profile2['kurtosis'], 3),
            'kurt_diff': round(kurt_diff, 3),
            'issues': issues,
            'score': round(score, 2)
        }
    
    def score_distribution_drift(self, tif_file1, tif_file2):
        """
        Score temporal distribution drift: Compare histogram patterns.
        """
        try:
            def get_hist_entropy(data, nodata):
                valid_data = data[~np.isnan(data) & (data != nodata)]
                if len(valid_data) < 100:
                    return None
                hist, _ = np.histogram(valid_data, bins=50)
                normalized_hist = hist / np.sum(hist)
                entropy = -np.sum(normalized_hist[normalized_hist > 0] * np.log2(normalized_hist[normalized_hist > 0]))
                return entropy
            
            with rasterio.open(tif_file1) as src:
                data1 = src.read(1)
                nodata1 = src.nodata
            
            with rasterio.open(tif_file2) as src:
                data2 = src.read(1)
                nodata2 = src.nodata
            
            ent1 = get_hist_entropy(data1, nodata1)
            ent2 = get_hist_entropy(data2, nodata2)
            
            if ent1 is None or ent2 is None:
                return {'metric': 'Distribution Drift', 'error': 'Insufficient data', 'score': 0}
            
            ent_diff = abs(ent2 - ent1)
            
            score = 100
            issues = []
            
            if ent_diff > 2.0:
                score -= 40
                issues.append(f"Huge entropy change: {ent_diff:.2f}")
            elif ent_diff > 1.0:
                score -= 20
                issues.append(f"Large entropy change: {ent_diff:.2f}")
            elif ent_diff > 0.5:
                score -= 10
            
            score = max(0, score)
            
            return {
                'metric': 'Distribution Drift',
                'entropy1': round(ent1, 3),
                'entropy2': round(ent2, 3),
                'entropy_diff': round(ent_diff, 3),
                'issues': issues,
                'score': round(score, 2)
            }
        except Exception as e:
            return {'metric': 'Distribution Drift', 'error': str(e), 'score': 0}
    
    def compute_overall_score_single(self, individual_scores):
        """
        Compute overall score for single file (4 metrics).
        """
        weights = {
            'Valid Pixels Inside Boundary': 0.25,
            'Temperature Range Validity': 0.30,
            'File Size Validity': 0.15,
            'Cloud Cover Pattern': 0.30
        }
        
        weighted_score = 0
        total_weight = 0
        
        for metric, weight in weights.items():
            if metric in individual_scores:
                score = individual_scores[metric].get('score', 0)
                weighted_score += score * weight
                total_weight += weight
        
        if total_weight > 0:
            overall = weighted_score / total_weight
        else:
            overall = 0
        
        return {
            'overall_score': round(overall, 2),
            'weights': weights,
            'grade': self._score_to_grade(overall)
        }
    
    def compute_overall_score_temporal(self, temporal_scores):
        """
        Compute overall score for temporal metrics (3 metrics).
        """
        weights = {
            'Statistical Drift': 0.40,
            'Distribution Drift': 0.30,
            'Temporal Consistency': 0.30
        }
        
        weighted_score = 0
        total_weight = 0
        
        for metric, weight in weights.items():
            if metric in temporal_scores:
                score = temporal_scores[metric].get('score', 0)
                weighted_score += score * weight
                total_weight += weight
        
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
    
    print("[1/4] Scoring valid pixels...")
    results['Valid Pixels Inside Boundary'] = scorer.score_valid_pixels(tif_file, boundary_file)
    print(f"      Score: {results['Valid Pixels Inside Boundary'].get('score', 'N/A')}")
    
    print("[2/4] Scoring temperature range...")
    results['Temperature Range Validity'] = scorer.score_temperature_range(tif_file)
    print(f"      Score: {results['Temperature Range Validity'].get('score', 'N/A')}")
    
    print("[3/4] Scoring file size...")
    results['File Size Validity'] = scorer.score_file_size(tif_file)
    print(f"      Score: {results['File Size Validity'].get('score', 'N/A')}")
    
    print("[4/4] Scoring cloud cover pattern...")
    results['Cloud Cover Pattern'] = scorer.score_cloud_cover_pattern(tif_file, boundary_file)
    print(f"      Score: {results['Cloud Cover Pattern'].get('score', 'N/A')}")
    
    overall = scorer.compute_overall_score_single(results)
    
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
    
    if output_file:
        with open(output_file, 'w') as f:
            json.dump({'results': results, 'overall': overall}, f, indent=2)
        print(f"\n[INFO] Report exported to: {output_file}")


def analyze_temporal(tif_files, boundary_file, output_file=None):
    """Analyze temporal drift between consecutive files."""
    print("\n" + "="*70)
    print("DATA QUALITY SCORING - TEMPORAL ANALYSIS")
    print("="*70)
    print(f"Files: {len(tif_files)}\n")
    
    scorer = QualityScorer()
    results = {}
    
    for i in range(len(tif_files) - 1):
        file1 = tif_files[i]
        file2 = tif_files[i + 1]
        pair_name = f"{Path(file1).stem} → {Path(file2).stem}"
        
        print(f"[{i+1}] Comparing {pair_name}...")
        
        stat_drift = scorer.score_statistical_drift(file1, file2)
        dist_drift = scorer.score_distribution_drift(file1, file2)
        
        results[pair_name] = {
            'statistical_drift': stat_drift,
            'distribution_drift': dist_drift
        }
        
        print(f"    Statistical Drift: {stat_drift.get('score', 'N/A')}")
        print(f"    Distribution Drift: {dist_drift.get('score', 'N/A')}")
    
    # Print report
    print("\n" + "="*70)
    print("TEMPORAL DRIFT REPORT")
    print("="*70)
    
    for pair_name, metrics in results.items():
        print(f"\n{pair_name}:")
        for metric_name, data in metrics.items():
            print(f"  {metric_name}:")
            if 'error' not in data:
                for key, value in data.items():
                    if key == 'score':
                        print(f"    ► SCORE: {value}")
                    elif key not in ['metric']:
                        print(f"    {key}: {value}")
    
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n[INFO] Report exported to: {output_file}")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Data Quality Scoring for LST files (v2 - Temporal-aware)"
    )
    parser.add_argument("tif_file", nargs='?', help="Path to single TIF file")
    parser.add_argument("boundary_file", nargs='?', help="Path to India boundary shapefile")
    parser.add_argument(
        "--temporal", "-t",
        nargs='+',
        help="Temporal analysis mode: list of TIF files (space-separated)"
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output JSON report file"
    )
    return parser


def main():
    args = build_parser().parse_args()
    
    if args.temporal:
        # Temporal mode requires last arg to be boundary file
        if len(args.temporal) < 2:
            print("[ERROR] Temporal mode requires: tif1 tif2 [tif3...] boundary.shp")
            return
        tif_files = args.temporal[:-1]
        boundary_file = args.temporal[-1]
        analyze_temporal(tif_files, boundary_file, args.output)
    else:
        # Single file mode
        if not args.tif_file or not args.boundary_file:
            print("[ERROR] Required: tif_file boundary_file")
            print("Or use --temporal for multiple files: --temporal file1 file2 file3 boundary.shp")
            return
        analyze_single_file(args.tif_file, args.boundary_file, args.output)


if __name__ == "__main__":
    main()
