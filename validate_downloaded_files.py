"""
Post-download file validation - check downloaded files for size/integrity.

This script validates files AFTER they've been downloaded to disk,
checking for size violations, missing files, and data integrity.

Usage:
  python validate_downloaded_files.py /path/to/downloaded/files --min-size 5 --max-size 20
  python validate_downloaded_files.py /path/to/downloaded/files --check-hash --hash-file hashes.json
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from collections import defaultdict


def format_size(size_bytes):
    """Format bytes into human-readable size."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.2f} TB"


def get_file_hash(file_path, algorithm='md5'):
    """Compute hash of a file."""
    hasher = hashlib.new(algorithm)
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_files(
    directory,
    min_size_mb=None,
    max_size_mb=None,
    pattern='*.h5',
    recursive=True,
    check_hash=False,
    hash_file=None
):
    """
    Validate downloaded files by size and optionally by hash.
    
    Args:
        directory: Path to directory containing downloaded files
        min_size_mb: Minimum file size in MB (or None for no minimum)
        max_size_mb: Maximum file size in MB (or None for no maximum)
        pattern: File pattern to match (e.g., '*.h5')
        recursive: Whether to search recursively in subdirectories
        check_hash: Whether to validate file hashes
        hash_file: Path to JSON file with expected hashes
    
    Returns:
        Dictionary with validation results
    """
    dir_path = Path(directory)
    if not dir_path.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")
    
    # Find files
    if recursive:
        files = list(dir_path.rglob(pattern))
    else:
        files = list(dir_path.glob(pattern))
    
    if not files:
        print(f"[WARNING] No files matching '{pattern}' found in {directory}")
        return {
            'total_files': 0,
            'valid_files': 0,
            'invalid_files': 0,
            'issues': []
        }
    
    # Load hash file if provided
    expected_hashes = {}
    if check_hash and hash_file:
        try:
            with open(hash_file, 'r') as f:
                expected_hashes = json.load(f)
            print(f"[INFO] Loaded {len(expected_hashes)} expected hashes from {hash_file}")
        except Exception as e:
            print(f"[WARNING] Could not load hash file: {e}")
    
    # Validation results
    results = {
        'total_files': len(files),
        'valid_files': 0,
        'invalid_files': 0,
        'size_violations': [],
        'hash_mismatches': [],
        'missing_hashes': [],
        'issues': []
    }
    
    print("\n" + "="*70)
    print("FILE VALIDATION REPORT")
    print("="*70)
    print(f"Directory: {directory}")
    print(f"Total files found: {len(files)}")
    if min_size_mb is not None or max_size_mb is not None:
        min_txt = f"{min_size_mb} MB" if min_size_mb is not None else "-inf"
        max_txt = f"{max_size_mb} MB" if max_size_mb is not None else "+inf"
        print(f"Size filter: {min_txt} to {max_txt}")
    print("-"*70)
    
    for file_path in sorted(files):
        file_size_bytes = file_path.stat().st_size
        file_size_mb = file_size_bytes / (1024 * 1024)
        file_name = file_path.name
        
        is_valid = True
        issues = []
        
        # Check size
        if min_size_mb is not None and file_size_mb < min_size_mb:
            is_valid = False
            issues.append(f"Below min size: {format_size(file_size_bytes)} < {min_size_mb} MB")
            results['size_violations'].append({
                'file': file_name,
                'size_mb': file_size_mb,
                'violation': 'below_minimum'
            })
        
        if max_size_mb is not None and file_size_mb > max_size_mb:
            is_valid = False
            issues.append(f"Above max size: {format_size(file_size_bytes)} > {max_size_mb} MB")
            results['size_violations'].append({
                'file': file_name,
                'size_mb': file_size_mb,
                'violation': 'above_maximum'
            })
        
        # Check hash
        if check_hash:
            if file_name in expected_hashes:
                actual_hash = get_file_hash(str(file_path))
                expected_hash = expected_hashes[file_name]
                if actual_hash != expected_hash:
                    is_valid = False
                    issues.append(f"Hash mismatch: {actual_hash} != {expected_hash}")
                    results['hash_mismatches'].append({
                        'file': file_name,
                        'expected': expected_hash,
                        'actual': actual_hash
                    })
            else:
                results['missing_hashes'].append(file_name)
        
        # Report
        status = "✓ VALID" if is_valid else "✗ INVALID"
        print(f"\n{status}: {file_name}")
        print(f"  Size: {format_size(file_size_bytes)}")
        for issue in issues:
            print(f"  [!] {issue}")
        
        if is_valid:
            results['valid_files'] += 1
        else:
            results['invalid_files'] += 1
            results['issues'].append({
                'file': file_name,
                'size_mb': file_size_mb,
                'issues': issues
            })
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Valid files:        {results['valid_files']}/{len(files)}")
    print(f"Invalid files:      {results['invalid_files']}/{len(files)}")
    if results['size_violations']:
        print(f"Size violations:    {len(results['size_violations'])}")
    if results['hash_mismatches']:
        print(f"Hash mismatches:    {len(results['hash_mismatches'])}")
    if results['missing_hashes']:
        print(f"Missing hashes:     {len(results['missing_hashes'])}")
    print("="*70)
    
    return results


def build_parser():
    parser = argparse.ArgumentParser(
        description="Validate downloaded files by size and optional hash check."
    )
    parser.add_argument("directory", help="Directory containing downloaded files")
    parser.add_argument(
        "--min-size",
        type=float,
        default=None,
        help="Minimum file size in MB (default: no minimum)"
    )
    parser.add_argument(
        "--max-size",
        type=float,
        default=None,
        help="Maximum file size in MB (default: no maximum)"
    )
    parser.add_argument(
        "--pattern",
        default="*.h5",
        help="File pattern to match (default: *.h5)"
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Do not search subdirectories"
    )
    parser.add_argument(
        "--check-hash",
        action="store_true",
        help="Validate file hashes"
    )
    parser.add_argument(
        "--hash-file",
        default=None,
        help="Path to JSON file with expected hashes {filename: hash}"
    )
    parser.add_argument(
        "--export",
        default=None,
        help="Export validation results to JSON file"
    )
    return parser


def main():
    args = build_parser().parse_args()
    
    results = validate_files(
        directory=args.directory,
        min_size_mb=args.min_size,
        max_size_mb=args.max_size,
        pattern=args.pattern,
        recursive=not args.no_recursive,
        check_hash=args.check_hash,
        hash_file=args.hash_file
    )
    
    # Export if requested
    if args.export:
        with open(args.export, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n[INFO] Results exported to: {args.export}")


if __name__ == "__main__":
    main()
