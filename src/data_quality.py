"""
Data Quality Validation Utilities for Mortgage Lending Prediction

This module provides comprehensive data quality checks and validation functions
for mortgage lending datasets using Snowpark DataFrames.
"""

from typing import Dict, List, Optional, Any, Tuple
from snowflake.snowpark import DataFrame, Session
from snowflake.snowpark.functions import col, count, countDistinct, sum as sum_, when, lit
from snowflake.snowpark.types import IntegerType, FloatType, DoubleType, DecimalType
import logging

logger = logging.getLogger(__name__)


class DataQualityChecker:
    """
    A comprehensive data quality checker for Snowpark DataFrames.
    
    This class provides various methods to validate data quality including
    null checks, duplicate detection, range validation, and categorical validation.
    """
    
    def __init__(self, session: Optional[Session] = None):
        """
        Initialize DataQualityChecker.
        
        Args:
            session: Snowpark session object (optional)
        """
        self.session = session
        self.quality_issues = []
    
    def check_nulls(self, df: DataFrame, columns: List[str]) -> Dict[str, int]:
        """
        Check for null values in specified columns.
        
        Args:
            df: Snowpark DataFrame to check
            columns: List of column names to check for nulls
            
        Returns:
            Dictionary mapping column names to null counts
            
        Example:
            >>> checker = DataQualityChecker()
            >>> null_counts = checker.check_nulls(df, ['LOAN_ID', 'LOAN_AMOUNT_000S'])
            >>> print(null_counts)
            {'LOAN_ID': 0, 'LOAN_AMOUNT_000S': 5}
        """
        null_counts = {}
        
        for column in columns:
            if column not in df.columns:
                logger.warning(f"Column '{column}' not found in DataFrame")
                continue
            
            null_count = df.filter(col(column).is_null()).count()
            null_counts[column] = null_count
            
            if null_count > 0:
                self.quality_issues.append({
                    'type': 'null_values',
                    'column': column,
                    'count': null_count,
                    'message': f"Found {null_count} null values in column '{column}'"
                })
        
        return null_counts
    
    def check_duplicates(self, df: DataFrame, key_columns: List[str]) -> int:
        """
        Check for duplicate records based on key columns.
        
        Args:
            df: Snowpark DataFrame to check
            key_columns: List of columns that should be unique
            
        Returns:
            Number of duplicate records found
            
        Example:
            >>> checker = DataQualityChecker()
            >>> dup_count = checker.check_duplicates(df, ['LOAN_ID'])
            >>> print(f"Found {dup_count} duplicates")
        """
        for column in key_columns:
            if column not in df.columns:
                logger.warning(f"Column '{column}' not found in DataFrame")
                return 0
        
        total_count = df.count()
        distinct_count = df.select(key_columns).distinct().count()
        duplicate_count = total_count - distinct_count
        
        if duplicate_count > 0:
            self.quality_issues.append({
                'type': 'duplicates',
                'columns': key_columns,
                'count': duplicate_count,
                'message': f"Found {duplicate_count} duplicate records based on {key_columns}"
            })
        
        return duplicate_count
    
    def check_value_ranges(
        self, 
        df: DataFrame, 
        column: str, 
        min_val: Optional[float] = None, 
        max_val: Optional[float] = None
    ) -> Tuple[int, int]:
        """
        Validate that numeric values fall within specified ranges.
        
        Args:
            df: Snowpark DataFrame to check
            column: Column name to validate
            min_val: Minimum allowed value (inclusive)
            max_val: Maximum allowed value (inclusive)
            
        Returns:
            Tuple of (below_min_count, above_max_count)
            
        Example:
            >>> checker = DataQualityChecker()
            >>> below, above = checker.check_value_ranges(df, 'APPLICANT_INCOME_000S', min_val=0)
            >>> print(f"Found {below} values below minimum")
        """
        if column not in df.columns:
            logger.warning(f"Column '{column}' not found in DataFrame")
            return (0, 0)
        
        below_min_count = 0
        above_max_count = 0
        
        if min_val is not None:
            below_min_count = df.filter(
                col(column).is_not_null() & (col(column) < min_val)
            ).count()
            
            if below_min_count > 0:
                self.quality_issues.append({
                    'type': 'range_violation',
                    'column': column,
                    'count': below_min_count,
                    'message': f"Found {below_min_count} values below minimum {min_val} in '{column}'"
                })
        
        if max_val is not None:
            above_max_count = df.filter(
                col(column).is_not_null() & (col(column) > max_val)
            ).count()
            
            if above_max_count > 0:
                self.quality_issues.append({
                    'type': 'range_violation',
                    'column': column,
                    'count': above_max_count,
                    'message': f"Found {above_max_count} values above maximum {max_val} in '{column}'"
                })
        
        return (below_min_count, above_max_count)
    
    def check_categorical_values(
        self, 
        df: DataFrame, 
        column: str, 
        allowed_values: List[str]
    ) -> int:
        """
        Validate that categorical column values are in the allowed set.
        
        Args:
            df: Snowpark DataFrame to check
            column: Column name to validate
            allowed_values: List of allowed categorical values
            
        Returns:
            Count of invalid values
            
        Example:
            >>> checker = DataQualityChecker()
            >>> invalid = checker.check_categorical_values(
            ...     df, 'MORTGAGERESPONSE', ['Approve', 'Deny']
            ... )
        """
        if column not in df.columns:
            logger.warning(f"Column '{column}' not found in DataFrame")
            return 0
        
        invalid_count = df.filter(
            col(column).is_not_null() & (~col(column).isin(allowed_values))
        ).count()
        
        if invalid_count > 0:
            # Get sample of invalid values
            invalid_values = df.filter(
                col(column).is_not_null() & (~col(column).isin(allowed_values))
            ).select(column).distinct().limit(10).collect()
            
            invalid_sample = [row[column] for row in invalid_values]
            
            self.quality_issues.append({
                'type': 'invalid_categorical',
                'column': column,
                'count': invalid_count,
                'allowed_values': allowed_values,
                'sample_invalid': invalid_sample,
                'message': f"Found {invalid_count} invalid values in '{column}'. "
                          f"Allowed: {allowed_values}, Sample invalid: {invalid_sample}"
            })
        
        return invalid_count
    
    def generate_quality_report(self, df: DataFrame) -> Dict[str, Any]:
        """
        Generate a comprehensive data quality report.
        
        Args:
            df: Snowpark DataFrame to analyze
            
        Returns:
            Dictionary containing quality metrics and statistics
            
        Example:
            >>> checker = DataQualityChecker()
            >>> report = checker.generate_quality_report(df)
            >>> print(f"Total rows: {report['row_count']}")
            >>> print(f"Total columns: {report['column_count']}")
        """
        report = {
            'row_count': df.count(),
            'column_count': len(df.columns),
            'columns': df.columns,
            'quality_issues': self.quality_issues.copy(),
            'column_stats': {}
        }
        
        # Generate basic statistics for each column
        for column in df.columns:
            col_stats = {
                'null_count': df.filter(col(column).is_null()).count(),
                'non_null_count': df.filter(col(column).is_not_null()).count(),
                'distinct_count': df.select(column).distinct().count()
            }
            
            # Calculate null percentage
            if report['row_count'] > 0:
                col_stats['null_percentage'] = (col_stats['null_count'] / report['row_count']) * 100
            else:
                col_stats['null_percentage'] = 0.0
            
            report['column_stats'][column] = col_stats
        
        # Add summary
        total_issues = len(self.quality_issues)
        report['summary'] = {
            'total_quality_issues': total_issues,
            'has_quality_issues': total_issues > 0
        }
        
        return report
    
    def clear_issues(self):
        """Clear the accumulated quality issues."""
        self.quality_issues = []


def validate_mortgage_data(df: DataFrame) -> Dict[str, Any]:
    """
    Validate mortgage lending data against business rules.
    
    This function performs comprehensive validation checks specific to mortgage data:
    - LOAN_ID uniqueness
    - LOAN_TYPE_NAME in valid set
    - LOAN_PURPOSE_NAME in valid set
    - APPLICANT_INCOME_000S >= 0
    - LOAN_AMOUNT_000S >= 0
    - MORTGAGERESPONSE in ['Approve', 'Deny']
    
    Args:
        df: Snowpark DataFrame containing mortgage data
        
    Returns:
        Dictionary containing validation results and any issues found
        
    Example:
        >>> results = validate_mortgage_data(df)
        >>> if results['is_valid']:
        ...     print("Data passed all validation checks")
        ... else:
        ...     print(f"Found {len(results['issues'])} validation issues")
    """
    checker = DataQualityChecker()
    validation_results = {
        'is_valid': True,
        'issues': [],
        'checks_performed': []
    }
    
    # Define valid categorical values
    valid_loan_types = [
        'Conventional',
        'FHA-insured',
        'VA-guaranteed',
        'FSA/RHS-guaranteed'
    ]
    
    valid_loan_purposes = [
        'Home purchase',
        'Home improvement',
        'Refinancing'
    ]
    
    valid_responses = ['Approve', 'Deny']
    
    # Check 1: LOAN_ID uniqueness
    logger.info("Checking LOAN_ID uniqueness...")
    duplicate_count = checker.check_duplicates(df, ['LOAN_ID'])
    validation_results['checks_performed'].append('LOAN_ID uniqueness')
    
    # Check 2: Required columns have no nulls
    logger.info("Checking for null values in critical columns...")
    required_columns = [
        'LOAN_ID', 'LOAN_TYPE_NAME', 'LOAN_PURPOSE_NAME',
        'APPLICANT_INCOME_000S', 'LOAN_AMOUNT_000S', 'MORTGAGERESPONSE'
    ]
    null_counts = checker.check_nulls(df, required_columns)
    validation_results['checks_performed'].append('Null value checks')
    
    # Check 3: LOAN_TYPE_NAME valid values
    logger.info("Validating LOAN_TYPE_NAME values...")
    invalid_loan_types = checker.check_categorical_values(
        df, 'LOAN_TYPE_NAME', valid_loan_types
    )
    validation_results['checks_performed'].append('LOAN_TYPE_NAME validation')
    
    # Check 4: LOAN_PURPOSE_NAME valid values
    logger.info("Validating LOAN_PURPOSE_NAME values...")
    invalid_loan_purposes = checker.check_categorical_values(
        df, 'LOAN_PURPOSE_NAME', valid_loan_purposes
    )
    validation_results['checks_performed'].append('LOAN_PURPOSE_NAME validation')
    
    # Check 5: APPLICANT_INCOME_000S >= 0
    logger.info("Validating APPLICANT_INCOME_000S range...")
    below_income, _ = checker.check_value_ranges(
        df, 'APPLICANT_INCOME_000S', min_val=0
    )
    validation_results['checks_performed'].append('APPLICANT_INCOME_000S range validation')
    
    # Check 6: LOAN_AMOUNT_000S >= 0
    logger.info("Validating LOAN_AMOUNT_000S range...")
    below_amount, _ = checker.check_value_ranges(
        df, 'LOAN_AMOUNT_000S', min_val=0
    )
    validation_results['checks_performed'].append('LOAN_AMOUNT_000S range validation')
    
    # Check 7: MORTGAGERESPONSE valid values
    logger.info("Validating MORTGAGERESPONSE values...")
    invalid_responses = checker.check_categorical_values(
        df, 'MORTGAGERESPONSE', valid_responses
    )
    validation_results['checks_performed'].append('MORTGAGERESPONSE validation')
    
    # Compile results
    validation_results['issues'] = checker.quality_issues
    validation_results['is_valid'] = len(checker.quality_issues) == 0
    
    # Add summary statistics
    validation_results['summary'] = {
        'total_records': df.count(),
        'duplicate_records': duplicate_count,
        'invalid_loan_types': invalid_loan_types,
        'invalid_loan_purposes': invalid_loan_purposes,
        'negative_incomes': below_income,
        'negative_loan_amounts': below_amount,
        'invalid_responses': invalid_responses,
        'total_issues': len(checker.quality_issues)
    }
    
    return validation_results


def profile_data(df: DataFrame) -> Dict[str, Any]:
    """
    Generate comprehensive statistical profile for all columns in the DataFrame.
    
    This function produces detailed statistics including:
    - Basic counts (total, null, distinct)
    - Numeric statistics (min, max, mean, stddev) for numeric columns
    - Top values for categorical columns
    
    Args:
        df: Snowpark DataFrame to profile
        
    Returns:
        Dictionary containing detailed statistics for each column
        
    Example:
        >>> profile = profile_data(df)
        >>> print(f"LOAN_AMOUNT_000S mean: {profile['LOAN_AMOUNT_000S']['mean']}")
        >>> print(f"LOAN_TYPE_NAME top value: {profile['LOAN_TYPE_NAME']['top_values'][0]}")
    """
    logger.info("Generating data profile...")
    
    profile = {
        'dataset_summary': {
            'total_rows': df.count(),
            'total_columns': len(df.columns),
            'columns': df.columns
        },
        'column_profiles': {}
    }
    
    for column in df.columns:
        col_profile = {
            'column_name': column,
            'total_count': df.count(),
            'null_count': df.filter(col(column).is_null()).count(),
            'non_null_count': df.filter(col(column).is_not_null()).count(),
            'distinct_count': df.select(column).distinct().count()
        }
        
        # Calculate null percentage
        if col_profile['total_count'] > 0:
            col_profile['null_percentage'] = (
                col_profile['null_count'] / col_profile['total_count']
            ) * 100
        else:
            col_profile['null_percentage'] = 0.0
        
        # Get data type
        col_type = df.schema[column].datatype
        col_profile['data_type'] = str(col_type)
        
        # Numeric statistics
        if isinstance(col_type, (IntegerType, FloatType, DoubleType, DecimalType)):
            try:
                stats = df.select(column).describe().collect()
                stats_dict = {row['SUMMARY']: row[column] for row in stats}
                
                col_profile['statistics'] = {
                    'min': stats_dict.get('min'),
                    'max': stats_dict.get('max'),
                    'mean': stats_dict.get('mean'),
                    'stddev': stats_dict.get('stddev')
                }
            except Exception as e:
                logger.warning(f"Could not compute statistics for {column}: {str(e)}")
                col_profile['statistics'] = None
        
        # Top values for categorical columns or columns with low cardinality
        if col_profile['distinct_count'] <= 50:
            try:
                top_values = (
                    df.filter(col(column).is_not_null())
                    .group_by(column)
                    .count()
                    .sort(col('COUNT').desc())
                    .limit(10)
                    .collect()
                )
                
                col_profile['top_values'] = [
                    {
                        'value': row[column],
                        'count': row['COUNT'],
                        'percentage': (row['COUNT'] / col_profile['non_null_count']) * 100
                            if col_profile['non_null_count'] > 0 else 0
                    }
                    for row in top_values
                ]
            except Exception as e:
                logger.warning(f"Could not compute top values for {column}: {str(e)}")
                col_profile['top_values'] = None
        else:
            col_profile['top_values'] = None
        
        profile['column_profiles'][column] = col_profile
    
    return profile


def print_quality_report(report: Dict[str, Any]) -> None:
    """
    Print a formatted data quality report to console.
    
    Args:
        report: Quality report dictionary from generate_quality_report()
        
    Example:
        >>> checker = DataQualityChecker()
        >>> report = checker.generate_quality_report(df)
        >>> print_quality_report(report)
    """
    print("\n" + "="*80)
    print("DATA QUALITY REPORT")
    print("="*80)
    
    print(f"\nDataset Overview:")
    print(f"  Total Rows: {report['row_count']:,}")
    print(f"  Total Columns: {report['column_count']}")
    
    print(f"\nQuality Summary:")
    print(f"  Total Issues Found: {report['summary']['total_quality_issues']}")
    print(f"  Data Quality Status: {'FAILED' if report['summary']['has_quality_issues'] else 'PASSED'}")
    
    if report['quality_issues']:
        print(f"\nQuality Issues Detected:")
        for i, issue in enumerate(report['quality_issues'], 1):
            print(f"\n  Issue #{i}:")
            print(f"    Type: {issue['type']}")
            print(f"    {issue['message']}")
    
    print("\n" + "="*80)


def print_validation_results(results: Dict[str, Any]) -> None:
    """
    Print formatted validation results to console.
    
    Args:
        results: Validation results dictionary from validate_mortgage_data()
        
    Example:
        >>> results = validate_mortgage_data(df)
        >>> print_validation_results(results)
    """
    print("\n" + "="*80)
    print("MORTGAGE DATA VALIDATION RESULTS")
    print("="*80)
    
    print(f"\nValidation Status: {'PASSED' if results['is_valid'] else 'FAILED'}")
    print(f"Total Records Validated: {results['summary']['total_records']:,}")
    print(f"Total Issues Found: {results['summary']['total_issues']}")
    
    print(f"\nChecks Performed:")
    for check in results['checks_performed']:
        print(f"  ✓ {check}")
    
    if results['summary']['total_issues'] > 0:
        print(f"\nValidation Summary:")
        print(f"  Duplicate Records: {results['summary']['duplicate_records']:,}")
        print(f"  Invalid Loan Types: {results['summary']['invalid_loan_types']:,}")
        print(f"  Invalid Loan Purposes: {results['summary']['invalid_loan_purposes']:,}")
        print(f"  Negative Incomes: {results['summary']['negative_incomes']:,}")
        print(f"  Negative Loan Amounts: {results['summary']['negative_loan_amounts']:,}")
        print(f"  Invalid Responses: {results['summary']['invalid_responses']:,}")
        
        print(f"\nDetailed Issues:")
        for i, issue in enumerate(results['issues'], 1):
            print(f"\n  Issue #{i}:")
            print(f"    {issue['message']}")
    
    print("\n" + "="*80)
