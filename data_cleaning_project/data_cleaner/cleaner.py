import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Union

class DataCleaner:
    def __init__(self, df: pd.DataFrame = None):
        self.df = df
        self.original_shape = df.shape if df is not None else (0, 0)
    
    def load_data(self, df: pd.DataFrame):
        """Load data into the cleaner"""
        self.df = df.copy()
        self.original_shape = df.shape
        return self
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics of the data"""
        if self.df is None:
            return {}
        
        return {
            'original_shape': self.original_shape,
            'current_shape': self.df.shape,
            'missing_values': self.df.isnull().sum().to_dict(),
            'data_types': self.df.dtypes.to_dict(),
            'duplicates_count': self.df.duplicated().sum()
        }
    
    def remove_duplicates(self, subset: List[str] = None, keep: str = 'first') -> 'DataCleaner':
        """Remove duplicate rows"""
        if self.df is None:
            return self
        
        self.df = self.df.drop_duplicates(subset=subset, keep=keep)
        return self
    
    def handle_missing_values(self, strategy: str = 'drop', columns: List[str] = None, 
                            fill_value: Any = None) -> 'DataCleaner':
        """Handle missing values with different strategies"""
        if self.df is None:
            return self
        
        columns = columns or self.df.columns.tolist()
        
        if strategy == 'drop':
            self.df = self.df.dropna(subset=columns)
        elif strategy == 'fill':
            if fill_value is not None:
                self.df[columns] = self.df[columns].fillna(fill_value)
            else:
                for col in columns:
                    if pd.api.types.is_numeric_dtype(self.df[col]):
                        self.df[col] = self.df[col].fillna(self.df[col].mean())
                    else:
                        self.df[col] = self.df[col].fillna(self.df[col].mode()[0] if not self.df[col].mode().empty else 'Unknown')
        
        return self
    
    def filter_data(self, conditions: Dict[str, Any]) -> 'DataCleaner':
        """Filter data based on conditions"""
        if self.df is None:
            return self
        
        mask = pd.Series([True] * len(self.df), index=self.df.index)
        
        for column, value in conditions.items():
            if column in self.df.columns:
                if isinstance(value, (list, tuple)):
                    mask &= self.df[column].isin(value)
                else:
                    mask &= (self.df[column] == value)
        
        self.df = self.df[mask]
        return self
    
    def filter_range(self, column: str, min_val: Optional[float] = None, 
                    max_val: Optional[float] = None) -> 'DataCleaner':
        """Filter numeric data within a range"""
        if self.df is None or column not in self.df.columns:
            return self
        
        mask = pd.Series([True] * len(self.df), index=self.df.index)
        
        if min_val is not None:
            mask &= (self.df[column] >= min_val)
        if max_val is not None:
            mask &= (self.df[column] <= max_val)
        
        self.df = self.df[mask]
        return self
    
    def remove_outliers(self, columns: List[str], method: str = 'iqr', 
                       threshold: float = 1.5) -> 'DataCleaner':
        """Remove outliers using IQR or Z-score method"""
        if self.df is None:
            return self
        
        for col in columns:
            if col in self.df.columns and pd.api.types.is_numeric_dtype(self.df[col]):
                if method == 'iqr':
                    Q1 = self.df[col].quantile(0.25)
                    Q3 = self.df[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - threshold * IQR
                    upper_bound = Q3 + threshold * IQR
                    self.df = self.df[(self.df[col] >= lower_bound) & (self.df[col] <= upper_bound)]
                elif method == 'zscore':
                    z_scores = np.abs((self.df[col] - self.df[col].mean()) / self.df[col].std())
                    self.df = self.df[z_scores < threshold]
        
        return self
    
    def standardize_text(self, columns: List[str]) -> 'DataCleaner':
        """Standardize text data (lowercase, strip whitespace)"""
        if self.df is None:
            return self
        
        for col in columns:
            if col in self.df.columns:
                self.df[col] = self.df[col].astype(str).str.lower().str.strip()
        
        return self
    
    def convert_types(self, type_map: Dict[str, str]) -> 'DataCleaner':
        """Convert column data types"""
        if self.df is None:
            return self
        
        for col, dtype in type_map.items():
            if col in self.df.columns:
                try:
                    self.df[col] = self.df[col].astype(dtype)
                except (ValueError, TypeError):
                    print(f"Warning: Could not convert column {col} to {dtype}")
        
        return self
    
    def get_cleaned_data(self) -> pd.DataFrame:
        """Return the cleaned DataFrame"""
        return self.df.copy() if self.df is not None else pd.DataFrame()