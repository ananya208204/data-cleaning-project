import pandas as pd
from data_cleaner.cleaner import DataCleaner
from data_cleaner.file_handler import FileHandler

def main():
    # sample data
    data = {
        'name': ['John', 'Jane', 'John', 'Bob', 'Alice', 'Charlie', None],
        'age': [25, 30, 25, 35, 28, 150, 40],  # 150 is an outlier
        'salary': [50000, 60000, 50000, 70000, 55000, 80000, 1000000],  # 1000000 is outlier
        'department': ['IT', 'HR', 'IT', 'Finance', 'IT', 'HR', 'HR'],
        'join_date': ['2020-01-15', '2019-03-20', '2020-01-15', '2018-06-10', '2021-02-28', None, '2022-01-01']
    }
    
    df = pd.DataFrame(data)
    print("Original data shape:", df.shape)
    
    # Initialize cleaner
    cleaner = DataCleaner(df)
    
    # Perform cleaning operations
    cleaned_df = (cleaner
                 .remove_duplicates()
                 .handle_missing_values(strategy='fill')
                 .remove_outliers(['age', 'salary'])
                 .standardize_text(['department'])
                 .get_cleaned_data())
    
    print("Cleaned data shape:", cleaned_df.shape)
    print("\nCleaned data:")
    print(cleaned_df)
    
    # Save cleaned data
    FileHandler.write_file(cleaned_df, 'cleaned_data.csv')
    print("\nData saved to 'cleaned_data.csv'")

if __name__ == "__main__":
    main()