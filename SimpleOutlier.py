import pandas as pd
import numpy as np
import random
from sklearn.preprocessing import StandardScaler

# Since I don't have any curated data, I created an expanded random inventory dataset for an oil and gas company
np.random.seed(0)
data = {
    'Product ID': [f'Product_{i}' for i in range(1, 901)],
    'Product Category': [random.choice(['Crude Oil', 'Natural Gas', 'Refined Products', 'Chemicals', 'Drilling Equipment']) for _ in range(900)],
    'Demand Rate': np.random.randint(1, 100, 900),
    'Order Cost': np.random.randint(50, 500, 900),
    'Holding Cost': np.random.uniform(1, 10, 900),
    'Unit Cost': np.random.uniform(10, 100, 900),
    'Inventory Quantity (bbl/MMcf)': np.random.randint(-100, 10000, 900),
    'Last Inventory Update': [pd.Timestamp(np.random.choice(pd.date_range(start='2023-01-01', end='2023-06-30'))) for _ in range(900)],
}

inventory_df = pd.DataFrame(data)

# Setting Pandas options to display all rows and columns
pd.set_option('display.max_rows', 10)
pd.set_option('display.max_columns', None)

# Displaying first random data array
print(inventory_df)

# Step 1: Data Cleaning & Transformation
# Check for missing values
missing_values = inventory_df.isnull().sum()

# Remove duplicate rows + rows with zero/negative inventory
inventory_df.drop_duplicates(inplace=True)
inventory_df = inventory_df[inventory_df['Inventory Quantity (bbl/MMcf)'] > 0]
inventory_df.reset_index(drop=True, inplace=True)

# Displaying cleaned inventory data
print("Cleaned Inventory Data:")
print(inventory_df.head())

# Step 2: Data Transformation by Standardisation
# Standardize 'Inventory Quantity (bbl/MMcf)' using StandardScaler
scaler = StandardScaler()
inventory_df['Inventory Quantity (Standardized)'] = scaler.fit_transform(inventory_df[['Inventory Quantity (bbl/MMcf)']])

# Convert 'Last Inventory Update' to numeric representation (e.g., days since earliest date)
earliest_date = inventory_df['Last Inventory Update'].min()
inventory_df['Days Since Earliest Update'] = (inventory_df['Last Inventory Update'] - earliest_date).dt.days

# Display standardised inventory data
print("Standardised Inventory Data:")
print(inventory_df.head())

# Step 3: Outlier detection for immediate action
# Detect outliers based on the standardized inventory quantity
mean_quantity = inventory_df['Inventory Quantity (Standardized)'].mean()
std_quantity = inventory_df['Inventory Quantity (Standardized)'].std()
inventory_df['Z-Score'] = (inventory_df['Inventory Quantity (Standardized)'] - mean_quantity) / std_quantity
outlier_threshold = 1.7
outliers = inventory_df[abs(inventory_df['Z-Score']) > outlier_threshold]

# Display detected outliers
print("Detected Outliers:")
print(outliers)