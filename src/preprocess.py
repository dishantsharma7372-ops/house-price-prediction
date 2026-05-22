import os
import pandas as pd


def convert_sqft(x):
    try:
        if '-' in str(x):
            nums = x.split('-')
            return (float(nums[0]) + float(nums[1])) / 2
        return float(x)
    except:
        return None


def load_and_clean_data():
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(BASE_DIR, "data", "bengaluru_house_prices.csv")

    df = pd.read_csv(csv_path)

    df = df.drop(
        ['area_type', 'availability', 'society', 'balcony'],
        axis=1,
        errors='ignore'
    )

    df = df.dropna()

    df['bhk'] = df['size'].str.split().str[0].astype(int)

    df['total_sqft'] = df['total_sqft'].apply(convert_sqft)

    df = df.dropna()

    df['location'] = df['location'].apply(lambda x: x.strip())

    location_stats = df['location'].value_counts()

    rare_locations = location_stats[location_stats <= 10]

    df['location'] = df['location'].apply(
        lambda x: 'other' if x in rare_locations else x
    )

    df = df[df['total_sqft'] / df['bhk'] > 300]

    return df