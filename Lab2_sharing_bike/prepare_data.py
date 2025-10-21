import pandas as pd
import pprint

def load_data(file_path):
    return pd.read_csv(file_path)

if __name__ == "__main__":
    file_path = 'bike_sharing_hour.csv'
    data = load_data(file_path)
    pprint.pprint(data.head())