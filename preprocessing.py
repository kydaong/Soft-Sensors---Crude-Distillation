import numpy as np
import pandas as pd
from datetime import datetime, timedelta

df = pd.read_csv("D:/Projects/soft_sensors_CDU/datasets/cdu_full_dataset2.csv")
df.head(5)
df = df.apply(pd.to_numeric, errors='coerce')
negative_columns = [col for col in df.columns if (df[col] < 0).any()]

print(negative_columns)

# some negative numbers in feed_temp, furnace outlet temp, kerosene_draw_temp, diesel draw temp, flash zone temp


# List of columns that contain negative numbers
neg_cols = ['feed_temp', 'furnace_outlet_temp', 'top_temp', 'kerosene_draw_temp', 'diesel_draw_temp', 'flash_zone_temp']

# Dictionary defining replacement ranges per column
replacement_ranges = {
    'feed_temp': (300, 400),   # for colA replace negative values with numbers in [0, 10]
    'furnace_outlet_temp': (100, 200),
    'top_temp': (50,100),
    'kerosene_draw_temp':(170,280),
    'diesel_draw_temp':(220,320),
    'flash_zone_temp' : (300,500),
}


for col in neg_cols:
    low, high = replacement_ranges[col]
    #df[col] = df[col].apply(lambda x: low if x < 0 else x)
    df[col] = df[col].apply(lambda x: np.random.randint(low,high + 1) if x < 0 else x)


df.head(10)
hourly_timestamp = pd.date_range(start="2025-01-01 00:00:00", end="2025-12-31 23:00:00", freq="H")
df["timestamp"] = hourly_timestamp[:len(df)]
df.head(10)