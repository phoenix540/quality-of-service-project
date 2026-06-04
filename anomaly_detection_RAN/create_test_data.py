import data_utils
import pandas as pd
import numpy as np

# This function from your code creates 500 normal rows 
# followed by 64 rows of 'extreme' network failure (Zero bitrate, low RSRP/SNR)
data_utils.generate_extreme_anomaly_csv("test_extreme.csv")

print("Created 'test_extreme.csv'. You can now upload this to your Streamlit app.")