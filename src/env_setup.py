import sys
import os

SRC_PATH    = r'c:\Projects\Glucose using PPG\glucose_ppg_project\src'
DATA_PATH   = r'c:\Projects\Glucose using PPG\glucose_ppg_project\data'
OUTPUT_PATH = r'c:\Projects\Glucose using PPG\glucose_ppg_project\outputs'

def setup():
    if SRC_PATH not in sys.path:
        sys.path.insert(0, SRC_PATH)
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    print("Environment ready.")
    print(f"  src     → {SRC_PATH}")
    print(f"  data    → {DATA_PATH}")
    print(f"  outputs → {OUTPUT_PATH}")
    return DATA_PATH, OUTPUT_PATH