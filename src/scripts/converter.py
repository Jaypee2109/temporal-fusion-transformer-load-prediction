import pandas as pd
from pathlib import Path

def xpt_to_csv(xpt_path: Path, csv_path: Path):

    try:
        df = pd.read_sas(xpt_path, format='xport')

        # Save as csv
        df.to_csv(csv_path, index=False)
        print(f"Conversion successful! CSV saved at: {csv_path}")
    except Exception as e:
        print(f"Error accured: {e}")
        
        
if __name__ == "__main__":
    xpt_to_csv(Path("data/raw/LLCP2024/LLCP2024.xpt"), Path("data/raw/LLCP2024/LLCP2024.csv"))