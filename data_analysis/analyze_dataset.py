import pandas as pd


def analyze_dataset(file_path):
    df = pd.read_csv(file_path)
    n_rows, n_cols = df.shape

    print(f"\n  Shape            : {n_rows} rows x {n_cols} columns")

    print("\n  Column Types:")
    for col, dtype in df.dtypes.items():
        n_unique = df[col].nunique()
        print(f"    {col:<35} {str(dtype):<10}  {n_unique} unique values")

    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        print("\n  Missing Values:")
        for col, count in missing.items():
            pct = round(count / n_rows * 100, 1)
            print(f"    {col:<35} {count} ({pct}%)")
    else:
        print("\n  Missing Values    : None")

    print("\n  Numeric Summary:")
    desc = df.describe()
    if not desc.empty:
        print(desc.round(3).to_string())
    else:
        print("    (no numeric columns)")
