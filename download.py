
import os
import pandas as pd

DATA_URL = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"

DATA_DIR = "data"
RAW_DATA_PATH = os.path.join(DATA_DIR, "insurance_raw.csv")
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, "insurance_processed.csv")


def download_data():
    os.makedirs(DATA_DIR, exist_ok=True)

    df = pd.read_csv(DATA_URL)
    df.to_csv(RAW_DATA_PATH, index=False)

    print("Raw dataset saved:", RAW_DATA_PATH)
    print("Raw dataset shape:", df.shape)
    print(df.head())

    return df


def preprocess_data(df):
    df = df.drop_duplicates()
    df = df.dropna()

    df_encoded = pd.get_dummies(
        df,
        columns=["sex", "smoker", "region"],
        drop_first=True
    )

    df_encoded.to_csv(PROCESSED_DATA_PATH, index=False)

    print("Processed dataset saved:", PROCESSED_DATA_PATH)
    print("Processed dataset shape:", df_encoded.shape)
    print(df_encoded.head())

    return df_encoded


if __name__ == "__main__":
    dataframe = download_data()
    preprocess_data(dataframe)