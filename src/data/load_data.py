import pandas as pd


def load_dataset(fake_path: str, true_path: str) -> pd.DataFrame:
    df_fake = pd.read_csv(fake_path)
    df_fake["label"] = 0

    df_real = pd.read_csv(true_path)
    df_real["label"] = 1

    df = pd.concat([df_fake, df_real], ignore_index=True)
    df = df[["title", "text", "label"]]
    return df
