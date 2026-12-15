from pathlib import Path
import kagglehub
import pandas as pd


def get_kaggle_data(handle: str, file: str, out_dir: str) -> Path:

    repo_root = Path(__file__).resolve().parents[1]
    data_dir = repo_root / out_dir
    data_dir.mkdir(parents=True, exist_ok=True)

    path = kagglehub.dataset_download(
        handle=handle,
        path=file,
        output_dir=str(data_dir),
    )
    return Path(path)


if __name__ == "__main__":

    handle = "ryanholbrook/dl-course-data"
    file = "fuel.csv"
    out_dir = "data/fuel/"
    path = get_kaggle_data(handle, file, out_dir)
    df = pd.read_csv(path)
    print(df.head())
