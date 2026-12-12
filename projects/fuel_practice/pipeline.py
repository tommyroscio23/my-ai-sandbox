from pathlib import Path
import kagglehub
import pandas as pd


def download_tracks() -> Path:

    repo_root = Path(__file__).resolve().parents[2]
    data_dir = repo_root / "data" / "fuel"
    data_dir.mkdir(parents=True, exist_ok=True)

    path = kagglehub.dataset_download(
        handle="ryanholbrook/dl-course-data",
        path="fuel.csv",
        output_dir=str(data_dir),
    )
    return Path(path)


if __name__ == "__main__":

    path = download_tracks()
    df = pd.read_csv(path)
    print(df.head())
