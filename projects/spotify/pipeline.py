from pathlib import Path
import kagglehub
import pandas as pd


def download_tracks() -> Path:

    repo_root = Path(__file__).resolve().parents[2]
    data_dir = repo_root / "data" / "spotify_tracks"
    data_dir.mkdir(parents=True, exist_ok=True)

    path = kagglehub.dataset_download(
        handle="gauthamvijayaraj/spotify-tracks-dataset-updated-every-week",
        output_dir=str(data_dir),
    )
    return Path(path)


def load_tracks(path: Path) -> pd.DataFrame:

    file = "spotify_tracks.csv"
    df = pd.read_csv(path / file)
    return df


if __name__ == "__main__":

    path = download_tracks()
    df = load_tracks(path)
    print(df.head())
