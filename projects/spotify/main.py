from projects.spotify.pipeline import download_tracks, load_tracks

path = download_tracks()
df = load_tracks(path)
print(df.head())
