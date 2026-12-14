"""
Download of the audio of the canary M1 of Giraudon, Trouvain, Cazala, Del Negro and Hinaut 2021 ("Labeled songs of
domestic canary M1-2016-spring (Serinus canaria)", https://zenodo.org/records/6521932): the dataset marron1 of
canopy.datasets.songs, 459 songs recorded from 24 May to 15 June 2016.

Only the audio is downloaded (the archive M1-2016-sping_audio.zip of the record, about 855 MB): the annotations of the
record are tracked, corrected, in canopy/datasets/data/marron1/annotations/ (canopy.datasets.songs). Written in
canopy/datasets/data/marron1/audio/ (not tracked): the files of the archive, extracted; the archive is removed
afterwards.

canopy.datasets.songs.download_canary_if_needed calls download when this folder holds no recording, so the studies
download the audio by themselves; the compute nodes of PlaFRIM have no internet, the audio must be copied there first.
Usage: python -m canopy.datasets.download_giraudon2021
"""
import urllib.request
import zipfile

ZENODO_URL = "https://zenodo.org/api/records/6521932/files/{}/content"
AUDIO_ZIP = "M1-2016-sping_audio.zip"  # sic, typo in the Zenodo record


def download(audio_dir):
    """Downloads the archive of the audio from Zenodo next to audio_dir, extracts it in audio_dir and removes it."""
    audio_dir.mkdir(parents=True, exist_ok=True)
    zip_path = audio_dir.parent / AUDIO_ZIP
    print(f"Downloading {AUDIO_ZIP} to {zip_path} ...")  # (~855 MB)
    urllib.request.urlretrieve(ZENODO_URL.format(AUDIO_ZIP), str(zip_path))
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(audio_dir)
    zip_path.unlink(missing_ok=True)


if __name__ == "__main__":
    from canopy.datasets.songs import download_canary_if_needed  # (here only: canopy.datasets.songs imports this module)

    _, audio_dir = download_canary_if_needed()
    print(f"{len(list(audio_dir.rglob('*.wav')))} recordings in {audio_dir}")
