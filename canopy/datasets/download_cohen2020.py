"""
Download of the neural recordings of Cohen et al. 2020 ("Hidden neural states underlie canary song syntax", Nature 582,
539-544): the fluorescence signals (df/f) of the regions of interest (ROIs) annotated in HVC, recorded with miniature
head-mounted microscopes in 3 freely-behaving adult male canaries. The record is on figshare
(https://doi.org/10.6084/m9.figshare.12006657, one archive of 338 MB, without a licence in its description).

Written in canopy/datasets/data/cohen2020/ (not tracked): the files of the archive, extracted; the archive is checked
against the MD5 of the record and removed afterwards. Nothing is downloaded when the folder already holds files.

The archive, in Nature2020_Hidden_neural_states_underlie_canary_song_syntax/canary<1 to 3>/ (MATLAB files, no audio):
  - <day>/canary<k>_<number>_<date>_<time>.mat, one per recording: dff (ROIs, frames), the df/f of each ROI of that day,
    and vidTimes (frames), their times in seconds from the start of the recording (30 Hz). The ROIs are those of the day:
    the rows of two days are not the same neurons;
  - canary<k>_annotation.mat: keys, the names of the annotated recordings (<bird>_<number>_<date>_<time>.wav, the same
    number, date and time as the recordings), and elements, their syllables: segFileStartTimes and segFileEndTimes (s
    from the start of the recording) and segType (the label of each syllable; a phrase is a run of the same label).
canary1: 2 795 recordings over 71 days, 22 ROIs per day in median (1 to 71); canary2: 2 051 over 52 days, 5 ROIs (1 to
12); canary3: 454 over 20 days, 2 ROIs (1 to 24). All but one recording have their annotation.
Usage: python -m canopy.datasets.download_cohen2020
"""
import hashlib
import urllib.request
import zipfile

from canopy.datasets.load import DATASETS_DIR

COHEN2020_DIR = DATASETS_DIR / "cohen2020"
ARCHIVE_URL = "https://ndownloader.figshare.com/files/23213798"
ARCHIVE_NAME, ARCHIVE_MD5 = "Nature2020_hidden_neural_states_underlie_canary_song_syntax.zip", "a4efac39a36005548cbfa2e4655fe5a9"


def download():
    """Downloads the archive of the record into COHEN2020_DIR, checks its MD5, extracts it there and removes it."""
    COHEN2020_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = COHEN2020_DIR / ARCHIVE_NAME
    print(f"Downloading {ARCHIVE_NAME} to {zip_path} ...")  # (338 MB)
    urllib.request.urlretrieve(ARCHIVE_URL, str(zip_path))
    md5 = hashlib.md5(zip_path.read_bytes()).hexdigest()
    if md5 != ARCHIVE_MD5:
        raise ValueError(f"{zip_path}: MD5 {md5}, not the {ARCHIVE_MD5} of the record")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(COHEN2020_DIR)
    zip_path.unlink()


if __name__ == "__main__":
    if not COHEN2020_DIR.exists() or not any(COHEN2020_DIR.iterdir()):
        download()
    files = [path for path in COHEN2020_DIR.rglob("*") if path.is_file()]
    print(f"{len(files)} files, {sum(path.stat().st_size for path in files) / 1e6:.0f} MB in {COHEN2020_DIR}")
