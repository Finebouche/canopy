"""
Mel spectrogram of two recordings of marron1 under each treatment of the drift between the days of recording: what each
treatment of canopy.studies.next_phrase.analysis.day_drift_methods (TREATMENTS and treated_spectra, which define them)
gives to the DCT of the MFCC.

The two recordings are the first ones, in the order of their names, of each day of EXAMPLE_DAYS (May 26: a low noise
added from May 23 to 28, and a low level of the song; June 11: neither), and the extract shown lasts SECONDS seconds
and starts LEAD seconds before the first phrase. Every quantity that a treatment estimates comes from the train songs.

Result, in outputs/next_phrase/audio/analysis/: day_drift_spectrograms.npz, with waves (the two recordings), starts (s, of the
extracts), hop (s, of a frame) and, for each treatment, <treatment>_band (Hz, lowest and highest frequencies of its mel
bands), <treatment>_0, <treatment>_1 (mel bands, frames; float16): the extract of each recording, and, for a treatment
with a fixed floor, <treatment>_floor (mel bands): this floor.
Usage (about eight minutes): PYTHONPATH=$PWD python -m canopy.studies.next_phrase.analysis.drift_spectrograms
"""
import numpy as np

from canopy.datasets.load import annotations_of_songs, load_songs
from canopy.settings import outputs_dir
from canopy.studies.next_phrase.analysis.day_drift_methods import TREATMENTS, treated_spectra

EXAMPLE_DAYS, SECONDS, LEAD = ("May_26_2016", "June_11_2016"), 6.0, 1.5

if __name__ == "__main__":
    songs, train_songs, _ = load_songs()
    annotations = annotations_of_songs()
    examples = [sorted(wave for wave in songs if f"_{day}_" in wave and songs[wave]["phrases"])[0] for day in EXAMPLE_DAYS]
    starts = [max(0.0, songs[wave]["phrases"][0][0] - LEAD) for wave in examples]
    audios = {wave: songs[wave]["audio"] for wave in dict.fromkeys([*train_songs, *examples])}
    saved = dict(waves=examples, starts=starts)
    for name, steps in TREATMENTS.items():
        spectra, config = treated_spectra(steps, audios, train_songs, annotations)
        hop = config["hop_length"] / config["sr"]
        saved.update({f"{name}_{k}": spectra[wave][:, int(start / hop):int(start / hop) + int(SECONDS / hop)].astype(np.float16) for k, (wave, start) in enumerate(zip(examples, starts))})
        saved[f"{name}_band"] = (config["fmin"], config["fmax"])
        if steps.get("floor"):  # (the fixed floor of each band: the lowest value that the treatment leaves in it)
            saved[f"{name}_floor"] = np.min([spectrum.min(axis=1) for spectrum in spectra.values()], axis=0).astype(np.float16)
        print(f"{name}: {config['fmin']}-{config['fmax']} Hz", flush=True)
    file = outputs_dir("next_phrase", "analysis") / "day_drift_spectrograms.npz"
    np.savez_compressed(file, hop=hop, **saved)
    print(f"{file}: {len(TREATMENTS)} treatments, {len(examples)} recordings ({', '.join(examples)}), {int(SECONDS / hop)} frames")
