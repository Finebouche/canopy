"""
Denoising of a recording by spectral subtraction (Wiener gain), for listening and for the MFCC of the denoised songs
(canopy.datasets.load.load_dataset with denoise=True, the pages of visualisations/résultats on the classes and the clusters of
the canaries): the noise of each frequency is measured in the parts of the recording without annotated segment
(noise_profile), and each bin of the spectrogram attenuated by the share of this noise in its power (denoised). The
faint whale calls of kerguelen2014 are near the level of the noise: their band, 15-80 Hz, has the chorus of distant
whales. The frequencies below those of the vocalizations can be removed as well (min_frequency: the hum of the canary
recordings), and the short noises over all the frequencies subtracted (transient_bands: the knocks of the cage).
"""
import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter, uniform_filter1d

MIN_NOISE_FRAMES = 20  # frames of the STFT without segment, at least, for a noise profile
GAIN_FLOOR = 0.05  # lowest gain of the denoising (-26 dB: some background left, fewer artifacts)
POWER_SMOOTHING = (3, 5)  # (frequency bins, frames) of the smoothing of the power of the extract (denoising)
TRANSIENT_LEVEL = 4.0  # level below the vocalizations of a frame with a short noise, at least (1: the noise profile)
TRANSIENT_RATIO = 0.2  # ... and its ratio to the level of the frame in the band of the vocalizations, at least
TRANSIENT_WIDTH = 3000  # Hz of the median over the frequencies that gives the spectrum of a short noise


def noise_profile(audio, rate, segments, n_fft, median=False):
    """Mean power of each frequency of the STFT of audio (a whole recording, at rate; window n_fft, hop n_fft / 4) over
    its frames outside the segments [(start, end, ...)] (their windows included): its background noise; None with fewer
    than MIN_NOISE_FRAMES such frames. median: their median power divided by ln 2 instead, the mean power of a steady
    noise whatever the loud sounds outside the segments (calls, other birds, phrases left without annotation)."""
    import librosa
    power = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=n_fft // 4)) ** 2
    times = np.arange(power.shape[1]) * (n_fft // 4) / rate  # (centers of the frames)
    half = n_fft / 2 / rate
    noise = np.ones(len(times), bool)
    for start, end, *_ in segments:
        noise &= (times < start - half) | (times > end + half)
    if noise.sum() < MIN_NOISE_FRAMES:
        return None
    return np.median(power[:, noise], axis=1) / np.log(2) if median else power[:, noise].mean(axis=1)


def denoised(audio, profile, n_fft, floor=GAIN_FLOOR, smoothing=POWER_SMOOTHING, over=1.0, min_frequency=0.0, rate=None, transient_bands=None):
    """audio (an extract of a recording) denoised by spectral subtraction (Wiener gain): each bin of its STFT multiplied
    by 1 - over * noise power / its power (profile of noise_profile; the power smoothed over smoothing (frequency bins,
    frames), against the musical noise), at least floor. over: more than 1 subtracts more than the mean noise (2: the
    bins of the noise alone, whose power varies around its mean, nearly all fall to floor). min_frequency (Hz, with the
    sampling rate of audio): the bins below this frequency are removed (gain 0, a high-pass filter: a hum far louder
    than the song and whose level varies, which the floor leaves audible).

    transient_bands ((low, high) in Hz of the frequencies below the vocalizations, (low, high) of those of the
    vocalizations, with rate): the short noises over all the frequencies (knocks of the cage, wings) are subtracted too.
    The level of a frame in a band: the median over its frequencies of its power divided by the profile, over ln 2 (1
    for a steady noise at the level of the profile). A frame has a short noise if its level below the vocalizations is
    at least TRANSIENT_LEVEL and at least TRANSIENT_RATIO times its level in the band of the vocalizations (a loud song
    leaves less than that below it; a short noise under a loud song is thus left). Its noise is then, at each
    frequency, the median of its power over the TRANSIENT_WIDTH Hz around (the spectrum of the short noise, without the
    narrow lines of the song), over ln 2, where it exceeds the profile."""
    import librosa
    S = librosa.stft(audio, n_fft=n_fft, hop_length=n_fft // 4)
    raw = np.abs(S) ** 2
    power = uniform_filter(raw, size=smoothing, mode="nearest")
    frequencies = librosa.fft_frequencies(sr=rate, n_fft=n_fft) if rate is not None else None
    noise = profile[:, None]
    if transient_bands is not None:
        below, band = ((frequencies >= low) & (frequencies < high) & (profile > 0) for low, high in transient_bands)
        if below.any() and band.any():  # (a profile at 0: digital silence outside the segments, no level)
            level_below, level_band = (np.median(raw[bins] / profile[bins, None], axis=0) / np.log(2) for bins in (below, band))
            # the frames of the short noises, widened and their noise smoothed over the frames as the power
            transient = maximum_filter1d((level_below >= TRANSIENT_LEVEL) & (level_below >= TRANSIENT_RATIO * level_band), smoothing[1])
            spectra = np.zeros_like(raw)
            spectra[:, transient] = median_filter(raw[:, transient], size=(int(TRANSIENT_WIDTH / (rate / n_fft)) | 1, 1), mode="nearest") / np.log(2)
            noise = np.maximum(noise, uniform_filter1d(spectra, smoothing[1], axis=1, mode="nearest"))
    gain = np.clip(1 - over * noise / np.maximum(power, 1e-30), floor, 1)
    if min_frequency > 0:
        gain[frequencies < min_frequency] = 0
    return librosa.istft(S * gain, hop_length=n_fft // 4, length=len(audio)).astype(np.float32)
