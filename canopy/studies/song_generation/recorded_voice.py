"""
Recorded voice of the song generator (canopy.studies.song_generation.generator, stage 1, the loop without the GAN): a
recorded phrase of the label in the working memory, drawn among those of the train songs, with the silence that
preceded it in its song: the MFCC frames between two prediction points of a train song, those that the reservoir hears
between two decisions of the readout in canopy.studies.next_phrase.audio.task. A song starts with the frames of a train song
before its first prediction point (the silence and noise before its first phrase), drawn too.

Replaying the phrases of a train song in their order gives back its frames up to its last prediction point, so the
predictor hears in the generated songs what it heard in training, except the transitions between phrases of different
songs.

A component of the generator: no output file, not run directly.
"""


class RecordedVoice:
    """
    Recorded phrases of songs (songs[w]["mfcc"], ["points"] and ["next"] of prediction.prepare), by label: the frames
    after a prediction point up to the next one (the silence before the phrase and the phrase), (wave, first, last)
    frames first to last included; and the beginnings of the songs, their frames up to their first point.
    """

    def __init__(self, songs, waves):
        self.songs, self.phrases, self.beginnings = songs, {}, []
        for w in waves:
            points, labels = songs[w]["points"], songs[w]["next"]
            self.beginnings.append((w, 0, int(points[0])))  # (no frame if the first point is the zero state, -1)
            for k in range(len(points) - 1):
                self.phrases.setdefault(labels[k], []).append((w, int(points[k]) + 1, int(points[k + 1])))

    def frames(self, source):
        w, first, last = source
        return self.songs[w]["mfcc"][first:last + 1]

    def phrase(self, label, rng):
        options = self.phrases[label]
        return options[rng.integers(len(options))]

    def beginning(self, rng):
        return self.beginnings[rng.integers(len(self.beginnings))]
