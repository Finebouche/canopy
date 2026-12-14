"""
Working memory of the song generator (canopy.studies.song_generation.generator): the label of the phrase being sung,
for each song (START before the first one), written by the predictor of the next phrase when the gate of the memory
opens (in stage 1, at the end of each phrase sung: the next choice) and read by the voice that sings it.

A component of the generator: no output file, not run directly.
"""
import numpy as np

from canopy.studies.next_phrase.audio.task import START


class WorkingMemory:
    """The label of the phrase being sung by each song (START before the first one), written when its gate opens."""

    def __init__(self, nb_songs):
        self.content = np.full(nb_songs, START, dtype=object)

    def write(self, gate, labels):
        """Writes the labels in the memory of the songs gate (indices), where the gate is open."""
        self.content[gate] = labels

    def read(self, songs):
        return self.content[songs]
