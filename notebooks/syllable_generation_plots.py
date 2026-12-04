"""
Figures of the notebook "3. Génération de syllabes" (notebooks/): the choice of the GAN run, the players of syllables
with their spectrograms, the losses of the GAN, the accuracy of the decoder, the types of the generated sounds in the
latent space, and the learning of the sensorimotor model. The notebook keeps the loading, the generation and the
computations, and calls one function of this module for each figure.

Usage (in the notebook, whose setup cell puts notebooks/ on the path):
    >>> from syllable_generation_plots import by_type, choose_run, plot_losses
    >>> run_choice, epoch_choice = choose_run(OUTPUTS / "syllable_generation")
    >>> by_type(real["x"], real_types, examples=6, shown=0.4)
    >>> plot_losses(pd.read_csv(run_dir / "losses.csv"))
"""
import io

import ipywidgets as widgets
import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from IPython.display import Audio, display

from canopy.common import label_colors
from canopy.studies.syllable_generation.decoder import GARBAGE
from canopy.studies.syllable_generation.syllables import LABELS, SAMPLING_RATE

TYPES = list(LABELS) + [GARBAGE]  # the 16 types and the garbage type X of the decoder
COLORS = label_colors(TYPES)  # (the same color for a type in all the figures)


def choose_run(runs_dir):
    """Shows two lists: the runs of runs_dir that have checkpoints (`checkpoints/epoch_*.pt`), and the epochs of the
    checkpoints of the chosen run (the last one by default), or a message if there is no run. Returns the two lists
    (ipywidgets.Dropdown: their value is the chosen run and epoch)."""
    runs = sorted(p.parent.name for p in runs_dir.glob("*/checkpoints") if any(p.glob("epoch_*.pt")))
    run_choice = widgets.Dropdown(options=runs, description="run")
    epoch_choice = widgets.Dropdown(description="époque")

    def update_epochs(change=None):
        # epochs of the checkpoints of the chosen run
        epochs = [int(p.stem.split("_")[1]) for p in sorted((runs_dir / run_choice.value / "checkpoints").glob(
            "epoch_*.pt"))] if run_choice.value else []
        epoch_choice.options = epochs
        epoch_choice.value = epochs[-1] if epochs else None

    run_choice.observe(update_epochs, "value")
    update_epochs()
    display(widgets.HBox([run_choice, epoch_choice]) if runs else
            widgets.HTML(f"Aucun checkpoint dans {runs_dir} : rapatrier un run de PlaFRIM (commande ci-dessus)."))
    return run_choice, epoch_choice


def listen(audio, titles, shown=0.4, per_row=6):
    """Shows the sounds audio (n, samples) at SAMPLING_RATE, per_row per row, each one with its title, the spectrogram
    of its first shown seconds (dB, 0 to 8 kHz) and a player of these seconds (the sound normalized)."""
    samples = int(shown * SAMPLING_RATE)
    boxes = []
    for x, title in zip(audio, titles):
        # spectrogram as a PNG image
        S = librosa.amplitude_to_db(np.abs(librosa.stft(x[:samples], n_fft=256, hop_length=32)), ref=np.max)
        fig, ax = plt.subplots(figsize=(2.2, 1.6))
        ax.imshow(S, origin="lower", aspect="auto", vmin=-60, cmap="magma", extent=[0, shown * 1000, 0, 8])
        ax.set_xlabel("ms", fontsize=7)
        ax.set_ylabel("kHz", fontsize=7)
        ax.tick_params(labelsize=7)
        fig.tight_layout(pad=0.2)
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=80)
        plt.close(fig)
        player = widgets.Output()
        with player:
            display(Audio(x[:samples], rate=SAMPLING_RATE, normalize=True))
        boxes.append(widgets.VBox([widgets.HTML(f"<b>{title}</b>"), widgets.Image(value=buffer.getvalue()), player],
                                  layout=widgets.Layout(width="230px")))
    display(widgets.VBox([widgets.HBox(boxes[k:k + per_row]) for k in range(0, len(boxes), per_row)]))


def by_type(audio, types, scores=None, labels=LABELS, examples=6, shown=0.4, seed=0):
    """Shows a list of the types labels and, for the type chosen in it, examples sounds of audio (n, samples) of this
    type drawn at random (listen; types (n,): the type of each sound; scores (n,): shown in the titles)."""
    choice, output = widgets.Dropdown(options=labels, description="type"), widgets.Output()
    rng = np.random.default_rng(seed)

    def show(change=None):
        with output:
            output.clear_output(wait=True)
            index = np.flatnonzero(types == choice.value)
            if len(index) == 0:
                print(f"aucun son de type {choice.value}")
                return
            index = rng.choice(index, min(examples, len(index)), replace=False)
            listen(audio[index], [f"{choice.value} #{i}" + (f" ({scores[i]:.2f})" if scores is not None else "")
                                  for i in index], shown=shown, per_row=examples)

    choice.observe(show, "value")
    show()
    display(widgets.VBox([choice, output]))


def plot_losses(losses):
    """Draws the losses of the GAN along the epochs (losses: the table of losses.csv, one row per step): the
    Wasserstein distance estimated by the critic, the gradient penalty and the loss of the generator, each one raw
    and averaged over 25 steps."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3))
    for ax, column in zip(axes, ["wasserstein", "gradient_penalty", "generator_loss"]):
        ax.plot(losses["epoch"], losses[column], lw=0.8)
        ax.plot(losses["epoch"], losses[column].rolling(25, min_periods=1).mean(), lw=1.5)
        ax.set_title(column)
        ax.set_xlabel("époque")
    plt.tight_layout()
    plt.show()


def plot_decoder_accuracy(per_type):
    """Draws the accuracy of the decoder on each type of syllable (per_type: pandas.Series, type -> accuracy)."""
    per_type.plot.bar(figsize=(8, 2.5), ylim=(0, 1), title="précision du décodeur par type (vraies syllabes de test)")
    plt.show()


def plot_generated_types(counts, epoch):
    """Draws the number of generated sounds of each type given by the decoder (counts: pandas.Series, type -> count,
    garbage type included) for the generator of the given epoch, with a dashed line at the count of a uniform
    distribution over the types."""
    n = counts.sum()
    counts.plot.bar(figsize=(8, 2.5), title=f"types des {n} sons générés (époque {epoch})")
    plt.axhline(n / len(counts), color="gray", lw=0.8, ls="--")
    plt.show()


def plot_latent_types(z, types):
    """Draws in 3D each latent vector z (n, 3), colored by the type types (n,) of its sound (plotly)."""
    px.scatter_3d(pd.DataFrame(dict(z1=z[:, 0], z2=z[:, 1], z3=z[:, 2], type=types)), x="z1", y="z2", z="z3",
                  color="type", color_discrete_map=COLORS, category_orders=dict(type=TYPES), opacity=0.6, height=550,
                  title="espace latent : type du son de chaque vecteur").update_traces(marker_size=3).show()


def plot_learning(learning, labels=LABELS):
    """Draws the learning of the sensorimotor model for each learning rate eta (learning: eta -> dict(trials (t,),
    scores (t, 16): the scores of the productions of the 16 types after each trial of trials)): the mean score along
    the trials, and the score of each type at the end."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.2))
    for eta, result in learning.items():
        axes[0].plot(result["trials"], result["scores"].mean(axis=1), label=f"η = {eta}")
    axes[0].set(xlabel="essai", ylabel="score moyen des 16 types", ylim=(0, 1.05), title="apprentissage")
    axes[0].legend()
    final = pd.DataFrame({f"η = {eta}": result["scores"][-1] for eta, result in learning.items()}, index=labels)
    final.plot.bar(ax=axes[1], ylim=(0, 1.05), title="score de chaque type à la fin")
    plt.tight_layout()
    plt.show()


def plot_motor_trajectories(W_path, z_exploration, A, eta, labels=LABELS, recognized_from=0.9):
    """Draws in 3D the trajectories of the motor commands W_path[:, :, s] (steps, 3, 16) of each type s along the
    learning (learning rate eta), and in pale points of the same color the commands of the babbling z_exploration
    (n, 3) whose sounds are recognized as this type (auditory activation A (n, 16) at least recognized_from) (plotly)."""
    figure = go.Figure()
    for s, label in enumerate(labels):
        recognized = z_exploration[A[:, s] >= recognized_from]
        figure.add_trace(go.Scatter3d(x=recognized[:, 0], y=recognized[:, 1], z=recognized[:, 2], mode="markers",
                                      marker=dict(size=2, color=COLORS[label], opacity=0.15), legendgroup=label,
                                      showlegend=False, hoverinfo="skip"))
        figure.add_trace(go.Scatter3d(x=W_path[:, 0, s], y=W_path[:, 1, s], z=W_path[:, 2, s], mode="lines+markers",
                                      marker=dict(size=2), line=dict(color=COLORS[label], width=4), name=label,
                                      legendgroup=label))
    figure.update_layout(height=600, title=f"trajectoires des commandes motrices (η = {eta})",
                         scene=dict(xaxis_range=[-1, 1], yaxis_range=[-1, 1], zaxis_range=[-1, 1]))
    figure.show()
