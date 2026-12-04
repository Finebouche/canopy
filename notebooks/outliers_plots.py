"""
Figures and interactive views of the notebook "2. Outliers study" (in notebooks/): the choice of the dataset, the
display of a phrase (the sequence of the phrases of its song, the spectrogram of the phrase and of its neighbors, and a
player), the explorers of the outliers (a clickable table, the 3D UMAP and t-SNE spaces of the phrases and a player),
the whole songs with their annotations shifted, and the tables and the figure of the comparison of the detectors.

The notebook computes the data (features, embeddings, outliers, scores of the detectors) and calls a function of this
module for each figure; its first cell puts notebooks/ on sys.path, e.g.

    from outliers_plots import PhraseView, outlier_explorer
    outlier_view = PhraseView(extract, phrase_colors, NEIGHBORS, CONTEXT, SPECTROGRAM, settings.speed, WIDTH,
                              denoise_choice)
    outlier_table, fig_out = outlier_explorer(outlier_view, spaces, info, all_phrases, all_labels, ...)
"""
import base64
import io
from collections import Counter

import anywidget
import ipywidgets as widgets
import librosa
import librosa.display
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import soundfile as sf
import traitlets
from IPython.display import HTML, display
from matplotlib.colors import to_hex, to_rgb, to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter
from plotly.subplots import make_subplots

from canopy.common import label_colors, phrase_colors as canary_phrase_colors

VERDICT_COLORS = {"true positive": "#2e7d32", "false positive": "#e53935"}  # (the table and the outlines in 3D)


def label_palette(labels, canary):
    """Colors of the labels of the phrases, the same in all the figures: those of the canary phrases
    (canopy.common.phrase_colors) if canary, else label_colors of the labels; TRASH in the dark grey of its segments in
    the first cells."""
    return {**(canary_phrase_colors() if canary else label_colors(labels)), "TRASH": "#555555"}


def dataset_selector(datasets, default, prepare):
    """Shows a list of the datasets (default chosen first), the case of the denoising of the audio listened to (set to
    the default of the dataset at each choice) and the messages of prepare(name), called at each choice and once at
    first. Returns the list and the case (their value: the dataset and the denoising read by the next cells)."""
    status = widgets.Output()
    dataset_choice = widgets.Dropdown(options=list(datasets), value=default, description="dataset",
                                      layout=widgets.Layout(width="320px"))
    # denoising of the audio listened to and of its spectrogram (read at each click)
    denoise_choice = widgets.Checkbox(value=datasets[dataset_choice.value].denoise, indent=False,
                                      description="denoise (noise profile of the parts without segment)")

    def choose_dataset(change=None):
        with status:
            status.clear_output()
            denoise_choice.value = datasets[dataset_choice.value].denoise  # (the default of the dataset)
            prepare(dataset_choice.value)

    dataset_choice.observe(choose_dataset, names="value")
    display(widgets.VBox([dataset_choice, denoise_choice, status]))
    choose_dataset()
    return dataset_choice, denoise_choice


class SpectrogramPlayer(anywidget.AnyWidget):
    """Spectrogram image and its audio: a cursor follows the playback (its time in the song sent back in position), a
    click on the image plays from there, the buttons play the phrase (with its silences) or the whole
    extract; each new click on a point (clicks) plays its phrase. The audio is played at speed times its rate
    (infrasounds sped up, ultrasounds slowed down)."""
    _esm = """
    function render({ model, el }) {
      el.innerHTML = `
        <div style="position:relative;display:inline-block;max-width:100%">
          <img style="display:block;max-width:100%;cursor:pointer">
          <div class="cursor" style="position:absolute;top:0;bottom:0;width:2px;background:#4fc3f7;display:none;
                                      pointer-events:none"></div>
        </div>
        <div style="margin:4px 0;font:12px sans-serif;display:flex;align-items:center;gap:8px">
          <button class="phrase">&#9654; phrase</button><button class="all">&#9654; with neighbors</button>
          <audio controls style="height:32px"></audio>
          <span style="color:#777">(click on the spectrogram to play from there)</span>
        </div>`;
      const img = el.querySelector("img"), cursor = el.querySelector(".cursor"), audio = el.querySelector("audio");
      const [phraseButton, allButton] = [el.querySelector(".phrase"), el.querySelector(".all")];
      const [phraseText, allText] = model.get("buttons");  // (a single text: the second button hidden)
      phraseButton.textContent = "\u25B6 " + phraseText;
      allButton.textContent = "\u25B6 " + allText;
      if (allText === undefined) allButton.style.display = "none";
      let stopAt = null, stopTimer = null, sent = 0, pressed = false;
      // a button pressed elsewhere in the page (turning a 3D graph): no position sent until its release, plotly
      // putting back the camera of its layout at each update of a trace during the gesture
      const press = (e) => { pressed = !el.contains(e.target); }, release = () => { pressed = false; };
      document.addEventListener("pointerdown", press, true);
      for (const type of ["pointerup", "pointercancel"]) document.addEventListener(type, release, true);
      window.addEventListener("blur", release);
      const t0 = () => model.get("t0");
      const xOf = (t) => model.get("left")
        + (t - t0()) / (model.get("t1") - t0()) * (model.get("right") - model.get("left"));
      const tick = () => {
        const t = t0() + audio.currentTime * model.get("speed");
        cursor.style.left = (100 * xOf(t)) + "%";
        cursor.style.display = "block";
        if (!pressed && performance.now() - sent > 50) {  // (the time in the song, for Python: 20 per second at most)
          model.set("position", t);
          model.save_changes();
          sent = performance.now();
        }
        if (stopAt !== null && t >= stopAt) { audio.pause(); stopAt = null; }
        if (!audio.paused) requestAnimationFrame(tick);
      };
      const playFrom = (t, until) => {
        audio.currentTime = Math.max(t - t0(), 0) / model.get("speed");
        stopAt = until;
        clearTimeout(stopTimer);
        audio.play();
      };
      audio.addEventListener("play", () => requestAnimationFrame(tick));
      // the end of the played phrase: a timer (tick, at each frame of the display, stops up to a frame late: much
      // for a short segment), set when the audio plays or seeks, checked against the clock of the audio when it fires
      // (the audio may start later than its "playing" event: the timer is set again for what is left)
      const stopAtEnd = () => {
        clearTimeout(stopTimer);
        if (stopAt === null || audio.paused) return;
        const left = ((stopAt - t0()) / model.get("speed") - audio.currentTime) / audio.playbackRate;
        if (left <= 0.002) { audio.pause(); stopAt = null; return; }
        stopTimer = setTimeout(stopAtEnd, left * 1000);
      };
      for (const type of ["playing", "seeked"]) audio.addEventListener(type, stopAtEnd);
      audio.addEventListener("seeked", tick);
      img.addEventListener("click", (e) => {
        const r = img.getBoundingClientRect(), f = (e.clientX - r.left) / r.width;
        const t = t0() + (f - model.get("left")) / (model.get("right") - model.get("left")) * (model.get("t1") - t0());
        if (t >= t0() && t <= model.get("t1")) playFrom(t, null);
      });
      phraseButton.addEventListener("click", () => playFrom(...model.get("phrase")));
      allButton.addEventListener("click", () => playFrom(t0(), null));
      const load = () => {
        img.src = model.get("image");
        audio.src = model.get("audio");
        cursor.style.display = "none";
      };
      model.on("change:clicks", () => { load(); playFrom(...model.get("phrase")); });
      load();
      return () => {  // (the view removed)
        audio.pause();
        document.removeEventListener("pointerdown", press, true);
        for (const type of ["pointerup", "pointercancel"]) document.removeEventListener(type, release, true);
        window.removeEventListener("blur", release);
      };
    }
    export default { render };
    """
    image = traitlets.Unicode("").tag(sync=True)  # data URL of the PNG
    audio = traitlets.Unicode("").tag(sync=True)  # data URL of the WAV
    t0 = traitlets.Float(0).tag(sync=True)  # time in the song of the start and of the end of the audio (s)
    t1 = traitlets.Float(1).tag(sync=True)
    left = traitlets.Float(0).tag(sync=True)  # fractions of the width of the image at t0 and t1
    right = traitlets.Float(1).tag(sync=True)
    phrase = traitlets.List([0, 0]).tag(sync=True)  # the clicked phrase with its silences (start, end in the song)
    clicks = traitlets.Int(0).tag(sync=True)
    buttons = traitlets.List(["phrase", "with neighbors"]).tag(sync=True)  # texts of the buttons (one: the first only)
    position = traitlets.Float(-1).tag(sync=True)  # time in the song of the playback (from the browser)
    speed = traitlets.Float(1).tag(sync=True)  # playback speed (the audio written at speed times its rate)


class PhraseView:
    """Display of a phrase (show): the sequence of the phrases of its song (header, an Output) and the spectrogram of
    the phrase and of its neighbors in a SpectrogramPlayer (player, hidden until the first phrase), which plays the
    phrase with the silences around it. extract(wave, t0, t1): (audio, rate) of the recording wave from t0 to t1 s, as
    listened to; neighbors: phrases shown before and after; context: s of silence played before and after the phrase,
    at most; spectrogram: (n_fft, hop_length, highest frequency in Hz) of the spectrogram; speed: playback speed of
    the audio (infrasounds sped up, ultrasounds slowed down); width: px of the spectrogram; denoise_choice: the case of
    the denoising (named in the header)."""

    def __init__(self, extract, phrase_colors, neighbors, context, spectrogram, speed, width, denoise_choice):
        self.extract, self.phrase_colors, self.neighbors, self.context = extract, phrase_colors, neighbors, context
        self.spectrogram, self.speed, self.width, self.denoise_choice = spectrogram, speed, width, denoise_choice
        self.header = widgets.Output()
        self.player = SpectrogramPlayer(layout=widgets.Layout(display="none"))

    def show(self, wave, phrases, j, title=""):
        """The phrase j of the song wave (phrases: those of the song): the sequence of the phrases of the song in the
        header, the spectrogram of the phrase and of its neighbors in the player, which plays the phrase with the
        silences around it (up to context seconds, not reaching the neighboring phrases); title: a line above."""
        phrase_colors, (n_fft, hop, fmax) = self.phrase_colors, self.spectrogram
        start, end, label = phrases[j]
        first, last = max(j - self.neighbors, 0), min(j + self.neighbors, len(phrases) - 1)  # (the spectrogram)
        t0 = max(phrases[first][0] - self.context, 0)
        audio, rate = self.extract(wave, t0, phrases[last][1] + self.context)
        t1 = t0 + len(audio) / rate

        # the phrases of the song as colored pills: the clicked one framed, its neighbors normal, the others faded
        def pill(text, color, k):
            r, g, b, _ = to_rgba(color)
            text_color = "#1a1a1a" if 0.299 * r + 0.587 * g + 0.114 * b > 0.6 else "white"  # (readable on the color)
            style = (f"background:{to_hex(color)};color:{text_color};"
                     "padding:2px 9px;border-radius:11px;font:12px sans-serif;"
                     + ("font-weight:bold;outline:2px solid #1a1a1a;outline-offset:1px;" if k == j else "")
                     + ("opacity:0.35;" if k is not None and not first <= k <= last else ""))
            return f'<span style="{style}">{text}</span>'
        sequence = " ".join([pill("START", "#d0d0d0", None)]
                            + [pill(lab, phrase_colors.get(lab, "grey"), k) for k, (_, _, lab) in enumerate(phrases)]
                            + [pill("END", "black", None)])

        with self.header:
            self.header.clear_output(wait=True)
            header = pill(label, phrase_colors.get(label, "grey"), j)
            title_line = f'<div style="font:bold 13px sans-serif;margin:8px 0 2px">{title}</div>' if title else ""
            display(HTML(f'{title_line}<div style="font:13px sans-serif;margin:6px 0">{header}'
                         f' phrase {j + 1} / {len(phrases)} of <b>{wave}</b>, {start:.2f}-{end:.2f} s '
                         f'({end - start:.2f} s){", denoised" if self.denoise_choice.value else ""}'
                         f'</div><div style="line-height:2.1">{sequence}</div>'))

        # spectrogram of the phrase and of its neighbors, sent to the player with its audio
        fig_clip = Figure(figsize=(self.width / 100, 2.8))  # (a figure of its own, not pyplot's current one)
        ax = fig_clip.subplots()
        fig_clip.subplots_adjust(left=0.05, right=0.99, top=0.97, bottom=0.18)
        S_clip = librosa.amplitude_to_db(np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop)), ref=np.max)
        librosa.display.specshow(S_clip, sr=rate, hop_length=hop, x_axis="time", y_axis="hz", ax=ax, cmap="magma",
                                 x_coords=t0 + np.arange(S_clip.shape[1]) * hop / rate)
        ax.set_ylim(0, fmax)
        for k in range(first, last + 1):  # the phrases on a band at the top, as in the first cell
            p_start, p_end, p_label = phrases[k]
            ax.axvspan(p_start, p_end, ymin=0.9, ymax=1, color=phrase_colors.get(p_label, "grey"))
            dark = np.dot(to_rgb(phrase_colors.get(p_label, "grey")), [0.299, 0.587, 0.114]) < 0.5  # (white label)
            ax.text((p_start + p_end) / 2, 0.95 * fmax, p_label, ha="center", va="center", fontsize=9,
                    fontweight="bold" if k == j else "normal", color="white" if dark else "black")
        ax.axvspan(t0, start, ymax=0.9, color="black", alpha=0.45)  # (the clicked phrase in full light)
        ax.axvspan(end, t1, ymax=0.9, color="black", alpha=0.45)
        ax.add_patch(Rectangle((start, 0), end - start, 0.9 * fmax, fill=False, edgecolor="white", linewidth=1.5))
        ax.set_xlim(t0, t1)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.set_xlabel("time in the song (s)")
        image = io.BytesIO()
        fig_clip.savefig(image, format="png", dpi=100)
        left, right = ax.get_position().x0, ax.get_position().x1  # (fractions of the width of the image at t0 and t1)
        sound = io.BytesIO()
        sf.write(sound, audio, round(rate * self.speed), format="WAV", subtype="PCM_16")
        player = self.player
        with player.hold_sync():
            player.image = "data:image/png;base64," + base64.b64encode(image.getvalue()).decode()
            player.audio = "data:audio/wav;base64," + base64.b64encode(sound.getvalue()).decode()
            player.t0, player.t1, player.left, player.right = t0, t1, left, right
            # (the silences around the phrase, up to context seconds, the neighboring phrases excluded, but never a
            # part of the phrase when they overlap it)
            previous_end = min(phrases[j - 1][1], start) if j > 0 else t0
            next_start = max(phrases[j + 1][0], end) if j + 1 < len(phrases) else t1
            player.phrase = [max(start - self.context, previous_end, t0), min(end + self.context, next_start, t1)]
            player.speed = self.speed
            player.clicks += 1  # (plays the phrase)
        player.layout.display = ""


class ClickableTable(anywidget.AnyWidget):
    """Table (scrolling, its header fixed) whose rows can be clicked, and the button of the cells which have one: each
    click sends back [row, column, "row" or "button", a number of its own] in clicked. With copy_lines (a line of text
    per row), a check box per row (the checked rows in checked) and a button copying copy_header and the lines of the
    checked rows (shown below it too, if the clipboard is not available)."""
    _esm = """
    function render({ model, el }) {
      const checkable = model.get("copy_lines").length > 0;
      el.innerHTML = `
        <style>.clickable-table tbody tr:hover td { filter: brightness(0.9); }</style>
        <div style="font:12px sans-serif;color:#777;margin:4px 0">${model.get("caption")}</div>
        <div style="font:12px sans-serif;margin:4px 0;align-items:center;gap:8px;
                    display:${checkable ? "flex" : "none"}">
          <button class="copy" style="font:12px sans-serif;cursor:pointer"></button>
          <span class="copied" style="color:#777"></span></div>
        <textarea class="copy-text" readonly style="display:none;width:900px;max-width:100%;height:110px;
                                                    font:11px monospace;margin:4px 0"></textarea>
        <div style="max-height:420px;overflow:auto;display:inline-block;border:1px solid #ddd">
          <table class="clickable-table" style="border-collapse:collapse;font:12px sans-serif">
            <thead></thead><tbody></tbody></table></div>`;
      const head = el.querySelector("thead"), body = el.querySelector("tbody");
      const th = (c) => `<th style="position:sticky;top:0;background:#f3f3f3;padding:4px 8px;text-align:left;
                                    border-bottom:1px solid #ccc;z-index:1">${c}</th>`;
      head.innerHTML = "<tr>" + (checkable ? th("validated") : "") + model.get("columns").map(th).join("") + "</tr>";
      const checked = new Set(model.get("checked"));
      const copyButton = el.querySelector(".copy"), copied = el.querySelector(".copied");
      const copyText = el.querySelector(".copy-text");
      const count = () => { copyButton.textContent = `\u29c9 copy the ${checked.size} validated rows`; };
      count();
      copyButton.addEventListener("click", async () => {
        const lines = [...checked].sort((a, b) => a - b).map((r) => model.get("copy_lines")[r]);
        copyText.value = [model.get("copy_header"), ...lines].join("\\n");
        copyText.style.display = "block";
        try {
          await navigator.clipboard.writeText(copyText.value);
          copied.textContent = `copied (${lines.length} rows)`;
        } catch (error) {  // (no clipboard: the selected text, to copy by hand if execCommand fails too)
          copyText.select();
          copied.textContent = document.execCommand("copy") ? `copied (${lines.length} rows)`
                                                            : "copy the text below";
        }
      });
      let selected = null;
      const send = (r, c, kind, element) => {
        if (selected) selected.style.outline = "";
        element.style.outline = "2px solid #e53935";
        element.style.outlineOffset = "-2px";
        selected = element;
        model.set("clicked", [r, c, kind, Date.now() + Math.random()]);  // (always a change, whatever the view)
        model.save_changes();
      };
      model.get("rows").forEach((row, r) => {
        const tr = body.insertRow();
        tr.style.cursor = "pointer";
        tr.title = model.get("row_title");
        if (checkable) {
          const td = tr.insertCell(), box = document.createElement("input");
          td.style.cssText = "padding:3px 8px;border-bottom:1px solid #eee;text-align:center";
          box.type = "checkbox";
          box.checked = checked.has(r);
          box.style.cursor = "pointer";
          box.addEventListener("click", (e) => e.stopPropagation());  // (not a click on the row)
          td.addEventListener("click", (e) => e.stopPropagation());
          box.addEventListener("change", () => {
            if (box.checked) checked.add(r); else checked.delete(r);
            model.set("checked", [...checked].sort((a, b) => a - b));
            model.save_changes();
            count();
          });
          td.appendChild(box);
        }
        row.forEach((cell, c) => {
          const td = tr.insertCell();
          td.textContent = cell.text;
          td.style.cssText = "padding:3px 8px;border-bottom:1px solid #eee;white-space:nowrap;" + (cell.style || "");
          td.addEventListener("click", () => send(r, c, "row", tr));
          if (cell.button) {
            const button = document.createElement("button");
            button.textContent = cell.button;
            button.title = cell.button_title || "";
            button.style.cssText = "margin-left:6px;font:11px sans-serif;padding:0 5px;cursor:pointer";
            button.addEventListener("click", (e) => { e.stopPropagation(); send(r, c, "button", button); });
            td.appendChild(button);
          }
        });
      });
    }
    export default { render };
    """
    caption = traitlets.Unicode("").tag(sync=True)
    columns = traitlets.List([]).tag(sync=True)
    rows = traitlets.List([]).tag(sync=True)  # rows of cells {text, style, button (its text), button_title}
    row_title = traitlets.Unicode("").tag(sync=True)  # tooltip of the rows
    clicked = traitlets.List([]).tag(sync=True)  # last click: [row, column, "row" or "button", a number of its own]
    copy_header = traitlets.Unicode("").tag(sync=True)  # first line of the copied text
    copy_lines = traitlets.List([]).tag(sync=True)  # line of each row in the copied text (none: no check boxes)
    checked = traitlets.List([]).tag(sync=True)  # checked rows


def label_cell(label, phrase_colors):
    """Cell of a label in a ClickableTable, on its color, with a button playing a typical phrase of the label."""
    r, g, b = to_rgb(phrase_colors.get(label, "grey"))
    text_color = "#1a1a1a" if 0.299 * r + 0.587 * g + 0.114 * b > 0.6 else "white"  # (readable on the color)
    return {"text": str(label), "style": f"background:{to_hex((r, g, b))};color:{text_color};font-weight:bold",
            "button": "♪ typical", "button_title": f"a typical {label} phrase (the next one at each click)"}


def phrase_spaces_figure(spaces, labels, sounds_like, info, marked, phrase_colors, width):
    """3D figure of the phrases in each space ({name: coordinates (phrases, 3)}, side by side): the phrases of each
    label faded, hovered with the label they sound like in this space (sounds_like: {name: label of each phrase}) and
    their song (info: (song, phrase index) of each phrase), and in each space an empty trace named marked, for the
    phrases to mark. Returns the FigureWidget and the (index of the marked trace, coordinates) of each space."""
    fig = go.FigureWidget(make_subplots(rows=1, cols=len(spaces), specs=[[{"type": "scene"}] * len(spaces)],
                                        subplot_titles=list(spaces), horizontal_spacing=0.01))
    marked_traces = []
    for col, (name, Y) in enumerate(spaces.items(), start=1):
        for label in sorted(set(labels)):
            index = np.flatnonzero(labels == label)
            fig.add_trace(go.Scatter3d(
                x=Y[index, 0], y=Y[index, 1], z=Y[index, 2], mode="markers", name=label, legendgroup=label,
                showlegend=col == 1, customdata=index, hoverinfo="text",
                text=[f"{label} (sounds like {sounds_like[name][k]}), phrase {info[k][1] + 1} of {info[k][0]}"
                      for k in index],
                marker=dict(size=4 if label == "TRASH" else 2, color=to_hex(phrase_colors.get(label, "grey")),
                            opacity=0.8 if label == "TRASH" else 0.2)),  # (TRASH: a few points)
                row=1, col=col)
        fig.add_trace(go.Scatter3d(x=[], y=[], z=[], mode="markers", name=marked, legendgroup=marked,
                                   showlegend=col == 1, hoverinfo="text"), row=1, col=col)
        marked_traces.append((len(fig.data) - 1, Y))
    axis = dict(showticklabels=False, title="")
    fig.update_scenes(xaxis=axis, yaxis=axis, zaxis=axis)
    fig.update_layout(width=width, height=750, margin=dict(l=0, r=0, t=60, b=0),
                      legend=dict(itemsizing="constant", font_size=10))
    return fig, marked_traces


def outlier_explorer(view, spaces, info, phrases, labels, sounds_like, outlier, outlier_index, suspicious_point,
                     split_of, typical, n_typical, validated):
    """Shows the table of the outliers (outlier_index: indices in info, (song, phrase index) of each phrase; those of
    the suspicious songs, suspicious_point, in grey) with the labels they sound like (sounds_like: {space: label of
    each phrase}), the PhraseView view, and the phrases in the UMAP and t-SNE spaces ({name: coordinates}), faded, the
    outliers marked (diamonds: those of the suspicious songs). A click on a row or on a phrase shows and plays it in
    view, the button of a label one of its typical phrases (typical: {label: indices}, the next one at each click,
    n_typical in the caption); the checked rows are the validated outliers (validated, a set of (song, phrase index),
    updated). Colors and width: those of view. Returns the table and the figure."""
    phrase_colors = view.phrase_colors
    typical_turn = Counter()  # typical phrases of each label already played
    rows, copy_lines = [], []
    for k in outlier_index:
        wave, j = info[k]
        start, end, label = phrases[wave][j]
        copy_lines.append("\t".join([wave, str(j + 1), f"{start:.3f}", f"{end:.3f}", label, sounds_like["UMAP"][k],
                                     sounds_like["t-SNE"][k]]))
        style = "color:#9a9a9a" if suspicious_point[k] else ""
        plain = [wave, split_of.get(wave, ""), j + 1, f"{start:.2f}", f"{end - start:.2f}"]
        rows.append([{"text": str(text), "style": style} for text in plain]
                    + [label_cell(lab, phrase_colors)
                       for lab in (label, sounds_like["UMAP"][k], sounds_like["t-SNE"][k])]
                    + [{"text": "yes" if suspicious_point[k] else "", "style": style}])
    table = ClickableTable(
        columns=["song", "split", "phrase", "start (s)", "duration (s)", "label", "sounds like (UMAP)",
                 "sounds like (t-SNE)", "suspicious song"],
        rows=rows, row_title="click: this outlier",
        caption=f"The {len(outlier_index)} outliers (in grey, at the end: those of the suspicious songs). Click a row "
                "to see and hear the outlier, the ♪ button of a label to see and hear a typical phrase of this "
                f"label (the next of its {n_typical} most typical ones at each click). Check the outliers whose label "
                "is wrong, and copy their list with the button.",
        copy_header="\t".join(["song", "phrase", "start (s)", "end (s)", "label", "sounds like (UMAP)",
                               "sounds like (t-SNE)"]),
        copy_lines=copy_lines, checked=[r for r, k in enumerate(outlier_index) if info[k] in validated])

    # the two spaces: the phrases faded, the outliers marked (diamonds: those of the suspicious songs)
    fig, marked_traces = phrase_spaces_figure(spaces, labels, sounds_like, info, "outliers", phrase_colors, view.width)
    for (trace_index, Y), name in zip(marked_traces, spaces):
        marked = fig.data[trace_index]
        marked.x, marked.y, marked.z = (Y[outlier_index, i] for i in range(3))
        marked.customdata = outlier_index
        marked.text = [f"{labels[k]} (sounds like {sounds_like[name][k]}), phrase {info[k][1] + 1} of {info[k][0]}"
                       for k in outlier_index]
        marked.marker = dict(size=6, color=[to_hex(phrase_colors.get(labels[k], "grey")) for k in outlier_index],
                             symbol=["diamond" if suspicious_point[k] else "circle" for k in outlier_index],
                             line=dict(width=2, color="#e53935"), opacity=1)
    fig.update_layout(title=f"The {outlier.sum()} outliers of the {len(info)} phrases of all the songs "
                            "(click a phrase to listen)")

    def show_point(k, title=None):
        """The phrase k (index in info), shown and played below the table."""
        wave, j = info[k]
        if title is None:
            title = (f"{'Outlier' if outlier[k] else 'Phrase'} {labels[k]}, sounds like {sounds_like['UMAP'][k]} "
                     f"(UMAP) and {sounds_like['t-SNE'][k]} (t-SNE)"
                     + (" (suspicious song)" if suspicious_point[k] else ""))
        view.show(wave, phrases[wave], j, title)

    def click_phrase(trace, points, selector):
        if points.point_inds:
            show_point(int(trace.customdata[points.point_inds[0]]))

    def click_cell(change):
        """A click in the table: on a row, its outlier; on the button of a label, a typical phrase of this label (the
        next one at each click)."""
        row, column, kind, _ = change["new"]
        k = outlier_index[row]
        if kind == "row":
            show_point(k)
            return
        label = {5: labels[k], 6: sounds_like["UMAP"][k], 7: sounds_like["t-SNE"][k]}[column]
        if len(typical[label]):
            n = typical_turn[label] % len(typical[label])
            typical_turn[label] += 1
            show_point(typical[label][n], f"Typical {label} phrase ({n + 1} / {len(typical[label])}, the nearest to "
                                          f"the mean of the {label} phrases first)")

    def check_outliers(change):
        """The checked rows of the table: the validated outliers."""
        validated.difference_update(info[k] for k in outlier_index)
        validated.update(info[outlier_index[r]] for r in change["new"])

    for trace in fig.data:
        trace.on_click(click_phrase)
    table.observe(click_cell, names="clicked")
    table.observe(check_outliers, names="checked")
    display(widgets.VBox([table, view.header, view.player, fig]))
    return table, fig


def shifted_songs_view(corrected, suspicious, best_shift, first_shift, shifts, phrases, extract, phrase_colors,
                       spectrogram, speed, width):
    """Shows a list of the songs whose annotations are corrected in the files (corrected: {song: correction, s}) or
    seem shifted (suspicious, at their estimated shift best_shift: {song: s}), a slider of the shift (shifts: the
    shifts tried, its range), the spectrogram of the whole chosen song with its annotations (phrases: {song: phrases})
    in the top band and the shifted ones in the band below, and a player of the song (extract(wave): (audio, rate) of
    the recording, as listened to). The chosen song starts at first_shift ({song: s}). spectrogram: (n_fft,
    hop_length, highest frequency in Hz) of the spectrogram; speed: playback speed of the audio; width: px of the
    spectrogram. Returns the list and the slider."""
    n_fft, hop, fmax = spectrogram
    song_choice = widgets.Dropdown(
        options=[(f"{w} (corrected in the files by {s:+.3f} s)", w) for w, s in corrected.items()]
                + [(f"{w} (suspicious, estimated shift {best_shift[w]:+.2f} s)", w) for w in suspicious],
        description="song", layout=widgets.Layout(width="560px"))
    shift_slider = widgets.FloatSlider(min=shifts[0], max=max([shifts[-1], *(-s for s in corrected.values())]),
                                       step=0.005, description="shift (s)", continuous_update=False,
                                       readout_format="+.3f", layout=widgets.Layout(width="500px"))
    song_view = widgets.VBox()

    def show_song():
        """The spectrogram of the whole chosen song, its annotations at the top and the shifted ones below, and a
        player."""
        wave = song_choice.value
        audio, rate = extract(wave)
        t1 = len(audio) / rate
        fig_song = Figure(figsize=(width / 100, 3.4))  # (a figure of its own, not pyplot's current one)
        ax = fig_song.subplots()
        fig_song.subplots_adjust(left=0.05, right=0.99, top=0.9, bottom=0.15)
        S_song = librosa.amplitude_to_db(np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop)), ref=np.max)
        librosa.display.specshow(S_song, sr=rate, hop_length=hop, x_axis="time", y_axis="hz", ax=ax, cmap="magma")
        ax.set_ylim(0, fmax)
        shifted = [(max(start + shift_slider.value, 0.0), max(end + shift_slider.value, 0.01), label)
                   for start, end, label in phrases[wave]]  # (kept within the song)
        for song_phrases, low in ((phrases[wave], 0.9), (shifted, 0.8)):  # two bands of the phrases at the top
            for p_start, p_end, p_label in song_phrases:
                ax.axvspan(p_start, p_end, ymin=low, ymax=low + 0.1, color=phrase_colors.get(p_label, "grey"))
                if p_end - p_start > 0.008 * t1:  # (the label of the wide ones)
                    dark = np.dot(to_rgb(phrase_colors.get(p_label, "grey")), [0.299, 0.587, 0.114]) < 0.5
                    ax.text((p_start + p_end) / 2, (low + 0.05) * fmax, p_label, ha="center", va="center",
                            fontsize=7, color="white" if dark else "black")
        ax.set_xlim(0, t1)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.0f"))
        ax.set_xlabel("time in the song (s)")
        correction = f" (corrected in the files by {corrected[wave]:+.3f} s)" if wave in corrected else ""
        ax.set_title(f"{wave}: annotations{correction} (top band) and annotations shifted by "
                     f"{shift_slider.value:+.3f} s (band below)", fontsize=10, loc="left")
        image, sound = io.BytesIO(), io.BytesIO()
        fig_song.savefig(image, format="png", dpi=100)
        sf.write(sound, audio, round(rate * speed), format="WAV", subtype="PCM_16")
        song_view.children = [SpectrogramPlayer(
            image="data:image/png;base64," + base64.b64encode(image.getvalue()).decode(),
            audio="data:audio/wav;base64," + base64.b64encode(sound.getvalue()).decode(),
            t0=0, t1=t1, left=ax.get_position().x0, right=ax.get_position().x1, phrase=[0, t1], buttons=["song"],
            speed=speed)]

    def choose_song(change=None):
        """The chosen song, at its first shift (unshifted: the corrected songs; the estimated one: the others)."""
        if shift_slider.value != first_shift[song_choice.value]:
            shift_slider.value = first_shift[song_choice.value]  # (redraws)
        else:
            show_song()

    song_choice.observe(choose_song, names="value")
    shift_slider.observe(lambda change: show_song(), names="value")
    choose_song()
    display(widgets.VBox([widgets.HBox([song_choice, shift_slider]), song_view]))
    return song_choice, shift_slider


def shifted_songs_table(rows):
    """Table of the songs whose phrases rarely sound like their label (rows: a dict per song), their agreements in
    percent and the best shift of their annotations (column starting with "best shift") in seconds."""
    columns = rows[0].keys()
    display(pd.DataFrame(rows).style.format(
        {"sound like their label": "{:.0%}", "kNN agreement": "{:.0%}", "kNN agreement after the shift": "{:.0%}",
         **{column: "{:+.2f}" for column in columns if column.startswith("best shift")}}, precision=2)
            .hide(axis="index")
            .set_caption("Songs whose phrases rarely sound like their label (annotations shifted in time?)"))


def flagged_table(summary):
    """Table of the number of phrases flagged by each detector (summary: columns detector and flagged)."""
    display(summary[["detector", "flagged"]].style.hide(axis="index")
            .set_caption("Phrases flagged by each detector (songs with shifted annotations excepted)"))


def detectors_table(summary, n_scored, n_relabeled):
    """Table of the phrases flagged by each detector (summary: columns detector, flagged, true and false positives,
    precision and recall) among the n_scored phrases of the songs without shifted annotations, n_relabeled of them
    relabeled since the record."""
    display(summary.rename(columns={"true": "true positives", "false": "false positives"}).style.format(
        {"precision": "{:.0%}", "recall": "{:.0%}"}).hide(axis="index").set_caption(
        f"Each detector on the {n_scored} phrases of the songs without shifted annotations: true positives (of the "
        f"{n_relabeled} phrases relabeled since the record) and false positives"))


def cross_validation_table(cv, n_splits):
    """Table of the precision and the recall of each detector (cv: their columns, a row per detector) on the other
    half of the songs, over n_splits random halves."""
    display(cv.style.format("{:.0%}").set_caption(
        f"Cross-validation ({n_splits} random halves of the songs): precision and recall on the other half"))


def pairs_figure(pairs, front, summary, n_relabeled):
    """Scatter plot of the false positives against the true positives (of n_relabeled) of all the pairs of base
    detectors (pairs: columns combination, true, false), of their Pareto front (front) and of the chosen detectors
    (summary: columns detector, true, false)."""
    fig_pairs = go.Figure()
    fig_pairs.add_trace(go.Scatter(x=pairs["true"], y=pairs["false"], mode="markers", name="all the pairs",
                                   text=pairs["combination"], hoverinfo="text+x+y",
                                   marker=dict(size=5, color="#b0b0b0")))
    fig_pairs.add_trace(go.Scatter(x=front["true"], y=front["false"], mode="lines+markers", name="Pareto front",
                                   text=front["combination"], hoverinfo="text+x+y", line=dict(color="#2a78d6")))
    fig_pairs.add_trace(go.Scatter(x=summary["true"], y=summary["false"], mode="markers+text", name="DETECTORS",
                                   text=summary["detector"], textposition="top left",
                                   marker=dict(size=11, symbol="diamond", color="#eb6834")))
    fig_pairs.update_layout(width=1000, height=560, xaxis_title=f"true positives (of {n_relabeled})",
                            yaxis_title="false positives", title="Detectors and pairs of base detectors")
    fig_pairs.show()


def detector_explorer(view, spaces, info, phrases, labels, knn_like, umap_like, corrected_label, flagged_by, verdict,
                      shifted_point, split_of, detectors, selections, typicals, detector, subsets, subset, n_typical,
                      validated):
    """Shows a list of the detectors ({name: flags of the phrases}, detector chosen first) and of the subsets of their
    phrases (subset chosen first), the table of the phrases of the chosen detector and subset (selections: {(detector,
    subset): indices in info, (song, phrase index) of each phrase}; in grey those of the shifted songs, shifted_point)
    with the labels they sound like (knn_like, umap_like), the detectors flagging them (flagged_by), their label
    corrected since the record (corrected_label) and their verdict (true or false positive), the PhraseView view, and
    the phrases in the UMAP and t-SNE spaces ({name: coordinates}), faded, those of the table marked (diamonds: those
    of the shifted songs; outline green: true positives, red: false positives, grey: no verdict). A click on a row or
    on a phrase shows and plays it in view, the button of a label one of its typical phrases (typicals: {detector:
    {label: indices}}, the next one at each click, n_typical in the caption); the checked rows are the validated
    phrases (validated, a set of (song, phrase index), updated). Only the table is rebuilt at each choice. Colors and
    width: those of view. Returns the list of the detectors, that of the subsets and the figure."""
    phrase_colors = view.phrase_colors
    typical_turn = Counter()  # typical phrases of each label already played
    shown, typical, table = None, None, None  # (the phrases of the table, their typical phrases, the table)

    def show_point(k, title=None):
        """The phrase k (index in info), shown and played below the table."""
        wave, j = info[k]
        flagged = detectors[detector_choice.value][k]
        if title is None:
            title = (f"{'Flagged phrase' if flagged else 'Phrase'} {labels[k]}, sounds like {knn_like[k]} "
                     f"(kNN) and {umap_like[k]} (UMAP)"
                     + (f", corrected to {corrected_label[k]}" if corrected_label[k] else "")
                     + (f" ({verdict[k]} of {detector_choice.value})" if flagged and verdict[k] else "")
                     + (" (shifted song)" if shifted_point[k] else ""))
        view.show(wave, phrases[wave], j, title)

    def click_phrase(trace, points, selector):
        if points.point_inds:
            show_point(int(trace.customdata[points.point_inds[0]]))

    def click_cell(change):
        """A click in the table: on a row, its phrase; on the button of a label, a typical phrase of this label (the
        next one at each click)."""
        row, column, kind, _ = change["new"]
        k = shown[row]
        if kind == "row":
            show_point(k)
            return
        label = {5: labels[k], 6: knn_like[k], 7: umap_like[k], 9: corrected_label[k]}[column]
        if len(typical.get(label, [])):
            n = typical_turn[label] % len(typical[label])
            typical_turn[label] += 1
            show_point(typical[label][n], f"Typical {label} phrase ({n + 1} / {len(typical[label])}, the nearest to "
                                          f"the mean of the {label} phrases first)")

    def check_phrases(change):
        """The checked rows of the table: the validated phrases."""
        validated.difference_update(info[k] for k in shown)
        validated.update(info[shown[r]] for r in change["new"])

    # the two spaces: all the phrases faded, the selected ones marked at each choice
    fig, marked_traces = phrase_spaces_figure(spaces, labels, {name: knn_like for name in spaces}, info, "selected",
                                              phrase_colors, view.width)
    for trace in fig.data:
        trace.on_click(click_phrase)
    detector_choice = widgets.Dropdown(options=list(detectors), value=detector, description="detector",
                                       layout=widgets.Layout(width="420px"))
    subset_choice = widgets.ToggleButtons(options=subsets, value=subset)
    table_box = widgets.VBox()  # (only the table is rebuilt at each choice: the figure and the player stay)

    def show_selection(change=None):
        """The phrases of the chosen detector and subset: in the table and marked in the two spaces."""
        nonlocal shown, typical, table
        detector, subset = detector_choice.value, subset_choice.value
        shown, typical = selections[detector, subset], typicals[detector]
        rows, copy_lines = [], []
        for k in shown:
            wave, j = info[k]
            start, end, label = phrases[wave][j]
            style = "color:#9a9a9a" if shifted_point[k] else ""
            verdict_style = f"color:{VERDICT_COLORS[verdict[k]]};font-weight:bold" if verdict[k] else style
            plain = [wave, split_of.get(wave, ""), j + 1, f"{start:.2f}", f"{end - start:.2f}"]
            rows.append([{"text": str(text), "style": style} for text in plain]
                        + [label_cell(lab, phrase_colors) for lab in (label, knn_like[k], umap_like[k])]
                        + [{"text": flagged_by[k], "style": style},
                           label_cell(corrected_label[k], phrase_colors) if corrected_label[k]
                           else {"text": "", "style": style},
                           {"text": "yes" if shifted_point[k] else "", "style": style},
                           {"text": verdict[k], "style": verdict_style}])
            copy_lines.append("\t".join([wave, str(j + 1), f"{start:.3f}", f"{end:.3f}", label, knn_like[k],
                                         umap_like[k], corrected_label[k], verdict[k]]))
        what = {"all": "outliers", "true positives": "true positives (relabeled since the record)",
                "false positives": "false positives (not relabeled since the record)"}[subset]
        old_table, table = table, ClickableTable(
            columns=["song", "split", "phrase", "start (s)", "duration (s)", "label", "sounds like (kNN)",
                     "sounds like (UMAP)", "flagged by", "corrected since the record", "shifted song", "verdict"],
            rows=rows, row_title="click: this phrase",
            caption=f"The {len(shown)} {what} of {detector}"
                    + (" (in grey, at the end: those of the songs with shifted annotations)" if subset == "all" else "")
                    + ". Click a row to see and hear the phrase, the ♪ button of a label to see and hear a typical "
                      f"phrase of this label (the next of its {n_typical} most typical ones at each click). Check the "
                      "phrases whose label is wrong, and copy their list with the button.",
            copy_header="\t".join(["song", "phrase", "start (s)", "end (s)", "label", "sounds like (kNN)",
                                   "sounds like (UMAP)", "corrected since the record", "verdict"]),
            copy_lines=copy_lines, checked=[r for r, k in enumerate(shown) if info[k] in validated])
        table.observe(click_cell, names="clicked")
        table.observe(check_phrases, names="checked")
        with fig.batch_update():
            for trace_index, Y in marked_traces:
                marked = fig.data[trace_index]
                marked.x, marked.y, marked.z = (Y[shown, i] for i in range(3))
                marked.customdata = shown
                marked.text = [f"{labels[k]} (sounds like {knn_like[k]})"
                               + (f", corrected to {corrected_label[k]}" if corrected_label[k] else "")
                               + (f", {verdict[k]}" if verdict[k] else "")
                               + f", phrase {info[k][1] + 1} of {info[k][0]}" for k in shown]
                marked.marker = dict(
                    size=6, opacity=1, color=[to_hex(phrase_colors.get(labels[k], "grey")) for k in shown],
                    symbol=["diamond" if shifted_point[k] else "circle" for k in shown],
                    line=dict(width=2, color=[VERDICT_COLORS.get(verdict[k], "#9a9a9a") for k in shown]))
            fig.layout.title.text = (f"{len(shown)} phrases ({subset}) of {detector} among the {len(info)} phrases "
                                     "(click a phrase to listen)")
        table_box.children = [table]
        if old_table is not None:
            old_table.close()

    detector_choice.observe(show_selection, names="value")
    subset_choice.observe(show_selection, names="value")
    show_selection()
    display(widgets.VBox([widgets.HBox([detector_choice, subset_choice]), table_box, view.header, view.player, fig]))
    return detector_choice, subset_choice, fig
