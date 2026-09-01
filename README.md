# Binaural Beats Generator

A simple standalone binaural beats generator and command line interface written in Python.

A YouTube video explaining the code and the wider project that it's a part of can be found here: https://youtu.be/bGC6eEdZV1E

---

## Overview

Binaural beats are an auditory illusion created when two pure sine tones of slightly different frequencies are presented separately to each ear through headphones. The brain perceives a third "beat" tone at the difference frequency — a tone that exists only as a neural computation, not in the physical audio signal. This project provides a real-time interactive binaural beats player, a command line audio file generator, and a suite of static and live visualizations for educational and creative use.

This codebase is part of a broader neuroscience communication project exploring the science of binaural beats, auditory perception, and brainwave entrainment.

---

## Repository Structure

```
binauralBeats/
├── binauralPlay.py       # Real-time interactive player with live visualizations
├── binauralCore.py       # Offline stereo audio generation engine
├── binauralCLI.py        # Command line interface for WAV file generation and static plots
├── binauralViz.py        # Static visualization functions (waveform, FFT, spectrogram)
└── notebooks/
    └── binauralBeats.ipynb   # Usage examples and scratch pad
```

---

## Requirements

- Python 3.10+
- numpy
- sounddevice
- soundfile
- matplotlib
- scipy
- colorednoise

Install dependencies with:

```bash
pip install numpy sounddevice soundfile matplotlib scipy colorednoise
```

> **Note:** The interactive player (`binauralPlay.py`) uses `msvcrt` for single-keystroke input and is currently intended for Windows. The offline generator (`binauralCLI.py`) and visualization scripts are cross-platform.

---

## Usage

### Interactive Player (`binauralPlay.py`)

Start the interactive player with default settings:

```bash
python binauralPlay.py --preset default
```

Start with a specific carrier and offset frequency:

```bash
python binauralPlay.py --carrier 220 --offset 7 --carrier-ear left
```

Start with a visualization:

```bash
# Live waveform display
python binauralPlay.py --preset alpha --viz waveform --viz-slow-factor 50

# Real spectrogram (FFT from audio output)
python binauralPlay.py --preset alpha --viz spectrogram

# Simulated spectrogram (Gaussian bloom from first principles)
python binauralPlay.py --preset delta --viz spect-sim

# Waveform + real spectrogram
python binauralPlay.py --preset delta --viz both-real

# Waveform + simulated spectrogram
python binauralPlay.py --preset delta --viz both-sim
```

#### Available Presets

| Key | Preset     | Carrier | Offset |
|-----|------------|---------|--------|
| 1   | default    | 250 Hz  | 6.0 Hz |
| 2   | delta      | 75 Hz   | 2.0 Hz |
| 3   | theta      | 100 Hz  | 6.0 Hz |
| 4   | alpha      | 120 Hz  | 10.0 Hz |
| 5   | low beta   | 150 Hz  | 16.0 Hz |
| 6   | high beta  | 200 Hz  | 25.0 Hz |
| 7   | low gamma  | 250 Hz  | 38.0 Hz |
| 8   | high gamma | 300 Hz  | 40.0 Hz |

#### Keyboard Controls

| Key | Action |
|-----|--------|
| Space | Swap carrier ear (left/right) |
| E / C | Carrier frequency fine step (+1 / -1 Hz) |
| R / V | Carrier frequency coarse step (+10 / -10 Hz) |
| I / , | Offset frequency fine step (+0.1 / -0.1 Hz) |
| U / M | Offset frequency coarse step (+1.0 / -1.0 Hz) |
| B | Cycle beat overlay: off → wave → envelope |
| N | Cycle noise background: none → white → pink → brown |
| 1–8 | Load preset |
| H | Show help |
| Q | Quit |

---

### Offline WAV Generator (`binauralCLI.py`)

Generate a 30-minute alpha wave binaural beats WAV file:

```bash
python binauralCLI.py --carrier 220 --beat 7 --minutes 30 --carrier-ear left --out alpha_220Hz_7Hz.wav
```

Generate a WAV file with static waveform and spectrogram plots:

```bash
python binauralCLI.py --carrier 220 --beat 7 --minutes 30 --carrier-ear left --out alpha_220Hz_7Hz.wav --plot-waveform --plot-spectrogram
```

Generate a WAV file with a carrier frequency glide from 220 Hz to 300 Hz:

```bash
python binauralCLI.py --carrier 220 --beat 7 --minutes 3 --carrier-ear left --carrier-end 300 --glide-start 5 --glide-duration 10 --out sweep.wav
```

---

### Notebook (`binauralBeats.ipynb`)

The included JupyterLab notebook contains usage examples for generating audio and plots directly in Python without the command line:

```python
from binauralCore import generate_binaural_stereo
from binauralViz import plot_waveform, plot_spectrogram
import soundfile as sf

audio = generate_binaural_stereo(220, 7, duration_sec=60, carrier_in_left=True)
sf.write("output.wav", audio, 48000, subtype="PCM_24")
plot_waveform(audio, seconds=0.3, beat_hz=7, out_png="waveform.png")
plot_spectrogram(audio, max_hz=1200, out_png="spectrogram.png")
```

---

## Notes

- **Headphones required** — binaural beats only work when each ear receives a separate tone. Speakers will not produce the effect.
- **Carrier range:** 10–1200 Hz
- **Offset range:** 0.5–40 Hz
- **Output level:** -3 dBFS peak by default
- Listen at a comfortable volume. Prolonged exposure to loud audio at any frequency can cause hearing damage.

---

## License

Apache 2.0 — see [LICENSE](LICENSE) for details.

## Author

Ryan Pevey — https://github.com/rpevey
