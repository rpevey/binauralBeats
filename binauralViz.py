import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from scipy.signal import spectrogram

def _black_theme(ax):
    ax.set_facecolor("black")
    ax.figure.set_facecolor("black")
    for spine in ax.spines.values():
        spine.set_color("white")
    ax.tick_params(colors="white", which="both")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    ax.grid(False)

def plot_waveform(audio_stereo, sample_rate=48000, seconds=0.03, start_sec=0.0,
                  show_overlay=True, beat_hz=None, out_png=None):
    n0 = int(start_sec * sample_rate)
    n1 = n0 + int(seconds * sample_rate)
    n1 = min(n1, audio_stereo.shape[0])

    t = np.arange(n0, n1) / sample_rate
    left = audio_stereo[n0:n1, 0]
    right = audio_stereo[n0:n1, 1]

    fig, ax = plt.subplots(figsize=(10, 4), dpi=200)
    _black_theme(ax)

    # Use viridis for lines
    cL = cm.viridis(0.15)
    cR = cm.viridis(0.85)
    ax.plot(t, left, color=cL, linewidth=1.2, label="Left")
    ax.plot(t, right, color=cR, linewidth=1.2, label="Right", alpha=0.9)

    if show_overlay and beat_hz is not None:
        t_rel = t - t[0]
        offset_wave = np.sin(2 * np.pi * beat_hz * t_rel)
        ax.plot(t, offset_wave, color=cm.viridis(0.55), linewidth=1.0,
                alpha=0.8, label=f"Offset ({beat_hz:.1f} Hz)")

    ax.set_xlabel("Time (s)")
    ax.set_xlim(start_sec, start_sec + seconds)
    ax.set_ylabel("Amplitude")
    ax.set_title(f"Waveform (window={seconds:.3f}s starting at {start_sec:.2f}s)")
    leg = ax.legend(frameon=True, facecolor="black", edgecolor="white")
    for text in leg.get_texts():
        text.set_color("white")

    fig.tight_layout()
    if out_png:
        fig.savefig(out_png, facecolor=fig.get_facecolor())
        plt.close(fig)
    else:
        return fig, ax

def plot_fft(audio_stereo, sample_rate=48000, window_sec=2.0, start_sec=0.0,
             max_hz=2000, out_png=None):
    n0 = int(start_sec * sample_rate)
    n1 = n0 + int(window_sec * sample_rate)
    n1 = min(n1, audio_stereo.shape[0])

    left = audio_stereo[n0:n1, 0].astype(np.float64)
    right = audio_stereo[n0:n1, 1].astype(np.float64)

    # Hann window reduces spectral leakage for nicer visuals
    w = np.hanning(len(left))
    left_w = left * w
    right_w = right * w

    freqs = np.fft.rfftfreq(len(left_w), d=1.0 / sample_rate)
    L = np.abs(np.fft.rfft(left_w))
    R = np.abs(np.fft.rfft(right_w))

    # Convert to dB scale (avoid log(0))
    eps = 1e-12
    L_db = 20 * np.log10(L + eps)
    R_db = 20 * np.log10(R + eps)

    fig, ax = plt.subplots(figsize=(10, 4), dpi=200)
    _black_theme(ax)

    ax.plot(freqs, L_db, color=cm.viridis(0.15), linewidth=1.2, label="Left")
    ax.plot(freqs, R_db, color=cm.viridis(0.85), linewidth=1.2, label="Right", alpha=0.9)

    ax.set_xlim(0, max_hz)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB, relative)")
    ax.set_title(f"FFT Spectrum (window={window_sec:.2f}s starting at {start_sec:.2f}s)")
    leg = ax.legend(frameon=True, facecolor="black", edgecolor="white")
    for text in leg.get_texts():
        text.set_color("white")

    fig.tight_layout()
    if out_png:
        fig.savefig(out_png, facecolor=fig.get_facecolor())
        plt.close(fig)
    else:
        return fig, ax

def plot_spectrogram(audio_stereo, sample_rate=48000,
                     nperseg=150000, noverlap=140000,
                     min_hz=10, max_hz=1200, out_png=None):
    left = audio_stereo[:, 0].astype(np.float64)
    right = audio_stereo[:, 1].astype(np.float64)

    f, t, Sxx_L = spectrogram(
        left,
        fs=sample_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        scaling="density",
        mode="magnitude"
    )

    _, _, Sxx_R = spectrogram(
        right,
        fs=sample_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        scaling="density",
        mode="magnitude"
    )

    #min_hz = 10  # mask everything below 10 Hz

    # Limit frequency range (and avoid 0 Hz for log axis)
    mask = (f >= min_hz) & (f <= max_hz)
    f = f[mask]
    Sxx_L = Sxx_L[mask, :]
    Sxx_R = Sxx_R[mask, :]

    # Convert to dB
    eps = 1e-12
    L_db = 20 * np.log10(Sxx_L + eps)
    R_db = 20 * np.log10(Sxx_R + eps)

    fig, ax = plt.subplots(figsize=(10, 4), dpi=200)
    _black_theme(ax)

    # Plot left channel
    imL = ax.pcolormesh(
        t, f, L_db,
        shading="auto",
        cmap="viridis",
        alpha=0.75
    )

    # Plot right channel slightly more transparent
    imR = ax.pcolormesh(
        t, f, R_db,
        shading="auto",
        cmap="viridis",
        alpha=0.45
    )

    ax.set_yscale("log")
    ax.set_ylim(min_hz, max_hz)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
#    ax.set_title("Spectrogram (Left + Right channels)")
    yticks = [10, 20, 50, 100, 200, 500, 1000]
    ax.set_yticks(yticks)
    ax.set_yticklabels([str(y) for y in yticks])


    cbar = fig.colorbar(imL, ax=ax)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="white")
    cbar.outline.set_edgecolor("white")

    fig.tight_layout()
    if out_png:
        fig.savefig(out_png, facecolor=fig.get_facecolor())
        plt.close(fig)
    else:
        return fig, ax

    