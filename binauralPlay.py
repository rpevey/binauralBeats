import argparse
import math
import sys
import time
from dataclasses import dataclass
import colorednoise as cn
#keystroke controls on windows
import numpy as np
import sounddevice as sd
#Viz
import threading


def db_to_amp(db: float) -> float:
    return 10 ** (db / 20.0)


def cosine_ease_01(x01: np.ndarray) -> np.ndarray:
    # 0 -> 1 with 0 slope at ends
    return 0.5 - 0.5 * np.cos(np.pi * x01)


def build_cosine_segment(start: float, end: float, n: int) -> np.ndarray:
    if n <= 0:
        return np.array([], dtype=np.float64)
    if n == 1:
        return np.array([end], dtype=np.float64)
    x = np.linspace(0.0, 1.0, n, dtype=np.float64)
    y = cosine_ease_01(x)
    return start + (end - start) * y


PRESETS = {
    "default": {
        "carrierHz": 250.0,
        "offsetHz": 6.0,
        "carrierInLeft": True,
        # glide placeholder stays empty for now
    },

    "delta": {
        "carrierHz": 75.0,
        "offsetHz": 2.0,
    },

    "theta": {
        "carrierHz": 100.0,
        "offsetHz": 6.0,
    },

    "alpha": {
        "carrierHz": 120.0,
        "offsetHz": 10.0,
    },

    "low beta": {
        "carrierHz": 150.0,
        "offsetHz": 16.0,
    },
    
    "high beta": {
        "carrierHz": 200.0,
        "offsetHz": 25.0,
    },
    
    "low gamma": {
        "carrierHz": 250.0,
        "offsetHz": 38.0,
    },
    
    "high gamma": {
        "carrierHz": 300.0,
        "offsetHz": 40.0,
    },
}
PRESET_KEYS = list(PRESETS.keys())


@dataclass
class SmoothParam:
    current: float
    target: float
    glide_samples_remaining: int = 0
    glide_total_samples: int = 0
    glide_start_value: float = 0.0

    def set_target(self, new_target: float, glide_samples: int):
        self.target = float(new_target)
        self.glide_total_samples = int(max(0, glide_samples))
        self.glide_samples_remaining = self.glide_total_samples
        self.glide_start_value = float(self.current)

    def render_block(self, n: int) -> np.ndarray:
        """
        Returns an array of length n giving the per-sample parameter value for this block.
        Updates internal state.
        """
        if self.glide_samples_remaining <= 0 or self.current == self.target:
            self.current = self.target
            return np.full(n, self.current, dtype=np.float64)

        # How many samples in this block are still part of the glide?
        g = min(n, self.glide_samples_remaining)

        # We need to know progress within the glide
        # progress index for the *next* sample in the glide:
        progressed = self.glide_total_samples - self.glide_samples_remaining

        # Build segment of length g using cosine easing from start->target
        # across the entire glide duration, but we only take the slice for this block.
        # To do that efficiently, we build x positions for this slice only.
        idx = np.arange(progressed, progressed + g, dtype=np.float64)
        x = idx / max(1.0, (self.glide_total_samples - 1))
        y = cosine_ease_01(x)
        seg = self.glide_start_value + (self.target - self.glide_start_value) * y

        # Fill remainder of block with target once glide completes
        out = np.empty(n, dtype=np.float64)
        out[:g] = seg

        self.glide_samples_remaining -= g
        if self.glide_samples_remaining <= 0:
            self.current = self.target
            if g < n:
                out[g:] = self.current
        else:
            # current becomes last value produced in this block
            self.current = float(out[g - 1])
            if g < n:
                out[g:] = self.current
        return out


@dataclass
class Ramp:
    value: float = 0.0
    target: float = 1.0
    remaining: int = 0
    total: int = 0
    start: float = 0.0

    def set(self, target: float, samples: int):
        self.target = float(target)
        self.total = int(max(0, samples))
        self.remaining = self.total
        self.start = float(self.value)

    def render_block(self, n: int) -> np.ndarray:
        if self.remaining <= 0 or self.value == self.target:
            self.value = self.target
            return np.full(n, self.value, dtype=np.float64)

        g = min(n, self.remaining)
        progressed = self.total - self.remaining

        idx = np.arange(progressed, progressed + g, dtype=np.float64)
        x = idx / max(1.0, (self.total - 1))
        y = cosine_ease_01(x)
        seg = self.start + (self.target - self.start) * y

        out = np.empty(n, dtype=np.float64)
        out[:g] = seg

        self.remaining -= g
        if self.remaining <= 0:
            self.value = self.target
            if g < n:
                out[g:] = self.value
        else:
            self.value = float(out[g - 1])
            if g < n:
                out[g:] = self.value
        return out


_NOISE_AMP = 0.08   # noise amplitude relative to full scale — adjust to taste

class BinauralPlayer:
    def __init__(self, config: dict, blocksize: int = 1024):
        self.config = config
        self.sr = int(config["sampleRate"])
        self.blocksize = int(blocksize)

        #Vizualizations
        # Ring buffer for visualization (stereo)
        viz_cfg = self.config.get("viz", {}) or {}
        self.viz_mode = viz_cfg.get("mode", "none")
        self.viz_window_sec = float(viz_cfg.get("windowSec", 0.3))     # displayed seconds
        self.viz_slow_factor = float(viz_cfg.get("slowFactor", 50.0))  # time-stretch factor
        
        self.viz_real_window_sec = self.viz_window_sec * self.viz_slow_factor  # real seconds stored
        self.viz_real_n = max(1, int(round(self.viz_real_window_sec * self.sr)))
        self.viz_display_n = max(1, int(round(self.viz_window_sec * self.sr)))
        self.viz_phase_b = 0.0  # beat lineform
        self._viz_buf = np.zeros((self.viz_real_n, 2), dtype=np.float32)
        self._viz_write = 0
        self._viz_lock = threading.Lock()

        # audio parameters
        self.amp = db_to_amp(float(config["peakDbfs"]))
        self.carrier_in_left = bool(config["carrierInLeft"])

        # smooth params (cosine micro-glide)
        glide_ms = float(config.get("paramGlideMs", 80.0))
        self.param_glide_samples = max(1, int(round(glide_ms / 1000.0 * self.sr)))

        self.carrier = SmoothParam(float(config["carrierHz"]), float(config["carrierHz"]))
        self.offset = SmoothParam(float(config["offsetHz"]), float(config["offsetHz"]))

        # start/stop ramp to avoid clicks
        ramp_ms = float(config.get("transportRampMs", 30.0))
        self.ramp_samples = max(1, int(round(ramp_ms / 1000.0 * self.sr)))
        self.transport = Ramp(value=0.0)
        self.transport.set(1.0, self.ramp_samples)

        # phase accumulators (radians), keep continuous across blocks
        self.phase_l = 0.0
        self.phase_r = 0.0
        # Visualization-only oscillator phases (for smooth display)
        self.viz_phase_l = 0.0
        self.viz_phase_r = 0.0

        # Noise buffer — pre-generate large chunks to avoid per-block discontinuities
        self._noise_buf = np.zeros(self.sr * 2, dtype=np.float32)  # 2 seconds of noise
        self._noise_read = 0
        self._noise_mode_current = "none"
        
        self._stop_requested = False
        self._stream = None

    def _refill_noise(self, mode: str):
        import colorednoise as cn
        exponent = {"white": 0, "pink": 1, "brown": 2}[mode]
        n = len(self._noise_buf)
        noise = cn.powerlaw_psd_gaussian(exponent, n).astype(np.float32)
        peak = np.max(np.abs(noise))
        if peak > 0:
            noise = noise / peak
        self._noise_buf = noise
        self._noise_read = 0
        self._noise_mode_current = mode
        
    def request_stop(self):
        # ramp down, then stop after ramp completes
        self._stop_requested = True
        self.transport.set(0.0, self.ramp_samples)

    def set_carrier(self, hz: float):
        self.carrier.set_target(hz, self.param_glide_samples)

    def set_offset(self, hz: float):
        self.offset.set_target(hz, self.param_glide_samples)

    def toggle_ear(self):
        self.carrier_in_left = not self.carrier_in_left
        self.config["carrierInLeft"] = self.carrier_in_left

    def _callback(self, outdata, frames, time_info, status):
        if status:
            # Keep it non-fatal; dropouts can happen.
            pass

        # Render param envelopes for this block
        carrier_hz = self.carrier.render_block(frames)
        offset_hz = self.offset.render_block(frames)

        # Guardrails (soft clamp) to avoid negative or insane values during live editing
        carrier_hz = np.clip(carrier_hz, 10.0, 1200.0)
        offset_hz = np.clip(offset_hz, 0.5, 40.0)

        if self.carrier_in_left:
            left_hz = carrier_hz
            right_hz = carrier_hz + offset_hz
        else:
            left_hz = carrier_hz + offset_hz
            right_hz = carrier_hz

        # Phase increments per sample
        # dphi = 2*pi*f/sr
        dphi_l = (2.0 * np.pi * left_hz) / self.sr
        dphi_r = (2.0 * np.pi * right_hz) / self.sr

        # Integrate phase across the block, starting from last phase
        phase_l = self.phase_l + np.cumsum(dphi_l)
        phase_r = self.phase_r + np.cumsum(dphi_r)

        # Update stored phase to last value (wrap to keep numbers bounded)
        self.phase_l = float(phase_l[-1] % (2.0 * np.pi))
        self.phase_r = float(phase_r[-1] % (2.0 * np.pi))

        # Transport ramp (start/stop smoothing)
        gain = self.transport.render_block(frames)

        left = self.amp * gain * np.sin(phase_l)
        right = self.amp * gain * np.sin(phase_r)

        noise_mode = self.config.get("noiseMode", "none")
        if noise_mode != "none":
            # Refill if mode changed or buffer nearly exhausted
            if noise_mode != self._noise_mode_current or self._noise_read + frames > len(self._noise_buf):
                self._refill_noise(noise_mode)

            noise = self._noise_buf[self._noise_read:self._noise_read + frames]
            self._noise_read += frames
            left  = left  + noise * _NOISE_AMP
            right = right + noise * _NOISE_AMP

        out = np.column_stack([left, right]).astype(np.float32)


        # Update visualization ring buffer
        if self.viz_mode != "none":
            with self._viz_lock:
                n = out.shape[0]
                w = self._viz_write
                end = w + n
        
                if end <= self.viz_real_n:
                    self._viz_buf[w:end, :] = out
                else:
                    first = self.viz_real_n - w
                    self._viz_buf[w:self.viz_real_n, :] = out[:first, :]
                    remain = n - first
                    self._viz_buf[0:remain, :] = out[first:, :]
        
                self._viz_write = (w + n) % self.viz_real_n

        
        outdata[:] = out

        # Stop stream cleanly once we've ramped down
        if self._stop_requested and self.transport.value <= 0.000001 and self.transport.remaining <= 0:
            raise sd.CallbackStop()

    def get_viz_buffer(self) -> np.ndarray:
        with self._viz_lock:
            w = self._viz_write
            if w == 0:
                return self._viz_buf.copy()
            return np.vstack([self._viz_buf[w:, :], self._viz_buf[:w, :]]).copy()

    def start(self, device=None):
        self._stream = sd.OutputStream(
            samplerate=self.sr,
            channels=2,
            dtype="float32",
            blocksize=self.blocksize,
            device=device,
            callback=self._callback
        )
        self._stream.start()

    def close(self):
        if self._stream is not None:
            try:
                self._stream.stop()
            except Exception:
                pass
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None


def print_help():
    print("\nInteractive binaural player controls:")
    print("  Space        Swap which ear gets the carrier tone (left/right)")
    print("  V / R        Carrier tone big step (+10 Hz/-10 Hz)")
    print("  E / C        Carrier tone small step (+1 Hz/-1 Hz)")
    print("  U / M        Offset tone big step (+1.0 Hz/-1.0 Hz)")
    print("  I / ,        Offset tone small step (+0.1 Hz/-0.1 Hz)")
    print("  B / b        Cycle beat overlay: off -> wave -> envelope")
    print("  N / n        Cycle noise: none -> white -> pink -> brown")
    print("  H / h        Help")
    print("  Q / q        Quit")
    print("\nPresets:")
    print("  1            default:    carrier 250 Hz,  offset 6.0 Hz")
    print("  2            delta:      carrier 75 Hz,  offset 2.0 Hz")
    print("  3            theta:      carrier 100 Hz,  offset 6.0 Hz")
    print("  4            alpha:      carrier 120 Hz,  offset 10.0 Hz")
    print("  5            low beta:   carrier 150 Hz,  offset 16.0 Hz")
    print("  6            high beta:  carrier 200 Hz,  offset 25.0 Hz")
    print("  7            low gamma:  carrier 250 Hz,  offset 38.0 Hz")
    print("  8            high gamma: carrier 300 Hz, offset 40.0 Hz")
    print("")
    print("Notes:")
    print("  Carrier range: 10–1200 Hz")
    print("  Offset range: 0.5–40 Hz")
    print("")


def apply_preset_to_player(player, preset: dict):
    if "carrierHz" in preset:
        player.set_carrier(preset["carrierHz"])

    if "offsetHz" in preset:
        player.set_offset(preset["offsetHz"])

    if "carrierInLeft" in preset:
        player.carrier_in_left = bool(preset["carrierInLeft"])


def apply_beat_viz_mode(ui, lineBeat, lineEnvTop, lineEnvBot):
    mode = ui.get("beatVizMode", "off")
    if lineBeat is None:
        return

    if mode == "off":
        lineBeat.set_visible(False)
        lineEnvTop.set_visible(False)
        lineEnvBot.set_visible(False)
    elif mode == "wave":
        lineBeat.set_visible(True)
        lineEnvTop.set_visible(False)
        lineEnvBot.set_visible(False)
    elif mode == "env":
        lineBeat.set_visible(False)
        lineEnvTop.set_visible(True)
        lineEnvBot.set_visible(True)


#Initiate live waveform visualization
def init_waveform_viz(player: BinauralPlayer, ui: dict):
    import matplotlib.pyplot as plt

    viz = player.config.get("viz", {}) or {}
    #slow = float(viz.get("slowFactor", 20.0))

    fig, ax = plt.subplots(figsize=(10, 4), dpi=120)
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("white")

    n = player.viz_display_n
    #t = (np.arange(n) / player.sr) * slow  # displayed seconds
    t = np.linspace(0.0, player.viz_window_sec, n, dtype=np.float64) # displayed seconds

    (lineL,) = ax.plot(t, np.zeros(n, dtype=np.float64), linewidth=1, label="Left ear")
    (lineR,) = ax.plot(t, np.zeros(n, dtype=np.float64), linewidth=1, alpha=0.75, label="Right ear")
    lineL._t = t
    lineR._t = t

    ax.set_xlim(0.0, player.viz_window_sec)
    ax.set_ylim(-player.amp * 1.1, player.amp * 1.1)
    ax.set_xlabel("Time (display seconds)", color="white")
    ax.set_ylabel("Amplitude", color="white")
    #ax.set_title("Waveform (visual slowed)", color="white")

    cmap = plt.get_cmap("viridis")
    lineL.set_color(cmap(0.15))
    lineR.set_color(cmap(0.75))

    # Show binaural beat overlays
    (lineBeat,) = ax.plot(t, np.zeros(n, dtype=np.float64),
                      linewidth=1, alpha=0.9, label="Binaural beat (offset)")

    (lineEnvTop,) = ax.plot(t, np.zeros(n, dtype=np.float64),
                            linewidth=1, alpha=0.9, label="Binaural beat (envelope)")
    
    (lineEnvBot,) = ax.plot(t, np.zeros(n, dtype=np.float64),
                            linewidth=1, alpha=0.9)
    
    lineBeat.set_color(cmap(0.45))
    lineEnvTop.set_color(cmap(0.45))
    lineEnvBot.set_color(cmap(0.45))
    
    lineBeat.set_visible(False)
    lineEnvTop.set_visible(False)
    lineEnvBot.set_visible(False)

    leg = ax.legend(loc="upper right", frameon=False)
    for txt in leg.get_texts():
        txt.set_color("white")

    plt.ion()        # interactive mode
    fig.show()       # non-blocking show

    # Activate key stroke controls if a plot is called
    def on_key(event):
        key = event.key  # matplotlib gives a string like 'e', '1', 'space', etc.
    
        # Normalize space
        if key == "space":
            key = " "
        # Quit
        if key in ("q", "Q"):
            player.request_stop()
            ui["quit"] = True
            return
        # Presets
        elif key.isdigit():
            idx = int(key) - 1
            if 0 <= idx < len(PRESET_KEYS):
                preset_name = PRESET_KEYS[idx]
                preset = PRESETS[preset_name]
                apply_preset_to_player(player, preset)
                print(f"\nPreset {idx+1}: {preset_name}")
            return
        # Toggle beat lineform
        elif key in ("b", "B"):
            ui["beatVizMode"] = {"off": "wave", "wave": "env", "env": "off"}[ui["beatVizMode"]]
            apply_beat_viz_mode(ui, lineBeat, lineEnvTop, lineEnvBot)
            return
        # Toggle ears
        elif key == " ":
            player.toggle_ear()
            return
        # Show controls/help
        elif key in ("h", "H"):
            print_help()
            return
        # Play noise background
        elif key in ("n", "N"):
            ui["noiseMode"] = {"none": "white", "white": "pink", "pink": "brown", "brown": "none"}[ui["noiseMode"]]
            print(f"\nNoise: {ui['noiseMode']}")
            return
        # Carrier fine
        elif key in ("e", "E"):
            player.set_carrier(player.carrier.target + 1.0)    
        elif key in ("c", "C"):
            player.set_carrier(player.carrier.target - 1.0)    
        # Carrier coarse
        elif key in ("r", "R"):
            player.set_carrier(player.carrier.target + 10.0)    
        elif key in ("v", "V"):
            player.set_carrier(player.carrier.target - 10.0)    
        # Offset fine
        elif key in ("i", "I"):
            player.set_offset(player.offset.target + 0.1)    
        elif key in (",", "<"):
            player.set_offset(player.offset.target - 0.1)    
        # Offset coarse
        elif key in ("u", "U"):
            player.set_offset(player.offset.target + 1.0)    
        elif key in ("m", "M"):
            player.set_offset(player.offset.target - 1.0)    
        # Clamp targets (same as terminal loop)
        player.set_carrier(float(np.clip(player.carrier.target, 10.0, 1200.0)))
        player.set_offset(float(np.clip(player.offset.target, 0.5, 40.0)))
    fig.canvas.mpl_connect("key_press_event", on_key)

    def on_close(event):
        player.request_stop()
        ui["quit"] = True
    fig.canvas.mpl_connect("close_event", on_close)

    # Generate figure
    return fig, ax, lineL, lineR, lineBeat, lineEnvTop, lineEnvBot


def update_waveform_viz(player: BinauralPlayer, lineL, lineR, lineBeat, lineEnvTop, lineEnvBot):
    viz = player.config.get("viz", {}) or {}
    slow = float(viz.get("slowFactor", 1.0))
    slow = max(1e-6, slow)

    # Display time axis
    t = lineL._t  # seconds
    dt = float(t[1] - t[0]) if len(t) > 1 else (player.viz_window_sec / max(1, len(t)))

    # Current audio params (use targets or currents; current looks smoother)
    carrier = float(player.carrier.current)
    offset = float(player.offset.current)

    # Visual frequencies (slowed)
    carrier_v = carrier / slow
    offset_v = offset / slow

    if player.carrier_in_left:
        fL = carrier_v
        fR = carrier_v + offset_v
    else:
        fL = carrier_v + offset_v
        fR = carrier_v

    if lineBeat is not None and lineBeat.get_visible():
        viz = player.config.get("viz", {}) or {}
        slow = float(viz.get("slowFactor", 1.0))
        slow = max(1e-6, slow)
    
        t = lineL._t
        dt = float(t[1] - t[0]) if len(t) > 1 else 0.0
    
        # Beat frequency is the offset (difference), slowed for display
        beat_v = float(player.offset.current) / slow
    
        dphiB = 2.0 * np.pi * beat_v * dt
        phaseB = getattr(player, "viz_phase_b", 0.0) + dphiB * np.arange(len(t), dtype=np.float64)
        player.viz_phase_b = float((phaseB[-1] + dphiB) % (2.0 * np.pi))
    
        # Make it visually distinct: use smaller amplitude so it doesn't dominate
        yB = np.sin(phaseB)
        lineBeat.set_ydata(yB)

    # Phase increments (viz sample rate is "1/dt" based on plotted points)
    dphiL = 2.0 * np.pi * fL * dt
    dphiR = 2.0 * np.pi * fR * dt

    # Build phase arrays with continuity
    n = len(t)
    phaseL = player.viz_phase_l + dphiL * np.arange(n, dtype=np.float64)
    phaseR = player.viz_phase_r + dphiR * np.arange(n, dtype=np.float64)

    # Update stored phases
    player.viz_phase_l = float((phaseL[-1] + dphiL) % (2.0 * np.pi))
    player.viz_phase_r = float((phaseR[-1] + dphiR) % (2.0 * np.pi))

    # Plot at a visually pleasant amplitude (use player.amp so it matches the scale)
    yL = player.amp * np.sin(phaseL)
    yR = player.amp * np.sin(phaseR)

    lineL.set_ydata(yL)
    lineR.set_ydata(yR)

    # Beat overlays (offset frequency), slowed for display
    if (lineBeat is not None) and (lineBeat.get_visible() or lineEnvTop.get_visible()):
        viz = player.config.get("viz", {}) or {}
        slow = float(viz.get("slowFactor", 1.0))
        slow = max(1e-6, slow)
    
        t = lineL._t
        dt = float(t[1] - t[0]) if len(t) > 1 else 0.0
    
        beat_v = float(player.offset.current) / slow  # visual beat freq
        dphiB = 2.0 * np.pi * beat_v * dt
    
        # persistent phase for smoothness
        if not hasattr(player, "viz_phase_b"):
            player.viz_phase_b = 0.0
        phaseB = player.viz_phase_b + dphiB * np.arange(len(t), dtype=np.float64)
        player.viz_phase_b = float((phaseB[-1] + dphiB) % (2.0 * np.pi))
    
        # Beat sine reference
        if lineBeat.get_visible():
            yB = player.amp * np.sin(phaseB)
            lineBeat.set_ydata(yB)
    
        # Envelope lines (upper/lower), using cos so it's in [0,1]
        if lineEnvTop.get_visible():
            env = 0.5 * (1.0 + np.cos(phaseB))      # 0..1
            yEnv = 0.95 * player.amp * env          # scale for visibility
            lineEnvTop.set_ydata(+yEnv)
            lineEnvBot.set_ydata(-yEnv)


#Initiate live spectrogram visualization
_SPEC_N_FRAMES = 100  # number of scrolling time columns
_SPEC_FFT_N = 100000  # FFT size per frame — matches static nperseg concept, capped for live performance

def init_spectrogram_viz(player: BinauralPlayer, ui: dict):
    import matplotlib.pyplot as plt

    min_hz = 10
    max_hz = 1200

    # Compute frequency bins exactly as plot_spectrogram does, just for our fixed fft size
    f = np.fft.rfftfreq(_SPEC_FFT_N, d=1.0 / player.sr)

    # Limit frequency range — identical mask logic to plot_spectrogram
    mask = (f >= min_hz) & (f <= max_hz)
    f = f[mask]

    # Pre-fill history with a quiet but valid dB floor (not -inf, not 0)
    eps = 1e-12
    floor_db = float(20 * np.log10(eps))   # same eps as plot_spectrogram → ≈ -240 dB
    n_freq = len(f)

    Sxx_L = np.full((n_freq, _SPEC_N_FRAMES), floor_db, dtype=np.float64)
    Sxx_R = np.full((n_freq, _SPEC_N_FRAMES), floor_db, dtype=np.float64)

    # Frame indices as the time axis (analogous to t in plot_spectrogram)
    t_frames = np.arange(_SPEC_N_FRAMES)

    fig, ax = plt.subplots(figsize=(4, 2.5), dpi=200)
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")
    for spine in ax.spines.values():
        spine.set_color("white")
    ax.tick_params(colors="white", which="both")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.grid(False)

    # Plot left channel — identical pcolormesh call to plot_spectrogram
    imL = ax.pcolormesh(
        t_frames, f, Sxx_L,
        shading="auto",
        cmap="viridis",
        vmin=-150, vmax=0,
        alpha=0.50
    )

    # Plot right channel slightly more transparent — identical to plot_spectrogram
    imR = ax.pcolormesh(
        t_frames, f, Sxx_R,
        shading="auto",
        cmap="viridis",
        vmin=-150, vmax=10,
        alpha=0.40
    )

    ax.set_yscale("log")
    ax.set_ylim(min_hz, max_hz)
    ax.set_xlabel("Time (frames)", color="white")
    ax.set_ylabel("Frequency (Hz)", color="white")

    yticks = [10, 20, 50, 100, 200, 500, 1000]
    ax.set_yticks(yticks)
    ax.set_yticklabels([str(y) for y in yticks])

    cbar = fig.colorbar(imL, ax=ax)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="white")
    cbar.outline.set_edgecolor("white")

    fig.tight_layout()
    plt.ion()
    fig.show()

    # Stash everything update needs
    imL._Sxx_L = Sxx_L
    imR._Sxx_R = Sxx_R
    imL._mask = mask
    imL._floor_db = floor_db

    # Key and close bindings
    def on_key(event):
        key = event.key
        if key == "space":
            key = " "
        if key in ("q", "Q"):
            player.request_stop()
            ui["quit"] = True
            return
        elif key.isdigit():
            idx = int(key) - 1
            if 0 <= idx < len(PRESET_KEYS):
                apply_preset_to_player(player, PRESETS[PRESET_KEYS[idx]])
                print(f"\nPreset {idx+1}: {PRESET_KEYS[idx]}")
            return
        elif key == " ":
            player.toggle_ear()
            return
        elif key in ("h", "H"):
            print_help()
            return
        elif key in ("n", "N"):
            ui["noiseMode"] = {"none": "white", "white": "pink", "pink": "brown", "brown": "none"}[ui["noiseMode"]]
            print(f"\nNoise: {ui['noiseMode']}")
            return
        elif key in ("e", "E"):
            player.set_carrier(player.carrier.target + 1.0)
        elif key in ("c", "C"):
            player.set_carrier(player.carrier.target - 1.0)
        elif key in ("r", "R"):
            player.set_carrier(player.carrier.target + 10.0)
        elif key in ("v", "V"):
            player.set_carrier(player.carrier.target - 10.0)
        elif key in ("i", "I"):
            player.set_offset(player.offset.target + 0.1)
        elif key in (",", "<"):
            player.set_offset(player.offset.target - 0.1)
        elif key in ("u", "U"):
            player.set_offset(player.offset.target + 1.0)
        elif key in ("m", "M"):
            player.set_offset(player.offset.target - 1.0)
        player.set_carrier(float(np.clip(player.carrier.target, 10.0, 1200.0)))
        player.set_offset(float(np.clip(player.offset.target, 0.5, 40.0)))

    fig.canvas.mpl_connect("key_press_event", on_key)

    def on_close(event):
        player.request_stop()
        ui["quit"] = True
    fig.canvas.mpl_connect("close_event", on_close)

    return fig, ax, imL, imR, f


def update_spectrogram_viz(player: BinauralPlayer, imL, imR):
    # Pull ring buffer
    buf = player.get_viz_buffer()           # shape (viz_real_n, 2)

    # Take the most recent _SPEC_FFT_N samples
    seg = buf[-_SPEC_FFT_N:] if buf.shape[0] >= _SPEC_FFT_N else buf

    # Zero-pad if buffer hasn't filled yet
    if seg.shape[0] < _SPEC_FFT_N:
        pad = np.zeros((_SPEC_FFT_N - seg.shape[0], 2), dtype=np.float32)
        seg = np.vstack([pad, seg])

    # Hann window — same as plot_spectrogram's window="hann"
    w = np.hanning(_SPEC_FFT_N)

    left  = seg[:, 0].astype(np.float64) * w
    right = seg[:, 1].astype(np.float64) * w

    # Magnitude spectrum
    L = np.abs(np.fft.rfft(left))
    R = np.abs(np.fft.rfft(right))

    # Convert to dB — identical to plot_spectrogram
    eps = 1e-12
    L_db = 20 * np.log10(L + eps)
    R_db = 20 * np.log10(R + eps)

    # Apply frequency mask — identical to plot_spectrogram
    mask = imL._mask
    L_db = L_db[mask]
    R_db = R_db[mask]

    # Scroll history left, append new column on the right
    Sxx_L = imL._Sxx_L
    Sxx_R = imR._Sxx_R

    Sxx_L[:, :-1] = Sxx_L[:, 1:]
    Sxx_L[:, -1]  = L_db
    Sxx_R[:, :-1] = Sxx_R[:, 1:]
    Sxx_R[:, -1]  = R_db

    imL.set_array(Sxx_L.ravel())
    imR.set_array(Sxx_R.ravel())


# ---------------------------------------------------------------------------
# Simulated spectrogram viz
# ---------------------------------------------------------------------------
# Gaussian bloom width in Hz (linear space, before log transform)
_SIM_SIGMA_HZ = 0.3

def init_simulated_viz(player: BinauralPlayer, ui: dict):
    import matplotlib.pyplot as plt

    min_hz = 10
    max_hz = 1200

    # Build frequency axis — same mask logic as plot_spectrogram and init_spectrogram_viz
    f = np.fft.rfftfreq(_SPEC_FFT_N, d=1.0 / player.sr)
    mask = (f >= min_hz) & (f <= max_hz+500)
    f = f[mask]
    n_freq = len(f)

    eps = 1e-12
    floor_db = float(20 * np.log10(eps))

    Sxx_L = np.full((n_freq, _SPEC_N_FRAMES), floor_db, dtype=np.float64)
    Sxx_R = np.full((n_freq, _SPEC_N_FRAMES), floor_db, dtype=np.float64)

    t_frames = np.arange(_SPEC_N_FRAMES)

    fig, ax = plt.subplots(figsize=(4, 2.5), dpi=200)
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")
    for spine in ax.spines.values():
        spine.set_color("white")
    ax.tick_params(colors="white", which="both")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.grid(False)

    imL = ax.pcolormesh(
        t_frames, f, Sxx_L,
        shading="auto",
        cmap="viridis",
        vmin=-240, vmax=0,
        alpha=0.75
    )

    imR = ax.pcolormesh(
        t_frames, f, Sxx_R,
        shading="auto",
        cmap="viridis",
        vmin=-240, vmax=0,
        alpha=0.45
    )

    ax.set_yscale("log")
    ax.set_ylim(min_hz, max_hz + 200)
    ax.set_xlabel("Time (frames)", color="white")
    ax.set_ylabel("Frequency (Hz)", color="white")

    yticks = [10, 20, 50, 100, 200, 500, 1000]
    ax.set_yticks(yticks)
    ax.set_yticklabels([str(y) for y in yticks])

    cbar = fig.colorbar(imL, ax=ax)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="white")
    cbar.outline.set_edgecolor("white")

    fig.tight_layout()
    plt.ion()
    fig.show()

    # Stash state for update
    imL._Sxx_L = Sxx_L
    imR._Sxx_R = Sxx_R
    imL._f = f          # frequency bin array needed for Gaussian placement

    def on_key(event):
        key = event.key
        if key == "space":
            key = " "
        if key in ("q", "Q"):
            player.request_stop()
            ui["quit"] = True
            return
        elif key.isdigit():
            idx = int(key) - 1
            if 0 <= idx < len(PRESET_KEYS):
                apply_preset_to_player(player, PRESETS[PRESET_KEYS[idx]])
                print(f"\nPreset {idx+1}: {PRESET_KEYS[idx]}")
            return
        elif key == " ":
            player.toggle_ear()
            return
        elif key in ("h", "H"):
            print_help()
            return
        elif key in ("n", "N"):
            ui["noiseMode"] = {"none": "white", "white": "pink", "pink": "brown", "brown": "none"}[ui["noiseMode"]]
            print(f"\nNoise: {ui['noiseMode']}")
            return
        elif key in ("e", "E"):
            player.set_carrier(player.carrier.target + 1.0)
        elif key in ("c", "C"):
            player.set_carrier(player.carrier.target - 1.0)
        elif key in ("r", "R"):
            player.set_carrier(player.carrier.target + 10.0)
        elif key in ("v", "V"):
            player.set_carrier(player.carrier.target - 10.0)
        elif key in ("i", "I"):
            player.set_offset(player.offset.target + 0.1)
        elif key in (",", "<"):
            player.set_offset(player.offset.target - 0.1)
        elif key in ("u", "U"):
            player.set_offset(player.offset.target + 1.0)
        elif key in ("m", "M"):
            player.set_offset(player.offset.target - 1.0)
        player.set_carrier(float(np.clip(player.carrier.target, 10.0, 1200.0)))
        player.set_offset(float(np.clip(player.offset.target, 0.5, 40.0)))

    fig.canvas.mpl_connect("key_press_event", on_key)

    def on_close(event):
        player.request_stop()
        ui["quit"] = True
    fig.canvas.mpl_connect("close_event", on_close)

    return fig, ax, imL, imR


def update_simulated_viz(player: BinauralPlayer, imL, imR):
    f = imL._f          # frequency bins
    Sxx_L = imL._Sxx_L
    Sxx_R = imR._Sxx_R

    carrier = float(player.carrier.current)
    offset  = float(player.offset.current)

    # Tone frequencies for each ear
    if player.carrier_in_left:
        f_left  = carrier
        f_right = carrier + offset
    else:
        f_left  = carrier + offset
        f_right = carrier

    # Build linear amplitude column — Gaussian bloom in linear space
    # The log transform applied afterward creates the natural asymmetric tail
    eps = 1e-12
    sigma = _SIM_SIGMA_HZ

    col_L = (np.exp(-((f - f_left)  ** 2) / (2 * sigma ** 2)) +
             np.exp(-((f - f_right) ** 2) / (2 * sigma ** 2)))

    col_R = (np.exp(-((f - f_right) ** 2) / (2 * sigma ** 2)) +
             np.exp(-((f - f_left)  ** 2) / (2 * sigma ** 2)))

    # Convert to dB — identical to plot_spectrogram
    L_db = 20 * np.log10(col_L + eps)
    R_db = 20 * np.log10(col_R + eps)

    # Scroll and append
    Sxx_L[:, :-1] = Sxx_L[:, 1:]
    Sxx_L[:, -1]  = L_db
    Sxx_R[:, :-1] = Sxx_R[:, 1:]
    Sxx_R[:, -1]  = R_db

    imL.set_array(Sxx_L.ravel())
    imR.set_array(Sxx_R.ravel())


def main():
    p = argparse.ArgumentParser(description="Interactive binaural beats player (Windows).")
    p.add_argument("--carrier", type=float, default=None, help="Carrier frequency in Hz (10-1200).")
    p.add_argument("--offset", type=float, default=None, help="Offset frequency in Hz (0.5-40).")
    p.add_argument("--carrier-ear", choices=["left", "right"], default=None,
                   help="Which ear gets the carrier frequency.")
    p.add_argument("--sr", type=int, default=48000, help="Sample rate (default 48000).")
    p.add_argument("--peak-dbfs", type=float, default=-3.0, help="Peak level in dBFS (default -3).")
    p.add_argument("--blocksize", type=int, default=1024, help="Audio block size (default 1024).")
    p.add_argument("--param-glide-ms", type=float, default=80.0,
                   help="Cosine micro-glide duration for param changes (ms).")
    p.add_argument("--transport-ramp-ms", type=float, default=30.0,
                   help="Start/stop ramp duration (ms).")
    p.add_argument("--device", type=str, default=None,
                   help="Optional audio output device name/index (sounddevice).")
    #Add presets
    #p.add_argument("--preset", type=str, default="default",
    #           help=f"Preset name. Options: {', '.join(sorted(PRESETS.keys()))}")
    p.add_argument("--preset", type=str, default="default", choices=sorted(PRESETS.keys()),
                   help="Starting preset.")
    #Add visualizations
    #Waveform viz
    p.add_argument("--viz", choices=["none", "waveform", "spectrogram", "spect-sim", "both-real", "both-sim"], default="none",
                   help="Visualization mode.")
    p.add_argument("--viz-window-sec", type=float, default=0.3,
                   help="Real seconds of audio to show in the waveform window.")
    p.add_argument("--viz-slow-factor", type=float, default=50.0,
                   help="Display time stretch factor for visualization only.")
    p.add_argument("--viz-fps", type=float, default=30.0,
                   help="Waveform refresh rate (frames per second).")
    p.add_argument("--viz-beat", action="store_true",
               help="Show beat reference line (difference frequency) in waveform visualization.")


    args = p.parse_args()

    carrier_in_left = (args.carrier_ear == "left")

    config = {
        "sampleRate": int(args.sr),
        "carrierHz": 220.0,
        "offsetHz": 7.0,
        "carrierInLeft": True,
        "peakDbfs": float(args.peak_dbfs),

        # smoothness knobs
        "paramGlideMs": float(args.param_glide_ms),
        "transportRampMs": float(args.transport_ramp_ms),

        # placeholders for future
        "glide": {},  # placeholder for future, in case I decide to modify the glide function on the fly.
        "viz": {
            "mode": args.viz,
            "windowSec": float(args.viz_window_sec),
            "slowFactor": float(args.viz_slow_factor),
            "fps": float(args.viz_fps),
            "showBeat": bool(args.viz_beat),
        },
    }

    # Apply preset defaults (then CLI overrides below can still win)
    preset = PRESETS.get(args.preset)
    if preset is None:
        raise ValueError(f"Unknown preset '{args.preset}'. Options: {', '.join(sorted(PRESETS.keys()))}")
    
    config.update(preset)

    if args.carrier is not None:
        config["carrierHz"] = float(args.carrier)    
    if args.offset is not None:
        config["offsetHz"] = float(args.offset)
    if args.carrier_ear is not None:
        config["carrierInLeft"] = (args.carrier_ear == "left")


    # Basic validation
    if not (10.0 <= config["carrierHz"] <= 1200.0):
        raise ValueError("carrier must be 10-1200 Hz")
    if not (0.5 <= config["offsetHz"] <= 40.0):
        raise ValueError("offset must be 0.5-40 Hz")

    # Windows single-key input
    try:
        import msvcrt
    except ImportError:
        print("This interactive single-key mode uses msvcrt and is intended for Windows.")
        print("If you want cross-platform input, we can add a fallback mode.")
        sys.exit(1)

    player = BinauralPlayer(config=config, blocksize=args.blocksize)

    device = args.device
    if device is not None:
        # If it's numeric, pass as int, else as string
        try:
            device = int(device)
        except ValueError:
            pass

    print_help()
    print(f"Starting playback defaults: carrier={config['carrierHz']:.2f} Hz, offset={config['offsetHz']:.2f} Hz, "
          f"carrierEar={'left' if config['carrierInLeft'] else 'right'}, sampleRate={config['sampleRate']}")

    try:
        player.start(device=device)
        last_print = time.time()
        #ui = {"quit": False}
        #ui["beatVizMode"] = "off"   # "off" | "wave" | "env"
        ui = {"quit": False, "beatVizMode": "off", "noiseMode": "none"}

        # Start visulaization
        #fig = ax = lineL = lineR = lineBeat = lineEnvTop = lineEnvBot = None
        #viz_enabled = (config.get("viz", {}).get("mode", "none") == "waveform")
        #viz_next = time.time()
        #viz_dt = 1.0 / float(config.get("viz", {}).get("fps", 30.0))
        
        #if viz_enabled:
        #    fig, ax, lineL, lineR, lineBeat, lineEnvTop, lineEnvBot = init_waveform_viz(player, ui)
        
        viz_mode = args.viz
        show_waveform    = viz_mode in ("waveform", "both-real", "both-sim")
        show_spectrogram = viz_mode in ("spectrogram", "both-real")
        show_simulated = viz_mode in ("spect-sim", "both-sim")

        fig_w = ax_w = lineL = lineR = lineBeat = lineEnvTop = lineEnvBot = None
        fig_s = ax_s = img_L = img_R = freq_bins = None
        fig_sim = ax_sim = img_sim_L = img_sim_R = None

        viz_next = time.time()
        viz_dt = 1.0 / float(config.get("viz", {}).get("fps", 30.0))

        if show_waveform:
            fig_w, ax_w, lineL, lineR, lineBeat, lineEnvTop, lineEnvBot = init_waveform_viz(player, ui)
        if show_spectrogram:
            fig_s, ax_s, img_L, img_R, freq_bins = init_spectrogram_viz(player, ui)
        #fig_sim = ax_sim = img_sim_L = img_sim_R = None
        if show_simulated:
            fig_sim, ax_sim, img_sim_L, img_sim_R = init_simulated_viz(player, ui)

        
        # Start keystroke control loop
        while True:
            if ui["quit"]:
                break
            # Non-blocking key check
            if msvcrt.kbhit():
                ch = msvcrt.getwch()

                # Normalize
                if isinstance(ch, str):
                    key = ch
                else:
                    key = str(ch)

                if key in ("q", "Q"):
                    player.request_stop()
                    break

                elif key in ("b", "B") and viz_enabled:
                    # cycle: off -> wave -> env -> off
                    ui["beatVizMode"] = {"off": "wave", "wave": "env", "env": "off"}[ui["beatVizMode"]]
                    apply_beat_viz_mode(ui, lineBeat, lineEnvTop, lineEnvBot)

                elif key.isdigit():
                    idx = int(key) - 1
                    if 0 <= idx < len(PRESET_KEYS):
                        preset_name = PRESET_KEYS[idx]
                        preset = PRESETS[preset_name]
                        apply_preset_to_player(player, preset)
                        print(f"\nPreset {idx+1}: {preset_name}")

                elif key == " ":
                    player.toggle_ear()

                elif key in ("h", "H"):
                    print_help()

                elif key in ("n", "N"):
                    ui["noiseMode"] = {"none": "white", "white": "pink", "pink": "brown", "brown": "none"}[ui["noiseMode"]]
                    print(f"\nNoise: {ui['noiseMode']}")

                elif key in ("e", "E"):
                    player.set_carrier(player.carrier.target + 1.0)

                elif key in ("c", "C"):
                    player.set_carrier(player.carrier.target - 1.0)

                elif key in ("r", "R"):
                    player.set_carrier(player.carrier.target + 10.0)

                elif key in ("v", "V"):
                    player.set_carrier(player.carrier.target - 10.0)

                elif key in ("i", "I"):
                    player.set_offset(player.offset.target + 0.1)

                elif key in (",", "<"):
                    player.set_offset(player.offset.target - 0.1)

                elif key in ("u", "U"):
                    player.set_offset(player.offset.target + 1.0)

                elif key in ("m", "M"):
                    player.set_offset(player.offset.target - 1.0)

                # Clamp targets (so you don't wander into nonsense)
                player.set_carrier(float(np.clip(player.carrier.target, 10.0, 1200.0)))
                player.set_offset(float(np.clip(player.offset.target, 0.5, 40.0)))

            # Periodic status
            player.config["noiseMode"] = ui["noiseMode"]
            now = time.time()
            if now - last_print > 0.5:
                last_print = now
                ear = "left" if player.carrier_in_left else "right"
                sys.stdout.write(
                    f"\rCurrent settings: carrier={player.carrier.current:7.2f} Hz  "
                    f"offset={player.offset.current:6.2f} Hz  "
                    f"carrierEar={ear:5s}   "
                )
                sys.stdout.flush()

            # Visualization update + GUI event pump
            #if viz_enabled and (time.time() >= viz_next):
            #    update_waveform_viz(player, lineL, lineR, lineBeat, lineEnvTop, lineEnvBot)
            #    viz_next = time.time() + viz_dt
            
            # Let matplotlib process window events so it doesn't freeze
            #if viz_enabled and fig is not None:
            #    fig.canvas.draw_idle()
            #    fig.canvas.flush_events()
            if time.time() >= viz_next:
                if show_waveform and fig_w is not None:
                    update_waveform_viz(player, lineL, lineR, lineBeat, lineEnvTop, lineEnvBot)
                    fig_w.canvas.draw_idle()
                    fig_w.canvas.flush_events()
                if show_spectrogram and fig_s is not None:
                    update_spectrogram_viz(player, img_L, img_R)
                    fig_s.canvas.draw_idle()
                    fig_s.canvas.flush_events()
                if show_simulated and fig_sim is not None:
                    update_simulated_viz(player, img_sim_L, img_sim_R)
                    fig_sim.canvas.draw_idle()
                    fig_sim.canvas.flush_events()
                viz_next = time.time() + viz_dt

            time.sleep(0.01)

        # Wait briefly for ramp-down to finish
        time.sleep(max(0.05, config["transportRampMs"] / 1000.0 + 0.05))

    except KeyboardInterrupt:
        # Also ramp down on Ctrl+C
        try:
            player.request_stop()
            time.sleep(max(0.05, config["transportRampMs"] / 1000.0 + 0.05))
        except Exception:
            pass
    finally:
        #Close audio player
        player.close()
        #Close visualization
        #if viz_enabled and fig is not None:
        #    try:
        #        import matplotlib.pyplot as plt
        #        plt.close(fig)
        #    except Exception:
        #        pass
        import matplotlib.pyplot as plt
        for fig in [fig_w, fig_s, fig_sim]:
            if fig is not None:
                try:
                    plt.close(fig)
                except Exception:
                    pass
        print("\nStopped.")

if __name__ == "__main__":
    main()
