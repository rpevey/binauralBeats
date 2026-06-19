import numpy as np

def db_to_amp(db):
    return 10 ** (db / 20.0)

def make_linear_glide_envelope(
    start_hz: float,
    end_hz: float,
    n_samples: int,
    sample_rate: int,
    glide_start_sec: float = 0.0,
    glide_duration_sec: float | None = None
):
    env = np.full(n_samples, start_hz, dtype=np.float64)

    start_idx = int(round(glide_start_sec * sample_rate))
    start_idx = max(0, min(start_idx, n_samples))

    if glide_duration_sec is None:
        end_idx = n_samples
    else:
        end_idx = start_idx + int(round(glide_duration_sec * sample_rate))
        end_idx = max(start_idx, min(end_idx, n_samples))

    if end_idx == start_idx:
        env[start_idx:] = end_hz
        return env

    # Linear ramp start_hz -> end_hz
    ramp = np.linspace(start_hz, end_hz, end_idx - start_idx, dtype=np.float64)
    env[start_idx:end_idx] = ramp
    env[end_idx:] = end_hz
    return env

def make_fade_envelope(n_samples, sample_rate, fade_sec=1.0):
    # Cosine fade-in/out to avoid clicks
    fade_n = int(round(fade_sec * sample_rate))
    fade_n = max(1, min(fade_n, n_samples // 2))
    env = np.ones(n_samples, dtype=np.float64)

    t = np.linspace(0, np.pi / 2, fade_n, dtype=np.float64)
    fade_in = np.sin(t) ** 2
    fade_out = fade_in[::-1]

    env[:fade_n] *= fade_in
    env[-fade_n:] *= fade_out
    return env

def generate_binaural_stereo(
    carrier_hz: float,
    beat_hz: float,
    duration_sec: float,
    sample_rate: int = 48000,
    carrier_in_left: bool = True,
    peak_dbfs: float = -3.0,
    fade_sec: float = 1.0,
    carrier_end_hz: float | None = None,
    glide_start_sec: float = 0.0,
    glide_duration_sec: float | None = None
):
    # Guardrails you requested
    if not (10.0 <= carrier_hz <= 1200.0):
        raise ValueError("carrier_hz must be 10-1200 Hz")
    if carrier_end_hz is not None and not (10.0 <= carrier_end_hz <= 1200.0):
        raise ValueError("carrier_end_hz must be 10-1200 Hz")
    if not (0 <= beat_hz <= 60.0):
        raise ValueError("beat_hz must be 0-60 Hz")
    if duration_sec <= 0:
        raise ValueError("duration_sec must be > 0")


    n = int(round(duration_sec * sample_rate))
#    t = np.arange(n, dtype=np.float64) / sample_rate

#    amp = db_to_amp(peak_dbfs)  # -3 dBFS peak ~= 0.707
#    env = make_fade_envelope(n, sample_rate, fade_sec=fade_sec)

    # Choose which ear gets the carrier and which gets carrier+beat
#    left_hz = carrier_hz if carrier_in_left else (carrier_hz + beat_hz)
#    right_hz = (carrier_hz + beat_hz) if carrier_in_left else carrier_hz

#    left = amp * env * np.sin(2 * np.pi * left_hz * t)
#    right = amp * env * np.sin(2 * np.pi * right_hz * t)

    amp = db_to_amp(peak_dbfs)
    env = make_fade_envelope(n, sample_rate, fade_sec=fade_sec).astype(np.float64)
    
    # Build carrier envelope (constant if no glide requested)
    if carrier_end_hz is None or carrier_end_hz == carrier_hz:
        carrier_env = np.full(n, carrier_hz, dtype=np.float64)
    else:
        carrier_env = make_linear_glide_envelope(
            start_hz=carrier_hz,
            end_hz=carrier_end_hz,
            n_samples=n,
            sample_rate=sample_rate,
            glide_start_sec=glide_start_sec,
            glide_duration_sec=glide_duration_sec
        )
    
    # Two ear envelopes (keep offset constant for now)
    if carrier_in_left:
        left_env_hz = carrier_env
        right_env_hz = carrier_env + beat_hz
    else:
        left_env_hz = carrier_env + beat_hz
        right_env_hz = carrier_env
    
    # Phase-continuous synthesis via integrating frequency
    # phase[n] = phase[n-1] + 2*pi*freq[n]/sr
    phase_left = 2 * np.pi * np.cumsum(left_env_hz) / sample_rate
    phase_right = 2 * np.pi * np.cumsum(right_env_hz) / sample_rate
    
    left = amp * env * np.sin(phase_left)
    right = amp * env * np.sin(phase_right)

    stereo = np.stack([left, right], axis=1).astype(np.float32)
    return stereo
