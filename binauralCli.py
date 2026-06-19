import argparse
import soundfile as sf
from binauralCore import generate_binaural_stereo
import os
from binauralViz import plot_waveform, plot_spectrogram


def main():
    # Generate bianaural beats audio
    p = argparse.ArgumentParser(description="Generate binaural beats as a stereo WAV.")
    p.add_argument("--carrier", type=float, required=True, help="Carrier frequency in Hz (10-1200).")
    p.add_argument("--beat", type=float, required=True, help="Beat offset in Hz (0-40).")
    p.add_argument("--minutes", type=float, required=True, help="Duration in minutes.")
    p.add_argument("--carrier-ear", choices=["left", "right"], default="left",
                   help="Which ear gets the carrier frequency.")
    p.add_argument("--sr", type=int, default=48000, help="Sample rate (default 48000).")
    p.add_argument("--fade", type=float, default=1.0, help="Fade in/out seconds (default 1.0).")
    p.add_argument("--out", type=str, default="binaural.wav", help="Output WAV path.")

    # Visualizations
    # Plot toggles
    p.add_argument("--plot-waveform", action="store_true", help="Save waveform PNG.")
    p.add_argument("--plot-spectrogram", action="store_true", help="Save spectrogram PNG.")
    
    # Output directory for plots (defaults to same folder as --out)
    p.add_argument("--plot-dir", type=str, default=None, help="Directory for plot images.")
    
    # Waveform plot controls
    p.add_argument("--wave-seconds", type=float, default=0.3, help="Waveform x-range seconds (default 0.3).")
    p.add_argument("--wave-start", type=float, default=0.0, help="Waveform start time in seconds (default 0).")
    
    # Spectrogram plot controls
    p.add_argument("--spec-clip-seconds", type=float, default=30.0,
                   help="How many seconds of audio to use for the spectrogram (default 30).")
    p.add_argument("--spec-min-hz", type=float, default=10.0, help="Min Hz shown (default 10).")
    p.add_argument("--spec-max-hz", type=float, default=1200.0, help="Max Hz shown (default 1200).")
    p.add_argument("--spec-nperseg", type=int, default=150000,
                   help="STFT window size in samples (default 150000, about 0.5 Hz at 48 kHz).")
    p.add_argument("--spec-noverlap", type=int, default=140000,
                   help="STFT overlap in samples (default 140000). Higher is smoother but slower.")

    # Glide controls (optional)
    p.add_argument("--carrier-end", type=float, default=None,
                   help="End carrier frequency in Hz for a glide (10-1200). If omitted, no glide.")
    p.add_argument("--glide-start", type=float, default=0.0,
                   help="Glide start time in seconds (default 0).")
    p.add_argument("--glide-duration", type=float, default=None,
                   help="Glide duration in seconds. If omitted, glides until end of track.")


    args = p.parse_args()

    carrier_in_left = (args.carrier_ear == "left")
    duration_sec = args.minutes * 60.0

    audio = generate_binaural_stereo(
        carrier_hz=args.carrier,
        beat_hz=args.beat,
        duration_sec=duration_sec,
        sample_rate=args.sr,
        carrier_in_left=carrier_in_left,
        peak_dbfs=-3.0,
        fade_sec=args.fade,
        carrier_end_hz=args.carrier_end,
        glide_start_sec=args.glide_start,
        glide_duration_sec=args.glide_duration
    )

    # 24-bit PCM WAV
    sf.write(args.out, audio, args.sr, subtype="PCM_24")
    print(f"Wrote {args.out} ({args.sr} Hz, 24-bit, {args.minutes} min)")

    # Plots
    if args.plot_dir is None:
        plot_dir = os.path.dirname(os.path.abspath(args.out)) or "."
    else:
        plot_dir = args.plot_dir
    os.makedirs(plot_dir, exist_ok=True)

    base = os.path.splitext(os.path.basename(args.out))[0]
    waveform_path = os.path.join(plot_dir, f"{base}_waveform.png")
    spectrogram_path = os.path.join(plot_dir, f"{base}_spectrogram.png")

    if args.plot_waveform:
        plot_waveform(
            audio,
            sample_rate=args.sr,
            seconds=args.wave_seconds,
            start_sec=args.wave_start,
            beat_hz=args.beat,
            out_png=waveform_path
        )
        print(f"Wrote {waveform_path}")

    if args.plot_spectrogram:
        # Use a shorter clip for speed and prettier plots
        clip_samples = int(args.spec_clip_seconds * args.sr)
        clip = audio[:clip_samples] if clip_samples < audio.shape[0] else audio

        plot_spectrogram(
            clip,
            sample_rate=args.sr,
            nperseg=args.spec_nperseg,
            noverlap=args.spec_noverlap,
            max_hz=args.spec_max_hz,
            out_png=spectrogram_path
        )
        print(f"Wrote {spectrogram_path}")

if __name__ == "__main__":
    main()
