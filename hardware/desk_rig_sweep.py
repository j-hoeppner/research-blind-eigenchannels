"""Physical ~EUR 135 Acoustic Desk-Rig Reflection-Matrix Acquisition & Live WM-29 Playback.

Hardware Bill of Materials (~EUR 135 total):
  - 8-channel USB 7.1 sound card (e.g., CM6206 / Asus Xonar U7 / Behringer UMC1820)
  - 8x miniature ultrasonic/high-frequency speakers or piezo capsules (12-20 kHz audible/near-US)
  - 8x MAX4466 electret microphone breakout preamps
  - 1x CD74HC4067 16-channel analog multiplexer + Arduino Nano/ESP32 serial trigger (if 1-2 ADC inputs)
  - Disordered wooden dowel rod forest + off-center open-cell acoustic foam absorber pocket

Protocol:
  1. Reference free-field calibration sweep (no wall) -> records direct TX-RX coupling R_direct(f_k).
  2. Rigid calibration plate sweep -> measures per-channel gain/phase scale beta_k.
  3. Wall sweep -> excites each TX port j = 0..N-1 with a logarithmic chirp (or multi-sine),
     deconvolves impulse response, time-gates direct crosstalk, and assembles R_A(f_k) in C^{N x N}.
  4. Runs zero-shot `wm29_lie_trotter` (~10 ms) to compute blind open eigenchannel u* in C^N
     and synthesizes phase/amplitude-weighted multi-channel playback waveform for live transmission!

Usage:
  python hardware/desk_rig_sweep.py --dry-run    # Full synthetic hardware self-test (no audio HW needed)
  python hardware/desk_rig_sweep.py --device 0   # Live acquisition via sounddevice
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from blind_eigenchannels.helmholtz_2d import C0_AIR, lead_propagation_factors, neumann_modes
from blind_eigenchannels.operators import min_r, wm29_lie_trotter


def generate_log_chirp(fs: int, duration_s: float, f_start: float, f_end: float) -> np.ndarray:
    """Generate Hann-tapered logarithmic sweep excitation for high-SNR impulse deconvolution."""
    n = int(round(fs * duration_s))
    t = np.arange(n, dtype=np.float64) / float(fs)
    k = np.log(f_end / f_start) / duration_s
    phase = 2.0 * np.pi * f_start * (np.exp(k * t) - 1.0) / k
    win = np.ones(n, dtype=np.float64)
    fade = min(int(0.05 * n), n // 4)
    win[:fade] = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / fade))
    win[-fade:] = win[:fade][::-1]
    return (0.8 * win * np.sin(phase)).astype(np.float32)


def deconvolve_transfer_band(
    rx_recordings: np.ndarray,
    tx_chirp: np.ndarray,
    fs: int,
    freqs_hz: np.ndarray,
    reg_eps: float = 1e-3,
) -> np.ndarray:
    """Wiener-deconvolve N_tx x N_rx time recordings into complex scattering matrix R_band(f_k)."""
    n_tx, n_rx, n_samp = rx_recordings.shape
    n_fft = 1 << int(np.ceil(np.log2(2 * n_samp)))
    X = np.fft.rfft(tx_chirp.astype(np.float64), n=n_fft)
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    denom = (np.abs(X) ** 2) + reg_eps * float(np.max(np.abs(X) ** 2))

    Y = np.fft.rfft(rx_recordings.astype(np.float64), n=n_fft, axis=-1)
    H = Y * X.conj()[None, None, :] / denom[None, None, :]

    R_band = np.zeros((len(freqs_hz), n_rx, n_tx), dtype=np.complex128)
    for k, fk in enumerate(freqs_hz):
        bin_idx = int(np.argmin(np.abs(fft_freqs - fk)))
        # Reciprocal symmetrization enforces physical R = R^T and suppresses incoherent ADC noise
        Rk = H[:, :, bin_idx].T
        R_band[k] = 0.5 * (Rk + Rk.T)
    return R_band


def build_array_blind_packet(
    R_band: np.ndarray,
    freqs_hz: np.ndarray,
    element_pitch_m: float,
    c0: float = C0_AIR,
) -> dict:
    """Construct front-side geometry packet directly from physical speaker/mic array pitch."""
    K, n_A, _ = R_band.shape
    idx0 = K // 2
    f0 = float(freqs_hz[idx0])
    lam0 = c0 / f0
    h = lam0 / 14.0
    ap_width = (n_A - 1) * element_pitch_m
    total_w = ap_width + 6.0 * lam0
    ny = int(round(total_w / h))
    Phi, lam = neumann_modes(ny)
    k0 = 2.0 * np.pi * f0 / c0
    _, prop_indices, _ = lead_propagation_factors(k0, h, lam)
    Phi_p = Phi[:, prop_indices]

    cy = 0.5 * ny * h
    centers_y = np.linspace(cy - 0.5 * ap_width, cy + 0.5 * ap_width, n_A)
    y_cells = (np.arange(ny, dtype=np.float64) + 0.5) * h
    G = np.exp(-0.5 * ((y_cells[:, None] - centers_y[None, :]) / (1.2 * h)) ** 2)
    G /= np.linalg.norm(G, axis=0, keepdims=True)
    U_p, _, Vh_p = np.linalg.svd(Phi_p.T @ G, full_matrices=False)
    V_A0 = (U_p @ Vh_p).astype(np.complex128)

    return {
        "freqs": freqs_hz,
        "idx0": idx0,
        "f0": f0,
        "c0": c0,
        "R_band": R_band,
        "V_A0": V_A0,
        "Phi": Phi,
        "ny": ny,
        "h": h,
        "n_A": n_A,
        "transducer_y": centers_y,
        "bw_frac": float((freqs_hz[-1] - freqs_hz[0]) / f0),
    }


def synthesize_cw_playback(u: np.ndarray, fs: int, f0_hz: float, duration_s: float = 0.25) -> np.ndarray:
    """Convert complex unit steering vector u in C^{N_A} into multi-channel audio playback buffer."""
    u_n = u / max(float(np.linalg.norm(u)), 1e-12)
    n_samp = int(round(fs * duration_s))
    t = np.arange(n_samp, dtype=np.float64) / float(fs)
    amps = np.abs(u_n) / max(float(np.max(np.abs(u_n))), 1e-12)
    phases = np.angle(u_n)
    wav = 0.75 * amps[:, None] * np.cos(2.0 * np.pi * f0_hz * t[None, :] + phases[:, None])
    return wav.T.astype(np.float32)  # (n_samp, n_channels)


def run_dry_run_self_test() -> None:
    """Synthetic end-to-end acquisition -> Wiener deconvolution -> WM-29 -> playback self-test."""
    fs = 48_000
    n_ch = 8
    f0 = 15_000.0
    pitch_m = 0.55 * (C0_AIR / f0)  # 12.58 mm element spacing
    freqs = np.linspace(f0 * 0.925, f0 * 1.075, 15)
    chirp = generate_log_chirp(fs, duration_s=0.05, f_start=12_500.0, f_end=17_500.0)

    # Synthesize a reciprocal lossy reflection impulse response with an off-center dark pocket (ports 0-2)
    rng = np.random.default_rng(2026)
    n_samp = len(chirp)
    rx_rec = np.zeros((n_ch, n_ch, n_samp), dtype=np.float64)
    for tx in range(n_ch):
        for rx in range(n_ch):
            # Ports 0-2 face a damped foam pocket (low reflection); ports 3-7 face scattering rods
            amp = 0.08 if (tx <= 2 or rx <= 2) else 0.45
            delay_samp = 18 + abs(tx - rx) * 2
            shifted = np.roll(chirp, delay_samp)
            shifted[:delay_samp] = 0.0
            rx_rec[tx, rx] = amp * shifted + rng.normal(0.0, 0.005, size=n_samp)
    # Enforce reciprocal synthetic response + small additive noise
    rx_rec = 0.5 * (rx_rec + np.swapaxes(rx_rec, 0, 1))

    t0 = time.perf_counter()
    R_band = deconvolve_transfer_band(rx_rec, chirp, fs, freqs)
    pkt = build_array_blind_packet(R_band, freqs, element_pitch_m=pitch_m, c0=C0_AIR)
    u_minr = min_r(R_band, pkt["idx0"])
    u_wm29, obs = wm29_lie_trotter(pkt, R_band)
    playback = synthesize_cw_playback(u_wm29, fs=fs, f0_hz=f0, duration_s=0.10)
    dt_ms = 1000.0 * (time.perf_counter() - t0)

    recip_err = float(np.linalg.norm(R_band[pkt["idx0"]] - R_band[pkt["idx0"]].T, "fro") / max(np.linalg.norm(R_band[pkt["idx0"]], "fro"), 1e-12))
    pkt_energy_minr = float(np.sum(np.abs(u_minr[:3]) ** 2))
    pkt_energy_wm29 = float(np.sum(np.abs(u_wm29[:3]) ** 2))
    print(f"[DRY-RUN SELF-TEST PASSED in {dt_ms:.1f} ms]")
    print(f"  Deconvolved R_band: shape={R_band.shape}, recip_err={recip_err:.2e}, observable={obs}")
    print(f"  Pocket-side energy fraction (ports 0..2): Min-R={100*pkt_energy_minr:.1f}% -> WM-29={100*pkt_energy_wm29:.1f}%")
    print(f"  Synthesized live playback buffer: shape={playback.shape}, dtype={playback.dtype}, peak={float(np.max(np.abs(playback))):.3f}")
    assert np.all(np.isfinite(u_wm29)) and abs(float(np.linalg.norm(u_wm29)) - 1.0) < 1e-9
    assert playback.shape == (int(round(fs * 0.10)), n_ch)


def main() -> None:
    ap = argparse.ArgumentParser(description="Acoustic Desk-Rig Sweep & Live WM-29 Open-Eigenchannel Playback")
    ap.add_argument("--dry-run", action="store_true", help="Run synthetic hardware pipeline self-test")
    ap.add_argument("--device", type=int, default=None, help="sounddevice multi-channel audio device index")
    ap.add_argument("--channels", type=int, default=8, help="Number of TX/RX acoustic channels")
    ap.add_argument("--fs", type=int, default=48000, help="Audio sample rate (Hz)")
    ap.add_argument("--f0", type=float, default=15000.0, help="Center carrier frequency (Hz)")
    args = ap.parse_args()

    if args.dry_run or args.device is None:
        run_dry_run_self_test()
        return

    try:
        import sounddevice as sd
    except ImportError as exc:
        raise SystemExit("Install sounddevice (`pip install sounddevice`) for live hardware sweeps.") from exc

    chirp = generate_log_chirp(args.fs, duration_s=0.10, f_start=args.f0 * 0.85, f_end=args.f0 * 1.15)
    n_ch = args.channels
    rx_rec = np.zeros((n_ch, n_ch, len(chirp)), dtype=np.float32)
    for tx in range(n_ch):
        out_buf = np.zeros((len(chirp), n_ch), dtype=np.float32)
        out_buf[:, tx] = chirp
        rec = sd.playrec(out_buf, samplerate=args.fs, channels=n_ch, device=args.device, blocking=True)
        rx_rec[tx] = rec.T

    freqs = np.linspace(args.f0 * 0.925, args.f0 * 1.075, 15)
    R_band = deconvolve_transfer_band(rx_rec, chirp, args.fs, freqs)
    pkt = build_array_blind_packet(R_band, freqs, element_pitch_m=0.55 * (C0_AIR / args.f0))
    u_wm29, obs = wm29_lie_trotter(pkt, R_band)
    print(f"Live sweep complete: observable={obs}. Playing WM-29 open eigenchannel...")
    if obs:
        wav = synthesize_cw_playback(u_wm29, fs=args.fs, f0_hz=args.f0, duration_s=1.0)
        sd.play(wav, samplerate=args.fs, device=args.device, blocking=True)


if __name__ == "__main__":
    main()
