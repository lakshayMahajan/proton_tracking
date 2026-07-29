"""Panel-5-style summary figures (velocity, diameter, flow vs time)."""

from __future__ import annotations

import numpy as np


def plot_summary(result, out_path: str) -> None:
    """Render a FloWave-style summary: TAMean trace + beat markers + flow."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    trace = result.trace
    fs = result.fs
    t = np.arange(len(trace.tamean_cm_s)) / fs

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)

    ax = axes[0]
    ax.plot(t, trace.tamean_cm_s, lw=0.8, label="TAMean")
    ax.plot(t, trace.tamax_cm_s, lw=0.5, alpha=0.5, label="TAMAX")
    if result.ecg is not None and len(result.ecg.r_peaks):
        for p in result.ecg.r_peaks:
            ax.axvline(p / fs, color="k", lw=0.4, alpha=0.3)
    ax.set_ylabel("Velocity (cm/s)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(result.name)

    ax = axes[1]
    if result.ecg is not None:
        te = np.arange(len(result.ecg.signal)) / fs
        ax.plot(te, result.ecg.signal, lw=0.6, color="green")
        ax.plot(result.ecg.r_peaks / fs,
                result.ecg.signal[result.ecg.r_peaks], "r.", ms=6)
    ax.set_ylabel("ECG (a.u.)")

    ax = axes[2]
    if result.beat_flows:
        bt = [bf.beat.t_start_s + 0.5 * bf.beat.duration_s for bf in result.beat_flows]
        q = [bf.flow_ml_min for bf in result.beat_flows]
        ax.plot(bt, q, "o-", ms=4)
    ax.set_ylabel("Flow (mL/min)")
    ax.set_xlabel("Time (s)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
