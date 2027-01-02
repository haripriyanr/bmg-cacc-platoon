"""Metrics for the base-paper replica. Definitions are ours (the paper does not state its exact ones)."""

import numpy as np

from paper_replication import params as P


def windows():
    """(amplitude, onset, end, window_end) for each disturbance. window_end is the next onset or T_END."""
    out = []
    onsets = [d[1] for d in P.DISTURBANCES] + [P.T_END]
    for k, (amp, t_on, t_off) in enumerate(P.DISTURBANCES):
        out.append((amp, t_on, t_off, onsets[k + 1]))
    return out


def peak_error(t, err, t_on, t_off):
    """Largest |spacing error| while the disturbance is applied (m)."""
    m = (t >= t_on) & (t <= t_off)
    return float(np.max(np.abs(err[m])))


def decay_time(t, err, amp, t_off, t_end, band=P.SETTLE_BAND):
    """Seconds after the disturbance ends until |err| stays inside band * amp for the rest of the window."""
    m = (t >= t_off) & (t < t_end)
    tt, ee = t[m], np.abs(err[m])
    outside = np.where(ee > band * amp)[0]
    return 0.0 if outside.size == 0 else float(tt[outside[-1]] - t_off)


def rise_time(t, err, amp, t_on, t_end):
    """10 % to 90 % rise time of the spacing error during the disturbance plateau (first crossings)."""
    m = (t >= t_on) & (t < t_end)
    tt, ee = t[m], err[m]
    try:
        t10 = tt[np.where(ee >= 0.1 * amp)[0][0]]
        t90 = tt[np.where(ee >= 0.9 * amp)[0][0]]
        return float(t90 - t10)
    except IndexError:
        return float('nan')


def overshoot_pct(t, err, amp, t_on, t_end):
    """Peak spacing error above the disturbance amplitude, in percent (0 if it never exceeds it)."""
    m = (t >= t_on) & (t < t_end)
    peak = np.max(err[m])
    return max(0.0, 100.0 * (peak / amp - 1.0))
