"""Window-start density favoring gripper open/close transitions (VPP2 ``core_score``).

Only which window is drawn within an episode changes; losses, targets and each
episode's total sampling mass are untouched. Events are sustained open/close
commands, not contact or success labels.
"""

import numpy as np


def detect_gripper_core(grippers, min_amplitude=0.10, epsilon=0.002, merge_gap=3, plateau=3, tolerance=0.025):
    """Frames inside open/close transitions bracketed by stable plateaus, unioned over arms.

    ``grippers``: raw (T, n_arms) open fraction in [0, 1].
    """
    grippers = np.asarray(grippers, dtype=np.float64).reshape(len(grippers), -1)
    if grippers.min() < -0.01 or grippers.max() > 1.01:
        raise ValueError("Gripper values must be raw open fraction in [0, 1]")
    core = np.zeros(len(grippers), dtype=bool)
    for g in grippers.T:
        g = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(g, 1, mode="edge"), 3), axis=1)
        delta = np.diff(g)
        groups = []
        for i in np.flatnonzero(np.abs(delta) >= epsilon):
            if groups and np.sign(delta[i]) == groups[-1][2] and i - groups[-1][1] <= merge_gap + 1:
                groups[-1][1] = i
            else:
                groups.append([i, i, np.sign(delta[i])])
        for start, last, _ in groups:
            end = last + 2
            pre, post = g[max(0, start - plateau + 1) : start + 1], g[end - 1 : end - 1 + plateau]
            if (
                abs(g[end - 1] - g[start]) >= min_amplitude
                and len(pre) == len(post) == plateau
                and max(np.ptp(pre), np.ptp(post)) <= tolerance
            ):
                core[start:end] = True
    return core


def window_density(core, starts, horizon, mixture, max_density_ratio):
    """Per-start density relative to uniform, mean 1, within [1 - mixture, max_density_ratio].

    A start's score is its core count over action frames start+1..start+horizon;
    steps padded past the episode end count as non-core.
    """
    cumulative = np.concatenate(([0], np.cumsum(core)))
    starts = np.asarray(starts)
    scores = cumulative[np.minimum(starts + 1 + horizon, len(core))] - cumulative[np.minimum(starts + 1, len(core))]
    if np.ptp(scores) == 0:
        return np.ones(len(starts))
    delta = scores / scores.mean() - 1.0
    return 1.0 + min(mixture, (max_density_ratio - 1.0) / delta.max()) * delta
