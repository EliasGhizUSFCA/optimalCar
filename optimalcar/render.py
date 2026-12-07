"""Draw a map with planned lines and driven trajectories."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from . import terrain as T  # noqa: E402
from .mapgen import Map  # noqa: E402


def draw(m: Map, out_path: str, lines: dict[str, np.ndarray] | None = None,
         trajectory: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
         title: str = "") -> None:
    """lines: label -> (N, 2) polylines; trajectory: (x, y, speed) of the driven run."""
    fig, ax = plt.subplots(figsize=(m.width / 18, m.height / 18 + 0.6), dpi=110)
    ax.imshow(T.COLORS[m.grid], origin="lower", extent=(0, m.width, 0, m.height), interpolation="nearest")
    styles = [("#ffffff", "--"), ("#222222", ":"), ("#7a3fbf", "-.")]
    for (label, pts), (col, ls) in zip((lines or {}).items(), styles):
        ax.plot(pts[:, 0], pts[:, 1], ls, color=col, lw=1.2, label=label)
    if trajectory is not None:
        x, y, v = trajectory
        seg = np.stack([np.stack([x[:-1], y[:-1]], 1), np.stack([x[1:], y[1:]], 1)], 1)
        lc = LineCollection(seg, cmap="inferno", linewidths=2.4)
        lc.set_array(v[:-1])
        ax.add_collection(lc)
        cb = fig.colorbar(lc, ax=ax, fraction=0.025, pad=0.01)
        cb.set_label("speed (m/s)")
    ax.add_patch(plt.Circle(m.goal, m.goal_radius, fill=False, color="red", lw=2))
    ax.plot(*m.start, "o", color="white", mec="black", ms=7)
    ax.set_xlim(0, m.width)
    ax.set_ylim(0, m.height)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if lines:
        ax.legend(loc="upper right", fontsize=7, framealpha=0.8)
    if title:
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
