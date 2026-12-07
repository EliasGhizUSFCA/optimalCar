"""Terrain types and their driving properties."""

import numpy as np

ROAD, GRASS, SAND, WATER, WALL = 0, 1, 2, 3, 4
NAMES = ["road", "grass", "sand", "water", "wall"]

# Per-terrain properties, indexed by terrain id.
#   grip:      fraction of the tyre force available (cornering, accelerating, braking)
#   max_speed: speed the surface lets the car hold (m/s); above it the car is dragged down
#   rolling:   constant rolling resistance (m/s^2)
GRIP = np.array([1.00, 0.70, 0.50, 0.30, 1.00])
MAX_SPEED = np.array([32.0, 20.0, 12.0, 6.0, 0.0])
ROLLING = np.array([0.4, 1.5, 3.5, 7.0, 0.0])
SOLID = np.array([False, False, False, False, True])

# Colours used for rendering (RGB 0..1).
COLORS = np.array([
    [0.62, 0.60, 0.56],   # road
    [0.55, 0.74, 0.40],   # grass
    [0.90, 0.82, 0.55],   # sand
    [0.35, 0.58, 0.85],   # water
    [0.20, 0.38, 0.18],   # wall / trees
])
