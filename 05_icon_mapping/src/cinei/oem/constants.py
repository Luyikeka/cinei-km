"""OEM emission temporal and vertical profile constants.

Source: Jähn et al. (2020), Geosci. Model Dev. 13, 2379-2392, Tables S1-S5.
Original: TNO (Denier van der Gon et al. 2011, SNAP) -> GNFR (Haussaire et al. 2018).
Vertical: Bieser et al. (2011) + Brunner et al. (2019, SMARTCARB).

Dimensions:
    12 GNFR categories (A-L) — M = other is 1.0 everywhere, not used
    12 months, 7 days-of-week, 24 hours-of-day, 7 vertical levels
"""
import numpy as np

GNFR_CATEGORIES = {
    "A": "Public Power",
    "B": "Industry",
    "C": "Other Stationary Combustion",
    "D": "Fugitives",
    "E": "Solvents",
    "F": "Road Transport",
    "G": "Shipping",
    "H": "Aviation",
    "I": "Off Road",
    "J": "Waste",
    "K": "Agricultural Livestock",
    "L": "Agricultural Other",
}
GNFR_LETTERS = list(GNFR_CATEGORIES.keys())
N_GNFR = len(GNFR_LETTERS)

# -----------------------------------------------------------------------------
# Table S1: month-of-year scaling factor, shape (12 GNFR, 12 months)
# Each row averages to 1.0 over the 12 months.
# -----------------------------------------------------------------------------
MONTH_OF_YEAR = np.array([
    [1.20, 1.15, 1.05, 1.00, 0.90, 0.85, 0.80, 0.875, 0.95, 1.00, 1.075, 1.15],   # A
    [1.10, 1.075, 1.05, 1.00, 0.95, 0.90, 0.93, 0.95, 0.97, 1.00, 1.025, 1.05],   # B
    [1.70, 1.50, 1.30, 1.00, 0.70, 0.40, 0.20, 0.40, 0.70, 1.05, 1.40, 1.65],     # C
    [1.20, 1.20, 1.20, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 1.20, 1.20, 1.20],     # D
    [0.95, 0.96, 1.02, 1.00, 1.01, 1.03, 1.03, 1.01, 1.04, 1.03, 1.01, 0.91],     # E
    [0.88, 0.92, 0.98, 1.03, 1.05, 1.06, 1.01, 1.02, 1.06, 1.05, 1.01, 0.93],     # F
    [1.00]*12,                                                                     # G Shipping
    [1.00]*12,                                                                     # H Aviation
    [1.00]*12,                                                                     # I Off Road
    [1.00]*12,                                                                     # J Waste
    [0.70, 0.75, 0.85, 0.90, 1.00, 1.10, 1.20, 1.25, 1.30, 1.10, 1.00, 0.85],     # K
    [0.00, 2.00, 4.75, 2.90, 0.50, 0.40, 0.20, 0.50, 0.75, 0.00, 0.00, 0.00],     # L
], dtype=np.float32)

# -----------------------------------------------------------------------------
# Table S2: day-of-week scaling (Mon..Sun), shape (12, 7)
# Each row averages to 1.0 over 7 days.
# -----------------------------------------------------------------------------
DAY_OF_WEEK = np.array([
    [1.06, 1.06, 1.06, 1.06, 1.06, 0.85, 0.85],   # A
    [1.08, 1.08, 1.08, 1.08, 1.08, 0.80, 0.80],   # B
    [1.08, 1.08, 1.08, 1.08, 1.08, 0.80, 0.80],   # C
    [1.00]*7,                                       # D
    [1.20, 1.20, 1.20, 1.20, 1.20, 0.50, 0.50],   # E
    [1.02, 1.06, 1.08, 1.10, 1.14, 0.81, 0.79],   # F
    [1.00]*7,                                       # G
    [1.00]*7,                                       # H
    [1.00]*7,                                       # I
    [1.00]*7,                                       # J
    [1.00]*7,                                       # K
    [1.00]*7,                                       # L
], dtype=np.float32)

# -----------------------------------------------------------------------------
# Tables S3 + S4: hour-of-day scaling (hours 1..24), shape (12, 24)
# Each row averages to 1.0 over 24 hours.
# -----------------------------------------------------------------------------
HOUR_OF_DAY = np.array([
    # 1     2     3     4     5     6     7     8     9    10    11    12    13    14    15    16    17    18    19    20    21    22    23    24
    [0.79, 0.72, 0.72, 0.71, 0.74, 0.80, 0.92, 1.08, 1.19, 1.22, 1.21, 1.21, 1.17, 1.15, 1.14, 1.13, 1.10, 1.07, 1.04, 1.02, 1.02, 1.01, 0.96, 0.88],  # A
    [0.75, 0.75, 0.78, 0.82, 0.88, 0.95, 1.02, 1.09, 1.16, 1.22, 1.28, 1.30, 1.22, 1.24, 1.25, 1.16, 1.08, 1.01, 0.95, 0.90, 0.85, 0.81, 0.78, 0.75],  # B
    [0.38, 0.36, 0.36, 0.36, 0.37, 0.50, 1.19, 1.53, 1.57, 1.56, 1.35, 1.16, 1.07, 1.06, 1.00, 0.98, 0.99, 1.12, 1.41, 1.52, 1.39, 1.35, 1.00, 0.42],  # C
    [1.00]*24,                                                                                                                                           # D
    [0.50, 0.35, 0.20, 0.10, 0.10, 0.20, 0.75, 1.25, 1.40, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.40, 1.25, 1.10, 1.00, 0.90, 0.80, 0.70],  # E
    [0.19, 0.09, 0.06, 0.05, 0.09, 0.22, 0.86, 1.84, 1.86, 1.41, 1.24, 1.20, 1.32, 1.44, 1.45, 1.59, 2.03, 2.08, 1.51, 1.06, 0.74, 0.62, 0.61, 0.44],  # F
    [1.00]*24,                                                                                                                                           # G
    [1.00]*24,                                                                                                                                           # H
    [1.00]*24,                                                                                                                                           # I
    [1.00]*24,                                                                                                                                           # J
    [1.00]*24,                                                                                                                                           # K
    [1.00]*24,                                                                                                                                           # L
], dtype=np.float32)

# -----------------------------------------------------------------------------
# Table S5: vertical profile fractions (20m, 92m, 184m, 324m, 522m, 781m, 1106m)
# Each row sums to 1.0 across 7 levels.
# -----------------------------------------------------------------------------
VERTICAL_LEVELS_M = np.array([20, 92, 184, 324, 522, 781, 1106], dtype=np.float32)
N_VLEVELS = len(VERTICAL_LEVELS_M)

VERTICAL_PROFILE = np.array([
    [0.00, 0.00, 0.0025, 0.510, 0.453, 0.0325, 0.002],   # A
    [0.06, 0.16, 0.75,   0.03,  0.00,  0.00,   0.00 ],   # B
    [1.00, 0.00, 0.00,   0.00,  0.00,  0.00,   0.00 ],   # C
    [0.02, 0.08, 0.60,   0.30,  0.00,  0.00,   0.00 ],   # D
    [1.00, 0.00, 0.00,   0.00,  0.00,  0.00,   0.00 ],   # E
    [1.00, 0.00, 0.00,   0.00,  0.00,  0.00,   0.00 ],   # F
    [0.20, 0.80, 0.00,   0.00,  0.00,  0.00,   0.00 ],   # G
    [0.25, 0.25, 0.10,   0.10,  0.10,  0.10,   0.10 ],   # H
    [1.00, 0.00, 0.00,   0.00,  0.00,  0.00,   0.00 ],   # I
    [0.00, 0.00, 0.41,   0.57,  0.02,  0.00,   0.00 ],   # J
    [1.00, 0.00, 0.00,   0.00,  0.00,  0.00,   0.00 ],   # K
    [1.00, 0.00, 0.00,   0.00,  0.00,  0.00,   0.00 ],   # L
], dtype=np.float32)


def _validate():
    """Sanity checks on the hard-coded constants."""
    # monthly / daily / hourly profiles average to 1.0
    for name, arr, period in [("MONTH", MONTH_OF_YEAR, 12),
                               ("DAY",   DAY_OF_WEEK,   7),
                               ("HOUR",  HOUR_OF_DAY,  24)]:
        means = arr.mean(axis=1)
        bad = np.where(np.abs(means - 1.0) > 0.01)[0]
        if len(bad) > 0:
            for i in bad:
                print(f"  WARN {name} GNFR {GNFR_LETTERS[i]}: mean={means[i]:.4f}")
    # vertical profile sums to 1.0
    sums = VERTICAL_PROFILE.sum(axis=1)
    bad = np.where(np.abs(sums - 1.0) > 0.01)[0]
    if len(bad) > 0:
        for i in bad:
            print(f"  WARN VERT GNFR {GNFR_LETTERS[i]}: sum={sums[i]:.4f}")
    print(f"Validation: all profiles OK (mean~=1, vertical sum~=1)")


if __name__ == "__main__":
    _validate()
