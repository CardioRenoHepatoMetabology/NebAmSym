#!/usr/bin/env python3
"""Illustrative CYP2D6 phenoconversion scenario; prints pgfplots coordinates.

Concentrations are total plasma concentrations in the PK states. Unbound
concentrations use the literature protein-binding fraction f_u. The inhibitor
is a dimensionless effective pressure (not a paroxetine concentration); this
is a deliberately reduced model, not an individual prediction.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.integrate import solve_ivp

# Literature/label anchors reported in NebAmSyn.tex.
# Source keys in the manuscript: Lefebvre2007, DailyMedNebivolol, Briciu2014,
# PMID15788540, Bundkirchen2003.
AUC_FOLD_PAROXETINE = 6.1
CU_MAX_EM_NM = 0.075
CU_MAX_PM_NM = 0.74  # PM literature comparison; not used to fit this EM scenario.
FU = 0.02
T_HALF_ENZYME_H = 60.0  # midpoint of the manuscript's 50-70 h range
SELECTIVITY_BETA1 = 40.7

# Nominal scenario assumptions; not fitted patient-specific parameters.
T_HALF_EFFECTIVE_INHIBITOR_H = 21.0
T_HALF_NEBIVOLOL_H = 12.0
KA_H = 0.25
INHIBITOR_ON_DAY = 7.0
INHIBITOR_OFF_DAY = 14.0
END_DAY = 35
ENZYME_FLOOR_ON_INHIBITOR = 0.05
KD_BETA1_NM = 0.10
THETA_BETA2_CRIT = 0.02
D_FRACTION = 0.40  # d:l split is not reported for this anchor; scenario only.
T_HALF_EFFECT_SITE_H = 3.0

TAU_H = 24.0
K_DEG_H = math.log(2.0) / T_HALF_ENZYME_H
K_INACT_H = K_DEG_H * (1.0 / ENZYME_FLOOR_ON_INHIBITOR - 1.0)
K_INHIBITOR_H = math.log(2.0) / T_HALF_EFFECTIVE_INHIBITOR_H
K_EL_BASE_H = math.log(2.0) / T_HALF_NEBIVOLOL_H
K_E0_H = math.log(2.0) / T_HALF_EFFECT_SITE_H
KD_BETA2_NM = SELECTIVITY_BETA1 * KD_BETA1_NM
# Calibrate the CYP-dependent fraction to the cited AUC ratio at E=0.05.
CYP_CLEARANCE_FRACTION = (
    (1.0 - 1.0 / AUC_FOLD_PAROXETINE)
    / (1.0 - ENZYME_FLOOR_ON_INHIBITOR)
)


def steady_state_unit_peak(ka: float, kel: float, tau: float) -> tuple[float, float, float]:
    """Return peak, peak-time, and trough for unit daily oral input."""
    times = np.linspace(0.0, tau, 20001)
    values = ka / (ka - kel) * (
        np.exp(-kel * times) / (1.0 - np.exp(-kel * tau))
        - np.exp(-ka * times) / (1.0 - np.exp(-ka * tau))
    )
    peak_index = int(np.argmax(values))
    trough = ka / (ka - kel) * (
        np.exp(-kel * tau) / (1.0 - np.exp(-kel * tau))
        - np.exp(-ka * tau) / (1.0 - np.exp(-ka * tau))
    )
    return float(values[peak_index]), float(times[peak_index]), float(trough)


PEAK_UNIT, PEAK_TIME_H, TROUGH_UNIT = steady_state_unit_peak(
    KA_H, K_EL_BASE_H, TAU_H
)
# Scale the baseline steady-state *free* peak to the cited EM anchor.
TOTAL_TARGET_PEAK_NM = CU_MAX_EM_NM / FU
DAILY_INPUT_UNIT = TOTAL_TARGET_PEAK_NM / PEAK_UNIT
DOSE_D = D_FRACTION * DAILY_INPUT_UNIT
DOSE_L = (1.0 - D_FRACTION) * DAILY_INPUT_UNIT


def rhs(_time_h: float, state: np.ndarray, inhibitor_held: bool) -> list[float]:
    enzyme, inhibitor, depot_d, depot_l, total_d, total_l, effect_d, effect_l = state
    inhibitor_rate = 0.0 if inhibitor_held else -K_INHIBITOR_H * inhibitor
    enzyme_rate = K_DEG_H * (1.0 - enzyme) - K_INACT_H * inhibitor * enzyme
    # Linear clearance mapping is a scenario assumption, calibrated only to
    # the cited AUC ratio; it is not a mechanistic paroxetine PK/interaction fit.
    relative_clearance = 1.0 - CYP_CLEARANCE_FRACTION * (1.0 - enzyme)
    kel = K_EL_BASE_H * relative_clearance
    return [
        enzyme_rate,
        inhibitor_rate,
        -KA_H * depot_d,
        -KA_H * depot_l,
        KA_H * depot_d - kel * total_d,
        KA_H * depot_l - kel * total_l,
        K_E0_H * (FU * total_d - effect_d),
        K_E0_H * (FU * total_l - effect_l),
    ]


def baseline_state() -> np.ndarray:
    state = np.zeros(8, dtype=float)
    state[0] = 1.0
    for _ in range(40):
        state[2] += DOSE_D
        state[3] += DOSE_L
        sol = solve_ivp(
            lambda time, current: rhs(time, current, False),
            (0.0, TAU_H), state, method="LSODA", rtol=1e-9, atol=1e-12,
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        state = sol.y[:, -1]
    return state


def simulate() -> dict[str, np.ndarray]:
    state = baseline_state()
    rows: list[list[float]] = []
    for day in range(END_DAY + 1):
        if day == int(INHIBITOR_ON_DAY):
            state[1] = 1.0  # normalized effective inhibitor pressure step-on
        state[2] += DOSE_D
        state[3] += DOSE_L
        held = INHIBITOR_ON_DAY <= day < INHIBITOR_OFF_DAY
        sol = solve_ivp(
            lambda time, current: rhs(time, current, held),
            (0.0, TAU_H), state,
            method="LSODA", dense_output=True, rtol=1e-9, atol=1e-12,
        )
        if not sol.success or sol.sol is None:
            raise RuntimeError(sol.message)
        peak = sol.sol(PEAK_TIME_H)
        rows.append([day + PEAK_TIME_H / TAU_H, *peak])
        state = sol.y[:, -1]

    data = np.asarray(rows)
    enzyme, total_d, total_l, effect_d, effect_l = (
        data[:, 1], data[:, 5], data[:, 6], data[:, 7], data[:, 8]
    )
    cu_d, cu_l = FU * total_d, FU * total_l
    cu_effect = effect_d
    theta1 = cu_effect / (KD_BETA1_NM + cu_effect)
    theta2 = cu_effect / (KD_BETA2_NM + cu_effect)
    return {
        "day": data[:, 0], "enzyme": enzyme, "d": cu_d, "l": cu_l,
        "theta1": theta1, "theta2": theta2,
    }


def crossing_window(x: np.ndarray, y: np.ndarray, threshold: float) -> tuple[float, float] | None:
    indices = np.flatnonzero(y >= threshold)
    if not len(indices):
        return None
    first, last = int(indices[0]), int(indices[-1])

    def crossing(left: int, right: int) -> float:
        return float(x[left] + (threshold - y[left]) * (x[right] - x[left])
                     / (y[right] - y[left]))

    start = float(x[first]) if first == 0 else crossing(first - 1, first)
    end = float(x[last]) if last == len(x) - 1 else crossing(last, last + 1)
    return start, end


def coordinates(name: str, x: np.ndarray, y: np.ndarray) -> None:
    pairs = "\n".join(f"({time:.2f},{value:.5f})" for time, value in zip(x, y, strict=True))
    print(f"% {name}\n{pairs}")


def main() -> None:
    result = simulate()
    window = crossing_window(result["day"], result["theta2"], THETA_BETA2_CRIT)
    print(f"% fu={FU:g}; baseline free peak target={CU_MAX_EM_NM:g} nmol/L")
    print(f"% PM literature comparison anchor={CU_MAX_PM_NM:g} nmol/L at 5 mg/day; not used in the EM fit")
    print(f"% calibrated CYP clearance fraction={CYP_CLEARANCE_FRACTION:.5f}")
    print(f"% daily post-dose peak time={PEAK_TIME_H:.2f} h")
    print("% theta_beta2 >= scenario threshold:",
          "none" if window is None else f"{window[0]:.2f}--{window[1]:.2f} d")
    for key in ("d", "l", "enzyme", "theta1", "theta2"):
        coordinates(key.upper(), result["day"], result[key])


if __name__ == "__main__":
    main()
