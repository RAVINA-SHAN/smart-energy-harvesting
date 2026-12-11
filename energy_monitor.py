"""
energy_monitor.py
-----------------
Piezoelectric energy calculation, unit conversion, and history analytics
for the Smart Flooring System.

Core formula:
    E = 0.5 * C * V^2
where:
    E = stored energy in Joules (J)
    C = capacitance in Farads (F)
    V = capacitor voltage in Volts (V)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd


UNIT_MULTIPLIERS_TO_FARADS: Dict[str, float] = {
    "µF": 1e-6,
    "uF": 1e-6,
    "mF": 1e-3,
    "F": 1.0,
}


@dataclass(frozen=True)
class EnergySummary:
    """Snapshot of piezoelectric voltage and capacitor energy metrics."""

    generated_voltage: float
    rectified_voltage: float
    capacitor_voltage: float
    capacitance_farads: float
    stored_energy_joules: float
    stored_energy_mj: float
    peak_generated_voltage: float
    mean_generated_voltage: float
    rectification_efficiency_pct: float
    charge_percentage: float
    total_harvested_mj: float


def convert_capacitance_to_farads(value: float, unit: str = "µF") -> float:
    """
    Convert a user-configured capacitance value and unit into Farads.

    Parameters
    ----------
    value : float
        Positive capacitance magnitude.
    unit : str
        One of 'µF', 'uF', 'mF', or 'F'.
    """
    if value is None or value < 0:
        raise ValueError("Capacitance value must be non-negative.")
    if unit not in UNIT_MULTIPLIERS_TO_FARADS:
        raise ValueError(
            f"Unsupported capacitance unit '{unit}'. Expected one of {list(UNIT_MULTIPLIERS_TO_FARADS)}."
        )
    return float(value) * UNIT_MULTIPLIERS_TO_FARADS[unit]


def calculate_stored_energy(capacitance_farads: float, capacitor_voltage: float) -> float:
    """
    Compute energy stored in a capacitor using E = 1/2 * C * V^2.

    Returns energy in Joules (J). Negative voltages are clamped to 0.0.
    """
    if capacitance_farads < 0:
        raise ValueError("Capacitance in Farads cannot be negative.")
    v = max(0.0, float(capacitor_voltage))
    return 0.5 * float(capacitance_farads) * (v ** 2)


def format_energy_auto(energy_joules: float) -> Tuple[float, str]:
    """
    Format energy in the most readable SI sub-unit (J, mJ, or µJ).
    Returns (scaled_value, unit_label).
    """
    e = max(0.0, float(energy_joules))
    if e >= 1.0:
        return e, "J"
    if e >= 1e-3:
        return e * 1e3, "mJ"
    return e * 1e6, "µJ"


def compute_energy_series(df: pd.DataFrame, capacitance_farads: float) -> pd.Series:
    """
    Compute E = 0.5 * C * V^2 across an entire dataframe of capacitor voltages.
    Returns a float Series in Joules.
    """
    if df.empty or "capacitor_voltage" not in df.columns:
        return pd.Series(dtype=float)
    voltages = pd.to_numeric(df["capacitor_voltage"], errors="coerce").fillna(0.0).clip(lower=0.0)
    return 0.5 * float(capacitance_farads) * (voltages ** 2)


def compute_energy_metrics(
    df: pd.DataFrame,
    capacitance_farads: float,
    max_capacitor_voltage: float = 5.5,
) -> EnergySummary:
    """
    Aggregate current and historical piezoelectric energy metrics from sensor readings.

    Parameters
    ----------
    df : pd.DataFrame
        Sensor reading history containing voltage, rectified_voltage, capacitor_voltage.
    capacitance_farads : float
        Configured storage capacitor in Farads.
    max_capacitor_voltage : float
        Rated maximum capacitor voltage for charge-percentage indicator.
    """
    if df.empty:
        return EnergySummary(
            generated_voltage=0.0,
            rectified_voltage=0.0,
            capacitor_voltage=0.0,
            capacitance_farads=capacitance_farads,
            stored_energy_joules=0.0,
            stored_energy_mj=0.0,
            peak_generated_voltage=0.0,
            mean_generated_voltage=0.0,
            rectification_efficiency_pct=0.0,
            charge_percentage=0.0,
            total_harvested_mj=0.0,
        )

    gen_v = pd.to_numeric(df["voltage"], errors="coerce").fillna(0.0).clip(lower=0.0)
    rect_v = pd.to_numeric(df["rectified_voltage"], errors="coerce").fillna(0.0).clip(lower=0.0)
    cap_v = pd.to_numeric(df["capacitor_voltage"], errors="coerce").fillna(0.0).clip(lower=0.0)

    latest_gen = float(gen_v.iloc[-1])
    latest_rect = float(rect_v.iloc[-1])
    latest_cap = float(cap_v.iloc[-1])

    stored_j = calculate_stored_energy(capacitance_farads, latest_cap)
    stored_mj = stored_j * 1000.0

    # Cumulative harvested energy adds only positive capacitor energy increments
    # across consecutive readings so discharge/reset drops do not erase harvested history.
    energy_series_j = 0.5 * float(capacitance_farads) * (cap_v.to_numpy(dtype=float) ** 2)
    if len(energy_series_j) > 1:
        positive_deltas = np.maximum(0.0, np.diff(energy_series_j))
        total_harvested_j = float(energy_series_j[0] + np.sum(positive_deltas))
    else:
        total_harvested_j = float(energy_series_j[0])

    # Instantaneous rectification ratio (bounded 0-100%)
    if latest_gen > 0.05:
        rect_eff = min(100.0, max(0.0, (latest_rect / latest_gen) * 100.0))
    else:
        rect_eff = 0.0

    rated_v = max(0.1, float(max_capacitor_voltage))
    charge_pct = min(100.0, max(0.0, (latest_cap / rated_v) * 100.0))

    return EnergySummary(
        generated_voltage=latest_gen,
        rectified_voltage=latest_rect,
        capacitor_voltage=latest_cap,
        capacitance_farads=capacitance_farads,
        stored_energy_joules=stored_j,
        stored_energy_mj=stored_mj,
        peak_generated_voltage=float(gen_v.max()),
        mean_generated_voltage=float(gen_v.mean()),
        rectification_efficiency_pct=rect_eff,
        charge_percentage=charge_pct,
        total_harvested_mj=total_harvested_j * 1000.0,
    )
