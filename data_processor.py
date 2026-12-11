"""
data_processor.py
-----------------
Handles CSV persistence, cumulative footfall deduplication, section-wise
analytics, time-interval aggregation, and realistic simulation mode data
generation for the Smart Flooring System.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import random
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from energy_monitor import calculate_stored_energy


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_CSV_PATH = DATA_DIR / "footfall_data.csv"

CSV_COLUMNS = [
    "timestamp",
    "section_a",
    "section_b",
    "cumulative_a",
    "cumulative_b",
    "total_footfall",
    "voltage",
    "rectified_voltage",
    "capacitor_voltage",
    "stored_energy_j",
    "source",
]

SIMULATION_SCENARIOS = {
    "Mixed Realistic": {
        "prob_a": 0.35,
        "prob_b": 0.32,
        "max_step_burst": 2,
        "description": "Balanced ambient footfall with occasional small groups.",
    },
    "Low Traffic": {
        "prob_a": 0.14,
        "prob_b": 0.12,
        "max_step_burst": 1,
        "description": "Quiet corridor with sparse individual footsteps.",
    },
    "Moderate Rush": {
        "prob_a": 0.55,
        "prob_b": 0.52,
        "max_step_burst": 2,
        "description": "Steady class-change / hallway flow across both sections.",
    },
    "High Density / Surge": {
        "prob_a": 0.85,
        "prob_b": 0.80,
        "max_step_burst": 3,
        "description": "Heavy crowd movement / evacuation drill surge.",
    },
}


def ensure_data_file(csv_path: Path = DEFAULT_CSV_PATH) -> Path:
    """Create data directory and CSV header if missing."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        pd.DataFrame(columns=CSV_COLUMNS).to_csv(csv_path, index=False)
    return csv_path


def load_history(csv_path: Path = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """
    Load historical sensor readings from disk and normalize schema/types.
    Preserves cumulative counts and source labels across dashboard refreshes.
    """
    ensure_data_file(csv_path)
    try:
        df = pd.read_csv(csv_path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=CSV_COLUMNS)
    except Exception:
        return pd.DataFrame(columns=CSV_COLUMNS)

    if df.empty:
        return pd.DataFrame(columns=CSV_COLUMNS)

    # Backfill missing columns if an external/older CSV is loaded
    for col in CSV_COLUMNS:
        if col not in df.columns:
            if col == "source":
                df[col] = "HARDWARE"
            else:
                df[col] = 0

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    for col in ("section_a", "section_b", "cumulative_a", "cumulative_b", "total_footfall"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0).astype(int)

    for col in ("voltage", "rectified_voltage", "capacitor_voltage", "stored_energy_j"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).clip(lower=0.0).astype(float)

    df["source"] = df["source"].fillna("HARDWARE").astype(str).str.upper()

    # Repair cumulative columns if they were zeroed in an imported CSV
    if not df.empty and df["total_footfall"].iloc[-1] == 0 and (
        df["section_a"].sum() > 0 or df["section_b"].sum() > 0
    ):
        df["cumulative_a"] = df["section_a"].cumsum()
        df["cumulative_b"] = df["section_b"].cumsum()
        df["total_footfall"] = df["cumulative_a"] + df["cumulative_b"]

    return df[CSV_COLUMNS]


def save_history(df: pd.DataFrame, csv_path: Path = DEFAULT_CSV_PATH) -> None:
    """Persist the sensor dataframe cleanly to CSV with formatted timestamps."""
    ensure_data_file(csv_path)
    out = df.copy()
    if not out.empty:
        out["timestamp"] = pd.to_datetime(out["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    out[CSV_COLUMNS].to_csv(csv_path, index=False)


def seed_initial_sample_history(
    csv_path: Path = DEFAULT_CSV_PATH,
    capacitance_farads: float = 4700e-6,
    minutes: int = 30,
) -> pd.DataFrame:
    """
    Populate an initial 30-minute realistic baseline dataset if the CSV is empty,
    clearly tagged as SIMULATED so the dashboard starts informative on first launch.
    """
    ensure_data_file(csv_path)
    now = datetime.now().replace(microsecond=0)
    rows: List[Dict[str, Any]] = []
    cum_a = 0
    cum_b = 0
    cap_v = 0.6

    rng = random.Random(42)
    total_steps = minutes * 6  # one reading every 10 seconds
    for idx in range(total_steps):
        ts = now - timedelta(seconds=(total_steps - idx) * 10)
        # Simulate calm -> moderate -> peak wave -> calm pattern
        phase = idx / total_steps
        if 0.55 <= phase <= 0.78:
            p_a, p_b, burst = 0.78, 0.72, 2
        elif 0.28 <= phase < 0.55:
            p_a, p_b, burst = 0.45, 0.42, 2
        else:
            p_a, p_b, burst = 0.18, 0.15, 1

        sec_a = rng.randint(1, burst) if rng.random() < p_a else 0
        sec_b = rng.randint(1, burst) if rng.random() < p_b else 0
        cum_a += sec_a
        cum_b += sec_b

        steps_now = sec_a + sec_b
        if steps_now > 0:
            gen_v = round(min(6.8, 1.9 + steps_now * 1.05 + rng.uniform(-0.25, 0.45)), 3)
            rect_v = round(max(0.0, gen_v - rng.uniform(0.32, 0.48)), 3)
            cap_v = round(min(5.2, cap_v + max(0.0, rect_v - cap_v) * 0.22), 3)
        else:
            gen_v = round(rng.uniform(0.02, 0.18), 3)
            rect_v = round(max(0.0, gen_v - 0.05), 3)
            cap_v = round(max(0.1, cap_v * 0.992), 3)

        energy_j = calculate_stored_energy(capacitance_farads, cap_v)
        rows.append(
            {
                "timestamp": ts,
                "section_a": sec_a,
                "section_b": sec_b,
                "cumulative_a": cum_a,
                "cumulative_b": cum_b,
                "total_footfall": cum_a + cum_b,
                "voltage": gen_v,
                "rectified_voltage": rect_v,
                "capacitor_voltage": cap_v,
                "stored_energy_j": round(energy_j, 8),
                "source": "SIMULATED",
            }
        )

    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    save_history(df, csv_path)
    return df


def generate_simulated_reading(
    scenario: str = "Mixed Realistic",
    prev_cap_voltage: float = 1.5,
    rng: Optional[random.Random] = None,
) -> Dict[str, Any]:
    """
    Generate one physically plausible simulated piezoelectric & IR reading.
    Always tagged with source='SIMULATED'.
    """
    r = rng or random
    cfg = SIMULATION_SCENARIOS.get(scenario, SIMULATION_SCENARIOS["Mixed Realistic"])

    sec_a = r.randint(1, cfg["max_step_burst"]) if r.random() < cfg["prob_a"] else 0
    sec_b = r.randint(1, cfg["max_step_burst"]) if r.random() < cfg["prob_b"] else 0

    total_steps = sec_a + sec_b
    if total_steps > 0:
        gen_v = min(7.2, 2.0 + total_steps * 0.95 + r.uniform(-0.3, 0.55))
        rect_v = max(0.0, gen_v - r.uniform(0.30, 0.48))
        # RC capacitor charging step
        cap_v = min(5.4, prev_cap_voltage + max(0.0, rect_v - prev_cap_voltage) * 0.25)
    else:
        gen_v = r.uniform(0.02, 0.20)
        rect_v = max(0.0, gen_v - 0.06)
        # Gentle leakage bleed
        cap_v = max(0.05, prev_cap_voltage * 0.992)

    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "section_a": int(sec_a),
        "section_b": int(sec_b),
        "voltage": round(gen_v, 3),
        "rectified_voltage": round(rect_v, 3),
        "capacitor_voltage": round(cap_v, 3),
        "source": "SIMULATED",
    }


def append_readings(
    df: pd.DataFrame,
    readings: Iterable[Dict[str, Any]],
    capacitance_farads: float,
    count_mode: str = "increment",
    seen_seq_ids: Optional[set] = None,
    last_hw_counters: Optional[Dict[str, int]] = None,
    csv_path: Path = DEFAULT_CSV_PATH,
) -> Tuple[pd.DataFrame, int]:
    """
    Append new sensor readings to the dataframe and persist to CSV.

    Deduplication guarantees:
    - If a reading carries `seq_id`, it is ignored if already in `seen_seq_ids`.
    - Cumulative counts are incremented cleanly from the latest stored total,
      never re-counted on UI refreshes.
    - Supports both 'increment' packets (e.g. section_a=1 per trigger) and
      'cumulative' packets (ESP32 running totals).
    """
    readings_list = list(readings)
    if not readings_list:
        return df, 0

    if df.empty:
        cum_a = 0
        cum_b = 0
    else:
        cum_a = int(df["cumulative_a"].iloc[-1])
        cum_b = int(df["cumulative_b"].iloc[-1])

    new_rows: List[Dict[str, Any]] = []
    for item in readings_list:
        seq_id = item.get("seq_id")
        if seq_id is not None and seen_seq_ids is not None:
            if seq_id in seen_seq_ids:
                continue
            seen_seq_ids.add(seq_id)

        raw_a = max(0, int(item.get("section_a", 0)))
        raw_b = max(0, int(item.get("section_b", 0)))
        source = str(item.get("source", "HARDWARE")).upper()

        if count_mode == "cumulative" and source == "HARDWARE" and last_hw_counters is not None:
            prev_hw_a = last_hw_counters.get("a")
            prev_hw_b = last_hw_counters.get("b")
            delta_a = raw_a if prev_hw_a is None else (raw_a - prev_hw_a if raw_a >= prev_hw_a else raw_a)
            delta_b = raw_b if prev_hw_b is None else (raw_b - prev_hw_b if raw_b >= prev_hw_b else raw_b)
            last_hw_counters["a"] = raw_a
            last_hw_counters["b"] = raw_b
        else:
            delta_a = raw_a
            delta_b = raw_b

        cum_a += delta_a
        cum_b += delta_b
        cap_v = max(0.0, float(item.get("capacitor_voltage", 0.0)))
        energy_j = calculate_stored_energy(capacitance_farads, cap_v)

        new_rows.append(
            {
                "timestamp": pd.to_datetime(item.get("timestamp", datetime.now())),
                "section_a": delta_a,
                "section_b": delta_b,
                "cumulative_a": cum_a,
                "cumulative_b": cum_b,
                "total_footfall": cum_a + cum_b,
                "voltage": max(0.0, float(item.get("voltage", 0.0))),
                "rectified_voltage": max(0.0, float(item.get("rectified_voltage", 0.0))),
                "capacitor_voltage": cap_v,
                "stored_energy_j": round(energy_j, 8),
                "source": source,
            }
        )

    if not new_rows:
        return df, 0

    new_df = pd.DataFrame(new_rows, columns=CSV_COLUMNS)
    updated = pd.concat([df, new_df], ignore_index=True) if not df.empty else new_df
    updated = updated.sort_values("timestamp").reset_index(drop=True)
    save_history(updated, csv_path)
    return updated, len(new_rows)


def recalculate_stored_energy(df: pd.DataFrame, capacitance_farads: float) -> pd.DataFrame:
    """Recompute stored_energy_j column when user updates capacitance value."""
    if df.empty:
        return df
    updated = df.copy()
    cap_v = pd.to_numeric(updated["capacitor_voltage"], errors="coerce").fillna(0.0).clip(lower=0.0)
    updated["stored_energy_j"] = (0.5 * float(capacitance_farads) * (cap_v ** 2)).round(8)
    return updated


def get_section_metrics(df: pd.DataFrame, recent_window_seconds: int = 60) -> Dict[str, Any]:
    """Compute cumulative and recent-window crowd metrics for Sections A & B."""
    if df.empty:
        return {
            "total_footfall": 0,
            "section_a_total": 0,
            "section_b_total": 0,
            "recent_a": 0,
            "recent_b": 0,
            "recent_total": 0,
            "rate_a_per_min": 0.0,
            "rate_b_per_min": 0.0,
            "rate_total_per_min": 0.0,
            "hardware_rows": 0,
            "simulated_rows": 0,
            "last_source": "NONE",
            "last_timestamp": None,
        }

    latest_ts = pd.to_datetime(df["timestamp"].max())
    cutoff = latest_ts - pd.Timedelta(seconds=recent_window_seconds)
    recent_df = df[df["timestamp"] >= cutoff]

    recent_a = int(recent_df["section_a"].sum())
    recent_b = int(recent_df["section_b"].sum())
    recent_total = recent_a + recent_b
    scale = 60.0 / max(1, recent_window_seconds)

    return {
        "total_footfall": int(df["total_footfall"].iloc[-1]),
        "section_a_total": int(df["cumulative_a"].iloc[-1]),
        "section_b_total": int(df["cumulative_b"].iloc[-1]),
        "recent_a": recent_a,
        "recent_b": recent_b,
        "recent_total": recent_total,
        "rate_a_per_min": round(recent_a * scale, 1),
        "rate_b_per_min": round(recent_b * scale, 1),
        "rate_total_per_min": round(recent_total * scale, 1),
        "hardware_rows": int((df["source"] == "HARDWARE").sum()),
        "simulated_rows": int((df["source"] == "SIMULATED").sum()),
        "last_source": str(df["source"].iloc[-1]),
        "last_timestamp": latest_ts.strftime("%Y-%m-%d %H:%M:%S"),
    }


def aggregate_by_interval(df: pd.DataFrame, freq: str = "1min") -> pd.DataFrame:
    """
    Resample sensor readings into uniform time intervals for trend charts and
    Random Forest peak-period analysis.
    """
    if df.empty:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "section_a",
                "section_b",
                "total_steps",
                "mean_voltage",
                "peak_voltage",
                "voltage_std",
                "active_ratio",
                "reading_count",
            ]
        )

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    work["is_active"] = ((work["section_a"] + work["section_b"]) > 0).astype(float)
    work = work.set_index("timestamp")

    grouped = work.resample(freq).agg(
        section_a=("section_a", "sum"),
        section_b=("section_b", "sum"),
        mean_voltage=("voltage", "mean"),
        peak_voltage=("voltage", "max"),
        voltage_std=("voltage", "std"),
        active_ratio=("is_active", "mean"),
        reading_count=("voltage", "count"),
    )
    grouped = grouped[grouped["reading_count"] > 0].fillna(0.0).reset_index()
    grouped["total_steps"] = grouped["section_a"] + grouped["section_b"]
    return grouped


def get_recent_activity(df: pd.DataFrame, limit: int = 12, only_events: bool = False) -> pd.DataFrame:
    """Return latest sensor rows in reverse chronological order."""
    if df.empty:
        return df
    view = df.copy()
    if only_events:
        view = view[(view["section_a"] > 0) | (view["section_b"] > 0)]
    return view.tail(limit).iloc[::-1].reset_index(drop=True)


def clear_history(csv_path: Path = DEFAULT_CSV_PATH, source_filter: Optional[str] = None) -> pd.DataFrame:
    """
    Clear all historical records or only rows matching a given source ('SIMULATED'/'HARDWARE').
    """
    if source_filter is None:
        empty = pd.DataFrame(columns=CSV_COLUMNS)
        save_history(empty, csv_path)
        return empty

    df = load_history(csv_path)
    if df.empty:
        return df
    kept = df[df["source"] != source_filter.upper()].reset_index(drop=True)
    if not kept.empty:
        kept["cumulative_a"] = kept["section_a"].cumsum()
        kept["cumulative_b"] = kept["section_b"].cumsum()
        kept["total_footfall"] = kept["cumulative_a"] + kept["cumulative_b"]
    save_history(kept, csv_path)
    return kept


def export_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize dataframe to UTF-8 CSV bytes for Streamlit download_button."""
    out = df.copy()
    if not out.empty:
        out["timestamp"] = pd.to_datetime(out["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    return out.to_csv(index=False).encode("utf-8")
