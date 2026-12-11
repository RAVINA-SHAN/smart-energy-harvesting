"""
mall_floor.py
-------------
Smart Mall Floor Intelligence domain module.

Extends the Smart Flooring System into a 6-zone shopping mall digital twin:
    1. Main Entrance
    2. Shopping Zone A
    3. Shopping Zone B
    4. Food Court
    5. Escalator Area
    6. Exit Area

Key engineering principles:
- IR footfall sensing and piezoelectric energy harvesting are tracked as
  independent measurements (IR triggers never imply deterministic energy).
- Voltage (V), instantaneous charging power (mW), and stored/harvested
  capacitor energy (mJ / J via E = 1/2 * C * V^2) are explicitly separated.
- Simulated data is strictly tagged `SIMULATED` and only generated when
  hardware is disconnected and simulation mode is active.
- Architecture supports binding individual hardware sensor nodes (ESP32 / serial)
  to specific mall zones via ZoneNodeRegistry.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
import random
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from energy_monitor import calculate_stored_energy
from ml_model import analyze_intervals_and_peaks, predict_crowd_density


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MALL_CSV_PATH = DATA_DIR / "mall_zones_data.csv"

MALL_CSV_COLUMNS = [
    "timestamp",
    "zone_id",
    "zone_name",
    "ir_steps",
    "cumulative_footfall",
    "active_tiles_count",
    "active_tile_ids",
    "voltage",
    "rectified_voltage",
    "capacitor_voltage",
    "stored_energy_j",
    "power_mw",
    "source",
]

MALL_CROWD_COLORS = {
    "LOW": {"hex": "#26745A", "fill": "rgba(38, 116, 90, 0.14)", "bg": "#E9F3EE", "text": "#1E5C47"},
    "MODERATE": {"hex": "#D99A35", "fill": "rgba(217, 154, 53, 0.18)", "bg": "#FBF4E6", "text": "#8C6118"},
    "HIGH": {"hex": "#C64B45", "fill": "rgba(198, 75, 69, 0.18)", "bg": "#FAEDED", "text": "#93312C"},
    "NO DATA": {"hex": "#77847D", "fill": "rgba(119, 132, 125, 0.10)", "bg": "#EEF1EE", "text": "#526059"},
}


@dataclass(frozen=True)
class MallZoneSpec:
    """Architectural and hardware layout specification for one mall floor zone."""

    zone_id: str
    name: str
    short_code: str
    x0: float
    y0: float
    x1: float
    y1: float
    tile_rows: int
    tile_cols: int
    default_node_id: str
    sim_traffic_weight: float
    description: str

    @property
    def total_tiles(self) -> int:
        return self.tile_rows * self.tile_cols

    @property
    def center_x(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y0 + self.y1) / 2.0


MALL_ZONES: List[MallZoneSpec] = [
    MallZoneSpec(
        zone_id="main_entrance",
        name="Main Entrance",
        short_code="ENT",
        x0=2.0,
        y0=4.0,
        x1=22.0,
        y1=32.0,
        tile_rows=4,
        tile_cols=2,
        default_node_id="NODE-ENT-01",
        sim_traffic_weight=1.15,
        description="North-west lobby vestibule and security threshold.",
    ),
    MallZoneSpec(
        zone_id="shopping_zone_a",
        name="Shopping Zone A",
        short_code="SHP-A",
        x0=25.0,
        y0=20.0,
        x1=55.0,
        y1=34.0,
        tile_rows=2,
        tile_cols=5,
        default_node_id="ESP32-SEC-A",
        sim_traffic_weight=0.95,
        description="Upper retail promenade (maps to Hardware Section A).",
    ),
    MallZoneSpec(
        zone_id="shopping_zone_b",
        name="Shopping Zone B",
        short_code="SHP-B",
        x0=25.0,
        y0=2.0,
        x1=55.0,
        y1=16.0,
        tile_rows=2,
        tile_cols=5,
        default_node_id="ESP32-SEC-B",
        sim_traffic_weight=0.85,
        description="Lower retail promenade (maps to Hardware Section B).",
    ),
    MallZoneSpec(
        zone_id="food_court",
        name="Food Court",
        short_code="FOOD",
        x0=58.0,
        y0=17.0,
        x1=82.0,
        y1=34.0,
        tile_rows=3,
        tile_cols=4,
        default_node_id="NODE-FOOD-04",
        sim_traffic_weight=1.35,
        description="Central dining atrium with high-density tile array.",
    ),
    MallZoneSpec(
        zone_id="escalator_area",
        name="Escalator Area",
        short_code="ESC",
        x0=58.0,
        y0=2.0,
        x1=82.0,
        y1=14.0,
        tile_rows=2,
        tile_cols=3,
        default_node_id="NODE-ESC-05",
        sim_traffic_weight=1.10,
        description="Vertical transit landing connecting Ground & Level 1.",
    ),
    MallZoneSpec(
        zone_id="exit_area",
        name="Exit Area",
        short_code="EXIT",
        x0=85.0,
        y0=4.0,
        x1=98.0,
        y1=32.0,
        tile_rows=4,
        tile_cols=2,
        default_node_id="NODE-EXIT-06",
        sim_traffic_weight=0.75,
        description="East concourse egress doors and parking corridor.",
    ),
]

ZONE_BY_ID: Dict[str, MallZoneSpec] = {z.zone_id: z for z in MALL_ZONES}
ZONE_NAME_TO_ID: Dict[str, str] = {z.name.lower(): z.zone_id for z in MALL_ZONES}


def resolve_zone_id(raw_zone: Optional[str]) -> Optional[str]:
    """Normalize a zone identifier or display name into a canonical zone_id."""
    if not raw_zone:
        return None
    cleaned = str(raw_zone).strip().lower().replace("-", "_").replace(" ", "_")
    if cleaned in ZONE_BY_ID:
        return cleaned
    for name_lower, zid in ZONE_NAME_TO_ID.items():
        if name_lower.replace(" ", "_") == cleaned or name_lower == str(raw_zone).strip().lower():
            return zid
    return None


def get_zone_tile_coordinates(zone: MallZoneSpec) -> List[Dict[str, Any]]:
    """
    Generate (x0, y0, x1, y1, tile_id) geometry for every piezoelectric tile
    inside a mall zone for top-view architectural rendering.
    """
    pad_x = 1.2
    pad_y = 1.4
    usable_w = max(1.0, (zone.x1 - zone.x0) - 2 * pad_x)
    usable_h = max(1.0, (zone.y1 - zone.y0) - 2 * pad_y)
    cell_w = usable_w / zone.tile_cols
    cell_h = usable_h / zone.tile_rows
    gap_x = cell_w * 0.14
    gap_y = cell_h * 0.14

    tiles: List[Dict[str, Any]] = []
    idx = 1
    for r in range(zone.tile_rows):
        for c in range(zone.tile_cols):
            tx0 = zone.x0 + pad_x + c * cell_w + gap_x / 2.0
            ty0 = zone.y0 + pad_y + r * cell_h + gap_y / 2.0
            tx1 = zone.x0 + pad_x + (c + 1) * cell_w - gap_x / 2.0
            ty1 = zone.y0 + pad_y + (r + 1) * cell_h - gap_y / 2.0
            tiles.append(
                {
                    "tile_num": idx,
                    "tile_id": f"{zone.short_code}-T{idx:02d}",
                    "x0": tx0,
                    "y0": ty0,
                    "x1": tx1,
                    "y1": ty1,
                    "cx": (tx0 + tx1) / 2.0,
                    "cy": (ty0 + ty1) / 2.0,
                }
            )
            idx += 1
    return tiles


def ensure_mall_data_file(csv_path: Path = MALL_CSV_PATH) -> Path:
    """Create mall CSV file with headers if missing."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        pd.DataFrame(columns=MALL_CSV_COLUMNS).to_csv(csv_path, index=False)
    return csv_path


def load_mall_history(csv_path: Path = MALL_CSV_PATH) -> pd.DataFrame:
    """Load persisted multi-zone mall telemetry from CSV."""
    ensure_mall_data_file(csv_path)
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return pd.DataFrame(columns=MALL_CSV_COLUMNS)

    if df.empty:
        return pd.DataFrame(columns=MALL_CSV_COLUMNS)

    for col in MALL_CSV_COLUMNS:
        if col not in df.columns:
            df[col] = "" if col in ("zone_id", "zone_name", "active_tile_ids", "source") else 0

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    for col in ("ir_steps", "cumulative_footfall", "active_tiles_count"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0).astype(int)

    for col in ("voltage", "rectified_voltage", "capacitor_voltage", "stored_energy_j", "power_mw"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).clip(lower=0.0).astype(float)

    df["zone_id"] = df["zone_id"].astype(str)
    df["zone_name"] = df["zone_name"].astype(str)
    df["active_tile_ids"] = df["active_tile_ids"].fillna("").astype(str)
    df["source"] = df["source"].fillna("SIMULATED").astype(str).str.upper()
    return df[MALL_CSV_COLUMNS]


def save_mall_history(df: pd.DataFrame, csv_path: Path = MALL_CSV_PATH) -> None:
    """Persist multi-zone mall dataframe to CSV."""
    ensure_mall_data_file(csv_path)
    out = df.copy()
    if not out.empty:
        out["timestamp"] = pd.to_datetime(out["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    out[MALL_CSV_COLUMNS].to_csv(csv_path, index=False)


def _independent_piezo_sample(
    rng: random.Random,
    zone: MallZoneSpec,
    prev_cap_v: float,
    activity_bias: float,
) -> Tuple[List[int], float, float, float]:
    """
    Generate piezoelectric tile activations and voltages independently of IR triggers.
    Returns (active_tile_nums, generated_v, rectified_v, capacitor_v).
    """
    # Independent probability that 0..k piezo tiles experience sufficient mechanical strain
    piezo_prob = min(0.88, 0.20 + 0.42 * activity_bias)
    if rng.random() < piezo_prob:
        k = rng.randint(1, min(4, zone.total_tiles))
        active_tiles = sorted(rng.sample(range(1, zone.total_tiles + 1), k=k))
        gen_v = min(7.6, 1.35 + k * rng.uniform(0.75, 1.25) + rng.uniform(-0.2, 0.4))
        rect_v = max(0.0, gen_v - rng.uniform(0.30, 0.48))
        cap_v = min(5.4, prev_cap_v + max(0.0, rect_v - prev_cap_v) * 0.22)
    else:
        active_tiles = []
        gen_v = rng.uniform(0.02, 0.22)
        rect_v = max(0.0, gen_v - 0.06)
        cap_v = max(0.05, prev_cap_v * 0.992)

    return active_tiles, round(gen_v, 3), round(rect_v, 3), round(cap_v, 3)


def seed_mall_history(
    csv_path: Path = MALL_CSV_PATH,
    capacitance_farads: float = 4700e-6,
    minutes: int = 20,
) -> pd.DataFrame:
    """
    Seed a realistic 20-minute baseline dataset for all 6 shopping mall zones,
    tagged strictly as SIMULATED.
    """
    ensure_mall_data_file(csv_path)
    now = datetime.now().replace(microsecond=0)
    rng = random.Random(108)
    rows: List[Dict[str, Any]] = []

    cum_map = {z.zone_id: 0 for z in MALL_ZONES}
    cap_map = {z.zone_id: round(rng.uniform(0.6, 1.4), 3) for z in MALL_ZONES}
    prev_energy_map = {
        z.zone_id: calculate_stored_energy(capacitance_farads, cap_map[z.zone_id])
        for z in MALL_ZONES
    }

    interval_sec = 15
    total_ticks = (minutes * 60) // interval_sec

    for tick in range(total_ticks):
        ts = now - timedelta(seconds=(total_ticks - tick) * interval_sec)
        phase = tick / max(1, total_ticks)
        # Wave creates realistic peak periods mid-timeline
        wave = 1.45 if 0.50 <= phase <= 0.78 else (1.05 if 0.25 <= phase < 0.50 else 0.55)

        for zone in MALL_ZONES:
            bias = min(1.0, 0.35 * zone.sim_traffic_weight * wave)
            # IR sensor trigger channel (independent from piezo channel)
            if rng.random() < min(0.92, bias + 0.15):
                ir_steps = rng.randint(1, 3 if bias > 0.65 else 2)
            else:
                ir_steps = 0

            cum_map[zone.zone_id] += ir_steps

            # Piezo sensor channel (independent measurement)
            active_tiles, gen_v, rect_v, cap_v = _independent_piezo_sample(
                rng, zone, cap_map[zone.zone_id], bias
            )
            cap_map[zone.zone_id] = cap_v
            energy_j = calculate_stored_energy(capacitance_farads, cap_v)
            delta_e_j = max(0.0, energy_j - prev_energy_map[zone.zone_id])
            power_mw = (delta_e_j / interval_sec) * 1000.0
            prev_energy_map[zone.zone_id] = energy_j

            rows.append(
                {
                    "timestamp": ts,
                    "zone_id": zone.zone_id,
                    "zone_name": zone.name,
                    "ir_steps": ir_steps,
                    "cumulative_footfall": cum_map[zone.zone_id],
                    "active_tiles_count": len(active_tiles),
                    "active_tile_ids": "|".join(str(t) for t in active_tiles),
                    "voltage": gen_v,
                    "rectified_voltage": rect_v,
                    "capacitor_voltage": cap_v,
                    "stored_energy_j": round(energy_j, 8),
                    "power_mw": round(power_mw, 4),
                    "source": "SIMULATED",
                }
            )

    df = pd.DataFrame(rows, columns=MALL_CSV_COLUMNS)
    save_mall_history(df, csv_path)
    return df


def generate_mall_simulation_tick(
    mall_df: pd.DataFrame,
    scenario: str = "Mixed Realistic",
    capacitance_farads: float = 4700e-6,
    dt_seconds: float = 2.0,
    rng: Optional[random.Random] = None,
) -> List[Dict[str, Any]]:
    """
    Generate one simulated telemetry batch across all 6 mall zones.
    IR footfall triggers and piezoelectric voltages are sampled independently.
    Always marked source='SIMULATED'.
    """
    r = rng or random
    scenario_bias = {
        "Low Traffic": 0.25,
        "Mixed Realistic": 0.55,
        "Moderate Rush": 0.80,
        "High Density / Surge": 1.15,
    }.get(scenario, 0.55)

    ts_now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    batch: List[Dict[str, Any]] = []

    for zone in MALL_ZONES:
        z_rows = mall_df[mall_df["zone_id"] == zone.zone_id] if not mall_df.empty else pd.DataFrame()
        prev_cap = float(z_rows["capacitor_voltage"].iloc[-1]) if not z_rows.empty else 1.0

        bias = min(1.0, 0.42 * zone.sim_traffic_weight * scenario_bias)
        if r.random() < min(0.92, bias + 0.12):
            max_burst = 3 if scenario_bias >= 1.0 else (2 if bias > 0.45 else 1)
            ir_steps = r.randint(1, max_burst)
        else:
            ir_steps = 0

        active_tiles, gen_v, rect_v, cap_v = _independent_piezo_sample(
            r, zone, prev_cap, bias
        )

        batch.append(
            {
                "timestamp": ts_now,
                "zone_id": zone.zone_id,
                "zone_name": zone.name,
                "ir_steps": ir_steps,
                "active_tiles_count": len(active_tiles),
                "active_tile_ids": "|".join(str(t) for t in active_tiles),
                "voltage": gen_v,
                "rectified_voltage": rect_v,
                "capacitor_voltage": cap_v,
                "dt_seconds": max(0.5, float(dt_seconds)),
                "source": "SIMULATED",
            }
        )

    return batch


def convert_hardware_packets_to_mall_events(
    hw_readings: Iterable[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Adapt ESP32 serial packets into mall-zone events without fabricating
    readings for unconnected zones.

    Routing rules:
    - If packet includes `zone_id`, route directly to that zone.
    - Otherwise, map legacy `section_a` -> Shopping Zone A and `section_b` -> Shopping Zone B.
    """
    events: List[Dict[str, Any]] = []
    for pkt in hw_readings:
        seq_id = pkt.get("seq_id")
        ts = pkt.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        volt = float(pkt.get("voltage", 0.0))
        rect_v = float(pkt.get("rectified_voltage", 0.0))
        cap_v = float(pkt.get("capacitor_voltage", 0.0))
        raw_tiles = pkt.get("active_tiles")

        explicit_zone = resolve_zone_id(pkt.get("zone_id"))
        if explicit_zone is not None:
            zone = ZONE_BY_ID[explicit_zone]
            ir_val = int(pkt.get("ir_count", pkt.get("section_a", 0)))
            tile_list = (
                [int(t) for t in raw_tiles if 1 <= int(t) <= zone.total_tiles]
                if isinstance(raw_tiles, list)
                else ([1] if volt >= 1.0 else [])
            )
            events.append(
                {
                    "timestamp": ts,
                    "zone_id": zone.zone_id,
                    "zone_name": zone.name,
                    "ir_steps": max(0, ir_val),
                    "active_tiles_count": len(tile_list),
                    "active_tile_ids": "|".join(str(t) for t in tile_list),
                    "voltage": volt,
                    "rectified_voltage": rect_v,
                    "capacitor_voltage": cap_v,
                    "dt_seconds": 1.0,
                    "seq_id": f"mall-{seq_id}-{zone.zone_id}" if seq_id is not None else None,
                    "source": "HARDWARE",
                }
            )
        else:
            # Legacy 2-section ESP32 packet -> Shopping Zone A & Shopping Zone B
            sec_a = max(0, int(pkt.get("section_a", 0)))
            sec_b = max(0, int(pkt.get("section_b", 0)))
            active_flag = [1] if volt >= 1.0 else []
            for zid, steps in (("shopping_zone_a", sec_a), ("shopping_zone_b", sec_b)):
                zone = ZONE_BY_ID[zid]
                events.append(
                    {
                        "timestamp": ts,
                        "zone_id": zone.zone_id,
                        "zone_name": zone.name,
                        "ir_steps": steps,
                        "active_tiles_count": len(active_flag),
                        "active_tile_ids": "|".join(str(t) for t in active_flag),
                        "voltage": volt,
                        "rectified_voltage": rect_v,
                        "capacitor_voltage": cap_v,
                        "dt_seconds": 1.0,
                        "seq_id": f"mall-{seq_id}-{zid}" if seq_id is not None else None,
                        "source": "HARDWARE",
                    }
                )
    return events


def append_mall_readings(
    mall_df: pd.DataFrame,
    events: Iterable[Dict[str, Any]],
    capacitance_farads: float,
    seen_mall_seq_ids: Optional[set] = None,
    csv_path: Path = MALL_CSV_PATH,
) -> Tuple[pd.DataFrame, int]:
    """
    Append zone-level telemetry rows to the mall dataframe and persist to CSV,
    guaranteeing no duplicate counting via `seen_mall_seq_ids`.
    """
    event_list = list(events)
    if not event_list:
        return mall_df, 0

    cum_by_zone: Dict[str, int] = {}
    prev_energy_by_zone: Dict[str, float] = {}
    prev_ts_by_zone: Dict[str, pd.Timestamp] = {}

    for z in MALL_ZONES:
        if not mall_df.empty:
            sub = mall_df[mall_df["zone_id"] == z.zone_id]
            if not sub.empty:
                cum_by_zone[z.zone_id] = int(sub["cumulative_footfall"].iloc[-1])
                prev_energy_by_zone[z.zone_id] = calculate_stored_energy(
                    capacitance_farads, float(sub["capacitor_voltage"].iloc[-1])
                )
                prev_ts_by_zone[z.zone_id] = pd.to_datetime(sub["timestamp"].iloc[-1])
                continue
        cum_by_zone[z.zone_id] = 0
        prev_energy_by_zone[z.zone_id] = 0.0
        prev_ts_by_zone[z.zone_id] = None

    new_rows: List[Dict[str, Any]] = []
    for item in event_list:
        seq_id = item.get("seq_id")
        if seq_id is not None and seen_mall_seq_ids is not None:
            if seq_id in seen_mall_seq_ids:
                continue
            seen_mall_seq_ids.add(seq_id)

        zid = item["zone_id"]
        if zid not in ZONE_BY_ID:
            continue
        zone = ZONE_BY_ID[zid]
        ts = pd.to_datetime(item.get("timestamp", datetime.now()))
        ir_steps = max(0, int(item.get("ir_steps", 0)))
        cum_by_zone[zid] += ir_steps

        cap_v = max(0.0, float(item.get("capacitor_voltage", 0.0)))
        energy_j = calculate_stored_energy(capacitance_farads, cap_v)
        prev_e = prev_energy_by_zone.get(zid, 0.0)
        prev_ts = prev_ts_by_zone.get(zid)
        if prev_ts is not None:
            dt = max(0.5, (ts - prev_ts).total_seconds())
        else:
            dt = max(0.5, float(item.get("dt_seconds", 2.0)))

        power_mw = (max(0.0, energy_j - prev_e) / dt) * 1000.0
        prev_energy_by_zone[zid] = energy_j
        prev_ts_by_zone[zid] = ts

        new_rows.append(
            {
                "timestamp": ts,
                "zone_id": zid,
                "zone_name": zone.name,
                "ir_steps": ir_steps,
                "cumulative_footfall": cum_by_zone[zid],
                "active_tiles_count": max(0, int(item.get("active_tiles_count", 0))),
                "active_tile_ids": str(item.get("active_tile_ids", "")),
                "voltage": max(0.0, float(item.get("voltage", 0.0))),
                "rectified_voltage": max(0.0, float(item.get("rectified_voltage", 0.0))),
                "capacitor_voltage": cap_v,
                "stored_energy_j": round(energy_j, 8),
                "power_mw": round(power_mw, 4),
                "source": str(item.get("source", "SIMULATED")).upper(),
            }
        )

    if not new_rows:
        return mall_df, 0

    new_df = pd.DataFrame(new_rows, columns=MALL_CSV_COLUMNS)
    updated = pd.concat([mall_df, new_df], ignore_index=True) if not mall_df.empty else new_df
    updated = updated.sort_values("timestamp").reset_index(drop=True)
    save_mall_history(updated, csv_path)
    return updated, len(new_rows)


def recalculate_mall_energy(mall_df: pd.DataFrame, capacitance_farads: float) -> pd.DataFrame:
    """Dynamically recalculate E = 0.5 * C * V^2 across mall rows when C changes."""
    if mall_df.empty:
        return mall_df
    updated = mall_df.copy()
    cap_v = pd.to_numeric(updated["capacitor_voltage"], errors="coerce").fillna(0.0).clip(lower=0.0)
    updated["stored_energy_j"] = (0.5 * float(capacitance_farads) * (cap_v ** 2)).round(8)
    return updated


def _to_ml_frame(zone_df: pd.DataFrame) -> pd.DataFrame:
    """Adapt single-zone telemetry to the 2-channel feature extractor schema."""
    ir = pd.to_numeric(zone_df["ir_steps"], errors="coerce").fillna(0).astype(int)
    sec_a = (ir + 1) // 2
    sec_b = ir // 2
    return pd.DataFrame(
        {
            "timestamp": zone_df["timestamp"],
            "section_a": sec_a,
            "section_b": sec_b,
            "voltage": zone_df["voltage"],
        }
    )


def compute_zone_snapshots(
    mall_df: pd.DataFrame,
    ml_bundle: Dict[str, Any],
    capacitance_farads: float,
    window_seconds: int = 60,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Compute live telemetry, Random Forest crowd density, peak period, and
    piezoelectric energy contribution for each of the 6 mall zones.

    Returns (zone_snapshots_list, mall_totals_dict).
    """
    snapshots: List[Dict[str, Any]] = []
    total_footfall = 0
    total_harvested_j = 0.0
    total_stored_j = 0.0
    total_power_mw = 0.0
    total_active_tiles = 0
    total_tiles_installed = sum(z.total_tiles for z in MALL_ZONES)

    for zone in MALL_ZONES:
        z_df = mall_df[mall_df["zone_id"] == zone.zone_id].copy() if not mall_df.empty else pd.DataFrame()
        if z_df.empty:
            snapshots.append(
                {
                    "zone_id": zone.zone_id,
                    "zone_name": zone.name,
                    "short_code": zone.short_code,
                    "node_id": zone.default_node_id,
                    "total_tiles": zone.total_tiles,
                    "active_tiles_count": 0,
                    "active_tile_nums": [],
                    "total_footfall": 0,
                    "recent_footfall": 0,
                    "rate_per_min": 0.0,
                    "density_label": "NO DATA",
                    "ml_confidence": 0.0,
                    "peak_period": "—",
                    "peak_steps": 0,
                    "generated_voltage": 0.0,
                    "rectified_voltage": 0.0,
                    "capacitor_voltage": 0.0,
                    "stored_energy_j": 0.0,
                    "stored_energy_mj": 0.0,
                    "harvested_energy_j": 0.0,
                    "harvested_energy_mj": 0.0,
                    "power_mw": 0.0,
                    "source": "DISCONNECTED",
                    "last_timestamp": "—",
                }
            )
            continue

        z_df = z_df.sort_values("timestamp").reset_index(drop=True)
        latest = z_df.iloc[-1]
        latest_ts = pd.to_datetime(latest["timestamp"])
        cutoff = latest_ts - pd.Timedelta(seconds=window_seconds)
        recent_df = z_df[pd.to_datetime(z_df["timestamp"]) >= cutoff]

        recent_steps = int(recent_df["ir_steps"].sum())
        observed_span = (latest_ts - pd.to_datetime(z_df["timestamp"].min())).total_seconds()
        effective_sec = min(float(window_seconds), max(10.0, observed_span))
        rate_per_min = round(recent_steps * (60.0 / effective_sec), 1)

        ml_df = _to_ml_frame(z_df)
        pred = predict_crowd_density(ml_df, ml_bundle, window_seconds=window_seconds)
        _, peaks_df = analyze_intervals_and_peaks(ml_df, ml_bundle, freq="1min")
        if not peaks_df.empty:
            top_peak = peaks_df.iloc[0]
            peak_period = pd.to_datetime(top_peak["timestamp"]).strftime("%H:%M")
            peak_steps = int(top_peak["total_steps"])
        else:
            peak_period = "—"
            peak_steps = 0

        cap_series = pd.to_numeric(z_df["capacitor_voltage"], errors="coerce").fillna(0.0).clip(lower=0.0)
        energy_series_j = 0.5 * float(capacitance_farads) * (cap_series.to_numpy(dtype=float) ** 2)
        if len(energy_series_j) > 1:
            harvested_j = float(energy_series_j[0] + np.sum(np.maximum(0.0, np.diff(energy_series_j))))
        else:
            harvested_j = float(energy_series_j[0])

        stored_j = calculate_stored_energy(capacitance_farads, float(latest["capacitor_voltage"]))
        raw_tiles = str(latest.get("active_tile_ids", "")).strip()
        active_tile_nums = [int(x) for x in raw_tiles.split("|") if x.strip().isdigit()]

        cum_footfall = int(latest["cumulative_footfall"])
        power_mw = float(latest["power_mw"])

        total_footfall += cum_footfall
        total_harvested_j += harvested_j
        total_stored_j += stored_j
        total_power_mw += power_mw
        total_active_tiles += len(active_tile_nums)

        snapshots.append(
            {
                "zone_id": zone.zone_id,
                "zone_name": zone.name,
                "short_code": zone.short_code,
                "node_id": zone.default_node_id,
                "total_tiles": zone.total_tiles,
                "active_tiles_count": len(active_tile_nums),
                "active_tile_nums": active_tile_nums,
                "total_footfall": cum_footfall,
                "recent_footfall": recent_steps,
                "rate_per_min": rate_per_min,
                "density_label": pred.label,
                "ml_confidence": pred.confidence,
                "peak_period": peak_period,
                "peak_steps": peak_steps,
                "generated_voltage": float(latest["voltage"]),
                "rectified_voltage": float(latest["rectified_voltage"]),
                "capacitor_voltage": float(latest["capacitor_voltage"]),
                "stored_energy_j": stored_j,
                "stored_energy_mj": stored_j * 1000.0,
                "harvested_energy_j": harvested_j,
                "harvested_energy_mj": harvested_j * 1000.0,
                "power_mw": power_mw,
                "source": str(latest["source"]),
                "last_timestamp": latest_ts.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )

    # Calculate percentage energy contributions
    denom_j = total_harvested_j if total_harvested_j > 0 else 1.0
    for snap in snapshots:
        snap["energy_share_pct"] = round((snap["harvested_energy_j"] / denom_j) * 100.0, 1)

    totals = {
        "total_footfall": total_footfall,
        "total_harvested_j": total_harvested_j,
        "total_harvested_mj": total_harvested_j * 1000.0,
        "total_stored_j": total_stored_j,
        "total_stored_mj": total_stored_j * 1000.0,
        "total_power_mw": round(total_power_mw, 3),
        "total_active_tiles": total_active_tiles,
        "total_tiles_installed": total_tiles_installed,
    }
    return snapshots, totals


def compute_mall_energy_timeseries(
    mall_df: pd.DataFrame,
    capacitance_farads: float,
    tail_ticks: int = 80,
) -> pd.DataFrame:
    """
    Build time-series dataframe of stored capacitor energy (mJ) per zone and
    total mall energy over time for line-chart comparisons.
    """
    if mall_df.empty:
        return pd.DataFrame()

    work = mall_df.copy()
    work["timestamp_min"] = pd.to_datetime(work["timestamp"]).dt.floor("15s")
    work["energy_mj"] = (
        0.5
        * float(capacitance_farads)
        * (pd.to_numeric(work["capacitor_voltage"], errors="coerce").fillna(0.0).clip(lower=0.0) ** 2)
        * 1000.0
    )
    pivoted = (
        work.pivot_table(
            index="timestamp_min",
            columns="zone_name",
            values="energy_mj",
            aggfunc="mean",
        )
        .sort_index()
        .ffill()
        .fillna(0.0)
        .tail(tail_ticks)
    )
    pivoted["Total Mall Energy"] = pivoted.sum(axis=1)
    return pivoted.reset_index()


def clear_mall_history(
    csv_path: Path = MALL_CSV_PATH,
    source_filter: Optional[str] = None,
) -> pd.DataFrame:
    """Clear all mall rows or only rows matching a given source ('SIMULATED'/'HARDWARE')."""
    if source_filter is None:
        empty = pd.DataFrame(columns=MALL_CSV_COLUMNS)
        save_mall_history(empty, csv_path)
        return empty

    df = load_mall_history(csv_path)
    if df.empty:
        return df
    kept = df[df["source"] != source_filter.upper()].reset_index(drop=True)
    if not kept.empty:
        kept["cumulative_footfall"] = kept.groupby("zone_id")["ir_steps"].cumsum()
    save_mall_history(kept, csv_path)
    return kept
