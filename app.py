"""
app.py
------
SMART FLOORING — Mall Intelligence System
Commercial Building Management & Piezoelectric Infrastructure Monitoring Dashboard

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_processor import (
    DEFAULT_CSV_PATH,
    SIMULATION_SCENARIOS,
    append_readings,
    clear_history,
    export_csv_bytes,
    generate_simulated_reading,
    get_recent_activity,
    get_section_metrics,
    load_history,
    recalculate_stored_energy,
    seed_initial_sample_history,
)
from energy_monitor import (
    compute_energy_metrics,
    compute_energy_series,
    convert_capacitance_to_farads,
    format_energy_auto,
)
try:
    from esp32_serial import (
        COMMON_BAUDRATES,
        DEFAULT_BAUDRATE,
        ESP32SerialManager,
        SERIAL_AVAILABLE,
        list_available_ports,
    )
except Exception:
    COMMON_BAUDRATES = [9600, 115200]
    DEFAULT_BAUDRATE = 115200
    SERIAL_AVAILABLE = False

    def list_available_ports() -> list:
        return []

    class ESP32SerialManager:  # type: ignore[no-redef]
        def start(self, *_args: Any, **_kwargs: Any) -> tuple[bool, str]:
            return False, "Serial communication unavailable in cloud environment."

        def stop(self) -> None:
            pass

        def drain_readings(self) -> list:
            return []

        def get_status(self) -> Dict[str, Any]:
            return {
                "connected": False,
                "port": "",
                "baudrate": DEFAULT_BAUDRATE,
                "packets_received": 0,
                "parse_errors": 0,
                "last_error": "",
                "last_packet_time": "",
                "last_raw_line": "",
                "queued_count": 0,
            }
from mall_floor import (
    MALL_CROWD_COLORS,
    MALL_CSV_PATH,
    MALL_ZONES,
    ZONE_BY_ID,
    append_mall_readings,
    clear_mall_history,
    compute_mall_energy_timeseries,
    compute_zone_snapshots,
    convert_hardware_packets_to_mall_events,
    generate_mall_simulation_tick,
    get_zone_tile_coordinates,
    load_mall_history,
    recalculate_mall_energy,
    seed_mall_history,
)
from ml_model import (
    DEFAULT_MODEL_PATH,
    load_or_train_model,
    predict_crowd_density,
)


# ---------------------------------------------------------------------------
# Page Configuration & Smart-Building BMS Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Smart Flooring | Mall Intelligence System",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

FONT_STACK = "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"

PAGE_DESCRIPTIONS = {
    "mall_floor": "Architectural digital twin, real-time zone occupancy status, and tile-level energy telemetry.",
    "section_crowd": "Dual-section IR footfall tracking, peak activity windows, and comparative traffic analysis.",
    "piezo_energy": "Voltage conditioning, capacitor storage (E = ½CV²), power transfer, and zone energy yields.",
    "mall_emergency": "Facility-wide high-density crowd threshold monitoring and real-time zone surge indicators.",
}

NAV_ITEMS = [
    ("mall_floor", "Mall Floor Intelligence"),
    ("section_crowd", "Section-wise Crowd Monitoring"),
    ("piezo_energy", "Piezoelectric Energy Monitoring"),
    ("mall_emergency", "Mall Emergency Monitoring"),
]
NAV_TITLES = {pid: title for pid, title in NAV_ITEMS}

CUSTOM_CSS = """
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap">
<style>
    /* Lock light theme permanently & prevent dark/light mode flashing */
    :root,
    html,
    body,
    .stApp,
    [data-testid="stApp"],
    [data-testid="stAppViewContainer"],
    [data-testid="stAppViewContainer"] > section,
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"],
    section.main {
        color-scheme: light !important;
        --primary-color: #26745A !important;
        --background-color: #F3F5F2 !important;
        --secondary-background-color: #FFFFFF !important;
        --text-color: #26332E !important;
        background-color: #F3F5F2 !important;
        color: #26332E !important;
    }

    /* Disable all CSS animations, transitions, and stale-element dimming during reruns */
    *,
    *::before,
    *::after {
        transition: none !important;
        animation: none !important;
    }
    [data-stale="true"],
    [data-stale="true"] * {
        opacity: 1 !important;
        transition: none !important;
    }
    [data-testid="stSkeleton"] {
        display: none !important;
    }

    /* Global BMS light palette */
    html, body, .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
        color: #26332E;
    }
    [data-testid="stMain"] [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
        color: #26332E;
    }
    .block-container {
        padding-top: 1.35rem;
        padding-bottom: 1.75rem;
        max-width: 1440px;
    }
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
        font-weight: 600 !important;
        color: #26332E !important;
        letter-spacing: -0.01em;
    }

    /* Lock light surfaces for native widgets in main content */
    [data-testid="stMain"] [data-testid="stExpander"],
    [data-testid="stMain"] [data-testid="stMetric"],
    [data-testid="stMain"] [data-testid="stPlotlyChart"],
    [data-testid="stMain"] [data-testid="stDataFrame"] {
        background-color: #FFFFFF !important;
        color: #26332E !important;
    }
    [data-testid="stMain"] [data-baseweb="select"] > div,
    [data-testid="stMain"] [data-baseweb="input"] > div {
        background-color: #FFFFFF !important;
        color: #26332E !important;
        border-color: #E3E9E4 !important;
    }

    /* Hide Streamlit Deploy button, 3-dot menu & top toolbar clutter */
    #MainMenu,
    [data-testid="stMainMenu"],
    [data-testid="stDeployButton"],
    [data-testid="stAppDeployButton"],
    .stDeployButton,
    [data-testid="stToolbarActions"],
    [data-testid="stToolbar"],
    [data-testid="stStatusWidget"],
    [data-testid="stDecoration"] {
        display: none !important;
        visibility: hidden !important;
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
        box-shadow: none !important;
    }

    /* Deep Forest Green Sidebar (#142D27) */
    section[data-testid="stSidebar"],
    section[data-testid="stSidebar"] > div,
    [data-testid="stSidebarContent"],
    [data-testid="stSidebarUserContent"] {
        background-color: #142D27 !important;
        border-right: 1px solid #1E4037;
    }
    section[data-testid="stSidebar"] * {
        color: #E3ECE8;
    }
    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.35rem 0.25rem 1.05rem 0.25rem;
        margin-bottom: 0.85rem;
        border-bottom: 1px solid rgba(227, 233, 228, 0.14);
    }
    .sidebar-logo {
        width: 36px;
        height: 36px;
        border-radius: 8px;
        background: rgba(38, 116, 90, 0.32);
        border: 1px solid rgba(119, 175, 152, 0.45);
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .sidebar-brand-title {
        font-size: 0.92rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        color: #FFFFFF !important;
        line-height: 1.2;
    }
    .sidebar-brand-sub {
        font-size: 0.74rem;
        font-weight: 400;
        color: #9EB3AA !important;
        margin-top: 2px;
    }

    /* Sidebar 4-item button navigation (zero animations/transitions) */
    section[data-testid="stSidebar"] [data-testid="stButton"] button {
        width: 100% !important;
        justify-content: flex-start !important;
        text-align: left !important;
        padding: 0.65rem 0.85rem !important;
        border-radius: 8px !important;
        font-size: 0.88rem !important;
        line-height: 1.3 !important;
        box-shadow: none !important;
        transition: none !important;
        animation: none !important;
        transform: none !important;
        gap: 0.65rem !important;
    }
    section[data-testid="stSidebar"] [data-testid="stButton"] button:hover,
    section[data-testid="stSidebar"] [data-testid="stButton"] button:focus,
    section[data-testid="stSidebar"] [data-testid="stButton"] button:active {
        transition: none !important;
        animation: none !important;
        transform: none !important;
        box-shadow: none !important;
    }
    /* Selected navigation item: #26745A background, bold #FFFFFF text */
    section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"],
    section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"]:hover,
    section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"]:focus,
    section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"]:active,
    section[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="baseButton-primary"],
    section[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="baseButton-primary"]:hover,
    section[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"],
    section[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover {
        background-color: #26745A !important;
        border: 1px solid #26745A !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] *,
    section[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="baseButton-primary"] *,
    section[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"] * {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }
    /* Unselected navigation items: transparent background, #FFFFFF text */
    section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"],
    section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"]:hover,
    section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"]:focus,
    section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"]:active,
    section[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="baseButton-secondary"],
    section[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="baseButton-secondary"]:hover,
    section[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-secondary"],
    section[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-secondary"]:hover {
        background-color: transparent !important;
        border: 1px solid transparent !important;
        color: #FFFFFF !important;
        font-weight: 400 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"] *,
    section[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="baseButton-secondary"] *,
    section[data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-secondary"] * {
        color: #FFFFFF !important;
        font-weight: 400 !important;
    }
    /* Crisp static 16px SVG line icons on sidebar buttons */
    section[data-testid="stSidebar"] [data-testid="stButton"] button::before {
        content: "";
        width: 16px;
        height: 16px;
        flex-shrink: 0;
        background-color: #FFFFFF;
        -webkit-mask-size: contain;
        mask-size: contain;
        -webkit-mask-repeat: no-repeat;
        mask-repeat: no-repeat;
        -webkit-mask-position: center;
        mask-position: center;
    }
    section[data-testid="stSidebar"] div[data-testid="element-container"]:nth-of-type(2) button::before {
        -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' fill='none' viewBox='0 0 24 24' stroke='black' stroke-width='1.8'%3E%3Cpath stroke-linecap='round' stroke-linejoin='round' d='M3.75 6A2.25 2.25 0 0 1 6 3.75h4.5v6.75H3.75V6Zm0 7.5h6.75v6.75H6A2.25 2.25 0 0 1 3.75 18v-4.5Zm9.75-9.75H18A2.25 2.25 0 0 1 20.25 6v4.5h-6.75V3.75Zm0 9.75h6.75V18A2.25 2.25 0 0 1 18 20.25h-4.5V13.5Z'/%3E%3C/svg%3E");
        mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' fill='none' viewBox='0 0 24 24' stroke='black' stroke-width='1.8'%3E%3Cpath stroke-linecap='round' stroke-linejoin='round' d='M3.75 6A2.25 2.25 0 0 1 6 3.75h4.5v6.75H3.75V6Zm0 7.5h6.75v6.75H6A2.25 2.25 0 0 1 3.75 18v-4.5Zm9.75-9.75H18A2.25 2.25 0 0 1 20.25 6v4.5h-6.75V3.75Zm0 9.75h6.75V18A2.25 2.25 0 0 1 18 20.25h-4.5V13.5Z'/%3E%3C/svg%3E");
    }
    section[data-testid="stSidebar"] div[data-testid="element-container"]:nth-of-type(3) button::before {
        -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' fill='none' viewBox='0 0 24 24' stroke='black' stroke-width='1.8'%3E%3Cpath stroke-linecap='round' stroke-linejoin='round' d='M15 19.128a9.38 9.38 0 0 0 2.625.372 9.337 9.337 0 0 0 4.121-.952 4.125 4.125 0 0 0-7.533-2.493M15 19.128v-.003c0-1.113-.285-2.16-.786-3.07M15 19.128v.106A12.318 12.318 0 0 1 8.624 21c-2.331 0-4.512-.645-6.374-1.766l-.001-.109a6.375 6.375 0 0 1 11.964-3.07M12 6.375a3.375 3.375 0 1 1-6.75 0 3.375 3.375 0 0 1 6.75 0Zm8.25 2.25a2.625 2.625 0 1 1-5.25 0 2.625 2.625 0 0 1 5.25 0Z'/%3E%3C/svg%3E");
        mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' fill='none' viewBox='0 0 24 24' stroke='black' stroke-width='1.8'%3E%3Cpath stroke-linecap='round' stroke-linejoin='round' d='M15 19.128a9.38 9.38 0 0 0 2.625.372 9.337 9.337 0 0 0 4.121-.952 4.125 4.125 0 0 0-7.533-2.493M15 19.128v-.003c0-1.113-.285-2.16-.786-3.07M15 19.128v.106A12.318 12.318 0 0 1 8.624 21c-2.331 0-4.512-.645-6.374-1.766l-.001-.109a6.375 6.375 0 0 1 11.964-3.07M12 6.375a3.375 3.375 0 1 1-6.75 0 3.375 3.375 0 0 1 6.75 0Zm8.25 2.25a2.625 2.625 0 1 1-5.25 0 2.625 2.625 0 0 1 5.25 0Z'/%3E%3C/svg%3E");
    }
    section[data-testid="stSidebar"] div[data-testid="element-container"]:nth-of-type(4) button::before {
        -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' fill='none' viewBox='0 0 24 24' stroke='black' stroke-width='1.8'%3E%3Cpath stroke-linecap='round' stroke-linejoin='round' d='m3.75 13.5 10.5-11.25L12 10.5h8.25L9.75 21.75 12 13.5H3.75Z'/%3E%3C/svg%3E");
        mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' fill='none' viewBox='0 0 24 24' stroke='black' stroke-width='1.8'%3E%3Cpath stroke-linecap='round' stroke-linejoin='round' d='m3.75 13.5 10.5-11.25L12 10.5h8.25L9.75 21.75 12 13.5H3.75Z'/%3E%3C/svg%3E");
    }
    section[data-testid="stSidebar"] div[data-testid="element-container"]:nth-of-type(5) button::before {
        -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' fill='none' viewBox='0 0 24 24' stroke='black' stroke-width='1.8'%3E%3Cpath stroke-linecap='round' stroke-linejoin='round' d='M12 9v3.75m0 3.75h.008v.008H12v-.008Zm-7.5 1.125c0 1.036.84 1.875 1.875 1.875h11.25c1.035 0 1.875-.84 1.875-1.875a1.875 1.875 0 0 0-.23-.9L13.645 4.8a1.875 1.875 0 0 0-3.29 0L4.73 16.725a1.875 1.875 0 0 0-.23.9Z'/%3E%3C/svg%3E");
        mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' fill='none' viewBox='0 0 24 24' stroke='black' stroke-width='1.8'%3E%3Cpath stroke-linecap='round' stroke-linejoin='round' d='M12 9v3.75m0 3.75h.008v.008H12v-.008Zm-7.5 1.125c0 1.036.84 1.875 1.875 1.875h11.25c1.035 0 1.875-.84 1.875-1.875a1.875 1.875 0 0 0-.23-.9L13.645 4.8a1.875 1.875 0 0 0-3.29 0L4.73 16.725a1.875 1.875 0 0 0-.23.9Z'/%3E%3C/svg%3E");
    }

    /* Top BMS Page Header Card */
    .bms-header {
        background: #FFFFFF;
        border: 1px solid #E3E9E4;
        border-radius: 10px;
        padding: 1rem 1.35rem;
        margin-bottom: 0.9rem;
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
    }
    .bms-header-title {
        font-size: 1.35rem;
        font-weight: 600;
        color: #26332E;
        margin: 0;
        line-height: 1.25;
    }
    .bms-header-sub {
        font-size: 0.85rem;
        color: #77847D;
        margin-top: 0.2rem;
    }
    .bms-header-meta {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.55rem;
    }

    /* Status Pills */
    .pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.25rem 0.68rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        border: 1px solid #E3E9E4;
        background: #F3F5F2;
        color: #26332E;
    }
    .pill-hw {
        background: #E9F3EE;
        color: #1E5C47;
        border-color: #B7D8C8;
    }
    .pill-sim {
        background: #FBF4E6;
        color: #8C6118;
        border-color: #EBD2A0;
    }
    .pill-off {
        background: #EEF1EE;
        color: #526059;
        border-color: #D6DDD8;
    }
    .pill-low {
        background: #E9F3EE;
        color: #26745A;
        border-color: #B7D8C8;
    }
    .pill-mod {
        background: #FBF4E6;
        color: #B27B20;
        border-color: #EBD2A0;
    }
    .pill-high {
        background: #FAEDED;
        color: #C64B45;
        border-color: #E8BCBA;
    }
    .meta-time {
        font-size: 0.76rem;
        color: #77847D;
    }

    /* Compact Rounded Metric Cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E3E9E4;
        border-top: 3px solid var(--accent, #26745A);
        border-radius: 10px;
        padding: 0.82rem 0.95rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.73rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #77847D;
        font-weight: 600;
        margin-bottom: 0.28rem;
    }
    .kpi-value {
        font-size: 1.42rem;
        font-weight: 600;
        color: #26332E;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.76rem;
        color: #77847D;
        margin-top: 0.28rem;
    }

    /* Section Card Wrapper */
    .bms-card {
        background: #FFFFFF;
        border: 1px solid #E3E9E4;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
    }
    .section-heading {
        font-size: 0.96rem;
        font-weight: 600;
        color: #26332E;
        margin: 0 0 0.55rem 0;
    }

    /* Alert & Notice Banners */
    .emergency-alert {
        background: #FAEDED;
        border: 1px solid #E8BCBA;
        border-left: 4px solid #C64B45;
        border-radius: 10px;
        padding: 0.85rem 1.05rem;
        margin-bottom: 0.85rem;
        color: #7C2B27;
    }
    .safe-alert {
        background: #E9F3EE;
        border: 1px solid #B7D8C8;
        border-left: 4px solid #26745A;
        border-radius: 10px;
        padding: 0.85rem 1.05rem;
        margin-bottom: 0.85rem;
        color: #1E5C47;
    }
    .disclaimer-box {
        background: #FFFFFF;
        border: 1px solid #E3E9E4;
        border-left: 4px solid #527568;
        border-radius: 10px;
        padding: 0.78rem 1rem;
        font-size: 0.82rem;
        color: #526059;
        margin-top: 0.75rem;
    }
    .sim-strip {
        background: #FBF4E6;
        border: 1px solid #EBD2A0;
        border-radius: 8px;
        padding: 0.55rem 0.9rem;
        font-size: 0.81rem;
        color: #8C6118;
        margin-bottom: 0.85rem;
    }

    /* Smart Floor Tile Matrix */
    .tile-grid {
        display: grid;
        grid-template-columns: repeat(auto-fill, minmax(70px, 1fr));
        gap: 0.4rem;
        margin-top: 0.45rem;
        margin-bottom: 0.55rem;
    }
    .tile-cell {
        border-radius: 6px;
        padding: 0.36rem 0.28rem;
        text-align: center;
        font-size: 0.71rem;
        border: 1px solid #E3E9E4;
    }
    .tile-active {
        background: #E9F3EE;
        border: 1.5px solid #26745A;
        color: #1E5C47;
        font-weight: 600;
    }
    .tile-idle {
        background: #F8FAF8;
        border: 1px solid #E3E9E4;
        color: #77847D;
    }
    .zone-badge {
        display: inline-block;
        padding: 0.16rem 0.55rem;
        border-radius: 999px;
        font-size: 0.73rem;
        font-weight: 600;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Resources & Session State Initialization
# ---------------------------------------------------------------------------
@st.cache_resource
def get_serial_manager() -> ESP32SerialManager:
    """Persist one thread-safe ESP32SerialManager across Streamlit reruns."""
    return ESP32SerialManager()


@st.cache_resource
def get_ml_bundle() -> Dict[str, Any]:
    """Load internal density classifier bundle once per process."""
    return load_or_train_model(DEFAULT_MODEL_PATH)


def init_session_state() -> None:
    """Initialize persistent dataframes, deduplication sets, and UI defaults."""
    if "sensor_df" not in st.session_state:
        df = load_history(DEFAULT_CSV_PATH)
        if df.empty:
            df = seed_initial_sample_history(DEFAULT_CSV_PATH, capacitance_farads=4700e-6, minutes=20)
        st.session_state.sensor_df = df

    if "seen_seq_ids" not in st.session_state:
        st.session_state.seen_seq_ids = set()

    if "last_hw_counters" not in st.session_state:
        st.session_state.last_hw_counters = {"a": None, "b": None}

    if "serial_feedback" not in st.session_state:
        st.session_state.serial_feedback = ""

    if "last_ingest_count" not in st.session_state:
        st.session_state.last_ingest_count = 0

    if "mall_df" not in st.session_state:
        mdf = load_mall_history(MALL_CSV_PATH)
        if mdf.empty:
            mdf = seed_mall_history(MALL_CSV_PATH, capacitance_farads=4700e-6, minutes=20)
        st.session_state.mall_df = mdf

    if "seen_mall_seq_ids" not in st.session_state:
        st.session_state.seen_mall_seq_ids = set()

    if "selected_mall_zone" not in st.session_state:
        st.session_state.selected_mall_zone = "main_entrance"

    if "active_page" not in st.session_state or st.session_state.active_page not in NAV_TITLES:
        st.session_state.active_page = "mall_floor"


def set_active_page(page_id: str) -> None:
    """Update active page identifier in session state without resetting telemetry."""
    st.session_state.active_page = page_id


init_session_state()
serial_manager = get_serial_manager()


# ---------------------------------------------------------------------------
# UI & Visualization Helpers
# ---------------------------------------------------------------------------
def render_kpi_card(label: str, value: str, subtext: str, accent: str = "#26745A") -> str:
    return (
        f'<div class="kpi-card" style="--accent: {accent};">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{subtext}</div>'
        f"</div>"
    )


def apply_bms_plotly_layout(fig: go.Figure, height: int = 320, title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(family=FONT_STACK, size=13, color="#26332E"), x=0.01)
        if title
        else None,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=16, r=16, t=42 if title else 18, b=18),
        font=dict(family=FONT_STACK, color="#26332E", size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0)",
            font=dict(family=FONT_STACK, size=11, color="#526059"),
        ),
        xaxis=dict(gridcolor="#EEF2EE", linecolor="#E3E9E4", zerolinecolor="#E3E9E4"),
        yaxis=dict(gridcolor="#EEF2EE", linecolor="#E3E9E4", zerolinecolor="#E3E9E4"),
    )
    return fig


def render_section_comparison_bar(section_metrics: Dict[str, Any], key: str, height: int = 320) -> None:
    sections = ["Section A", "Section B"]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Cumulative Footfall",
            x=sections,
            y=[section_metrics["section_a_total"], section_metrics["section_b_total"]],
            marker_color=["#26745A", "#527568"],
            text=[section_metrics["section_a_total"], section_metrics["section_b_total"]],
            textposition="auto",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Recent Activity (60s)",
            x=sections,
            y=[section_metrics["recent_a"], section_metrics["recent_b"]],
            marker_color=["#6AA891", "#9EB3AA"],
            text=[section_metrics["recent_a"], section_metrics["recent_b"]],
            textposition="auto",
        )
    )
    fig.update_layout(barmode="group")
    apply_bms_plotly_layout(fig, height=height, title="Section A vs Section B Footfall Comparison")
    fig.update_yaxes(title_text="Footfall Count")
    st.plotly_chart(fig, use_container_width=True, key=key)


def render_voltage_chart(df: pd.DataFrame, key: str, height: int = 320, tail_n: int = 100) -> None:
    if df.empty:
        st.info("No voltage readings recorded yet.")
        return
    view = df.tail(tail_n).copy()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=view["timestamp"],
            y=view["voltage"],
            name="Generated Voltage (V)",
            mode="lines",
            line=dict(color="#142D27", width=2.1),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=view["timestamp"],
            y=view["rectified_voltage"],
            name="Rectified Voltage (V)",
            mode="lines",
            line=dict(color="#26745A", width=2.1),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=view["timestamp"],
            y=view["capacitor_voltage"],
            name="Capacitor Voltage (V)",
            mode="lines",
            line=dict(color="#D99A35", width=2.2),
            fill="tozeroy",
            fillcolor="rgba(217, 154, 53, 0.08)",
        )
    )
    apply_bms_plotly_layout(fig, height=height, title="Piezoelectric Voltage History")
    fig.update_yaxes(title_text="Voltage (V)")
    st.plotly_chart(fig, use_container_width=True, key=key)


def render_energy_history_chart(
    df: pd.DataFrame,
    capacitance_farads: float,
    key: str,
    height: int = 310,
    tail_n: int = 120,
) -> None:
    if df.empty:
        st.info("No energy history available yet.")
        return
    view = df.tail(tail_n).copy()
    energy_mj = compute_energy_series(view, capacitance_farads) * 1000.0
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=view["timestamp"],
            y=energy_mj,
            name="Stored Capacitor Energy (mJ)",
            marker_color="#26745A",
        )
    )
    apply_bms_plotly_layout(fig, height=height, title="Stored Capacitor Energy Generation (E = ½CV²)")
    fig.update_yaxes(title_text="Energy (mJ)")
    st.plotly_chart(fig, use_container_width=True, key=key)


def render_mall_floor_plan(
    snapshots: List[Dict[str, Any]],
    selected_zone_id: str,
    key: str,
    height: int = 470,
) -> None:
    """
    Render an architectural top-view shopping mall CAD-style floor plan
    with retail unit partitions, central concourse, dining bays, escalators,
    entry/exit vestibules, crowd density wash, and piezoelectric tile arrays.
    """
    snap_by_id = {s["zone_id"]: s for s in snapshots}
    fig = go.Figure()

    # 1. Building exterior structural walls (double-line perimeter)
    fig.add_shape(
        type="rect",
        x0=0.4, y0=0.4, x1=99.6, y1=35.6,
        line=dict(color="#26332E", width=2.5),
        fillcolor="#FFFFFF",
        layer="below",
    )
    fig.add_shape(
        type="rect",
        x0=1.2, y0=1.2, x1=98.8, y1=34.8,
        line=dict(color="#CBD5CE", width=1),
        fillcolor="#FAFBF9",
        layer="below",
    )

    # 2. Central Concourse & Atrium Spine (walkway corridor)
    fig.add_shape(
        type="rect",
        x0=22.0, y0=16.0, x1=85.0, y1=20.0,
        line=dict(color="#E3E9E4", width=1, dash="dot"),
        fillcolor="#F3F5F2",
        layer="below",
    )
    # Central architectural atrium island
    fig.add_shape(
        type="circle",
        x0=49.5, y0=16.6, x1=54.5, y1=19.4,
        line=dict(color="#527568", width=1.4),
        fillcolor="#E9F3EE",
        layer="below",
    )

    # 3. Architectural internal features per zone (storefront bays, dining tables, escalators)
    # Shopping Zone A storefront partitions (north bays A1-A4)
    for bx in (25.0, 32.5, 40.0, 47.5):
        fig.add_shape(
            type="rect",
            x0=bx, y0=29.2, x1=bx + 7.5, y1=34.0,
            line=dict(color="#CFD8D1", width=1),
            fillcolor="#F7F9F7",
            layer="below",
        )
    # Shopping Zone B storefront partitions (south bays B1-B4)
    for bx in (25.0, 32.5, 40.0, 47.5):
        fig.add_shape(
            type="rect",
            x0=bx, y0=2.0, x1=bx + 7.5, y1=6.8,
            line=dict(color="#CFD8D1", width=1),
            fillcolor="#F7F9F7",
            layer="below",
        )
    # Food Court service counter & dining table clusters
    fig.add_shape(
        type="rect",
        x0=58.5, y0=30.5, x1=81.5, y1=33.8,
        line=dict(color="#CFD8D1", width=1),
        fillcolor="#F1F4F1",
        layer="below",
    )
    for tx in (61.5, 68.5, 75.5):
        for ty in (26.8, 28.6):
            fig.add_shape(
                type="circle",
                x0=tx, y0=ty, x1=tx + 2.2, y1=ty + 1.3,
                line=dict(color="#CBD5CE", width=1),
                fillcolor="#FFFFFF",
                layer="below",
            )
    # Escalator step treads in Escalator Area
    for ex in range(61, 80, 2):
        fig.add_shape(
            type="line",
            x0=float(ex), y0=3.2, x1=float(ex), y1=5.5,
            line=dict(color="#77847D", width=1.1),
            layer="below",
        )
    # Entrance & Exit vestibule gate lines
    for gy in (10.0, 18.0, 26.0):
        fig.add_shape(
            type="line",
            x0=1.2, y0=gy, x1=4.2, y1=gy,
            line=dict(color="#527568", width=1.5),
            layer="below",
        )
        fig.add_shape(
            type="line",
            x0=95.8, y0=gy, x1=98.8, y1=gy,
            line=dict(color="#527568", width=1.5),
            layer="below",
        )

    hover_x, hover_y, hover_text, marker_colors = [], [], [], []

    # 4. Draw each zone crowd-density overlay & piezoelectric smart tile array
    for idx, zone in enumerate(MALL_ZONES, start=1):
        snap = snap_by_id[zone.zone_id]
        density = snap["density_label"]
        palette = MALL_CROWD_COLORS.get(density, MALL_CROWD_COLORS["NO DATA"])
        is_selected = zone.zone_id == selected_zone_id

        fig.add_shape(
            type="rect",
            x0=zone.x0, y0=zone.y0, x1=zone.x1, y1=zone.y1,
            fillcolor=palette["fill"],
            line=dict(
                color="#142D27" if is_selected else palette["hex"],
                width=2.6 if is_selected else 1.4,
            ),
            layer="below",
        )

        # Smart floor tiles inside walkway zones
        active_set = set(snap["active_tile_nums"])
        for tile in get_zone_tile_coordinates(zone):
            is_active = tile["tile_num"] in active_set
            fig.add_shape(
                type="rect",
                x0=tile["x0"], y0=tile["y0"], x1=tile["x1"], y1=tile["y1"],
                fillcolor="rgba(38, 116, 90, 0.72)" if is_active else "rgba(255, 255, 255, 0.78)",
                line=dict(
                    color="#142D27" if is_active else "#D0DBD3",
                    width=1.4 if is_active else 0.7,
                ),
            )

        # Architectural zone tag
        fig.add_annotation(
            x=zone.center_x,
            y=zone.y1 - 1.15,
            text=f"<b>Z{idx} · {zone.name.upper()}</b>",
            showarrow=False,
            font=dict(family=FONT_STACK, size=10, color=palette["text"]),
            bgcolor="rgba(255, 255, 255, 0.92)",
            bordercolor=palette["hex"],
            borderwidth=1,
            borderpad=3,
        )

        hover_x.append(zone.center_x)
        hover_y.append(zone.center_y)
        marker_colors.append(palette["hex"])
        hover_text.append(
            f"<b>{zone.name}</b> ({snap['source']})<br>"
            f"Footfall: {snap['total_footfall']:,} | Recent (60s): {snap['recent_footfall']} ({snap['rate_per_min']:.1f}/min)<br>"
            f"Crowd Status: {density}<br>"
            f"Active Piezo Tiles: {snap['active_tiles_count']} / {snap['total_tiles']}<br>"
            f"Generated V: {snap['generated_voltage']:.2f} V | Cap V: {snap['capacitor_voltage']:.2f} V<br>"
            f"Power: {snap['power_mw']:.3f} mW | Stored E: {snap['stored_energy_mj']:.2f} mJ"
        )

    fig.add_trace(
        go.Scatter(
            x=hover_x,
            y=hover_y,
            mode="markers",
            marker=dict(
                size=15,
                color=marker_colors,
                opacity=0.9,
                line=dict(color="#FFFFFF", width=2),
            ),
            text=hover_text,
            hoverinfo="text",
            showlegend=False,
        )
    )

    # Architectural flow annotations
    fig.add_annotation(
        x=52.0, y=18.0, text="ATRIUM CONCOURSE", showarrow=False,
        font=dict(family=FONT_STACK, size=9, color="#527568"),
    )
    fig.add_annotation(
        x=2.7, y=2.5, text="WEST ENTRY →", showarrow=False,
        font=dict(family=FONT_STACK, size=9, color="#26745A"),
    )
    fig.add_annotation(
        x=94.5, y=2.5, text="EAST EXIT →", showarrow=False,
        font=dict(family=FONT_STACK, size=9, color="#527568"),
    )

    fig.update_layout(
        title=dict(
            text="Ground Level Floor Plan — Architectural Zone & Piezoelectric Tile Telemetry",
            font=dict(family=FONT_STACK, size=13, color="#26332E"),
            x=0.01,
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=8, r=8, t=40, b=8),
        xaxis=dict(range=[0, 100], showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(
            range=[0, 36],
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            scaleanchor="x",
            scaleratio=1.15,
        ),
        font=dict(family=FONT_STACK, color="#26332E"),
    )
    st.plotly_chart(fig, use_container_width=True, key=key)


# ---------------------------------------------------------------------------
# Sidebar Navigation (Deep Forest Green, Logo + Title + Exact 4 Items)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-logo">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#8CE0B8" stroke-width="1.8">
                    <rect x="3" y="3" width="8" height="8" rx="1.5"/>
                    <rect x="13" y="3" width="8" height="8" rx="1.5"/>
                    <rect x="3" y="13" width="8" height="8" rx="1.5"/>
                    <path d="M17 13v8M13 17h8" stroke-linecap="round"/>
                </svg>
            </div>
            <div>
                <div class="sidebar-brand-title">SMART FLOORING</div>
                <div class="sidebar-brand-sub">Mall Intelligence System</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for page_id, page_title in NAV_ITEMS:
        is_selected = st.session_state.active_page == page_id
        st.button(
            page_title,
            key=f"nav_{page_id}",
            type="primary" if is_selected else "secondary",
            use_container_width=True,
            on_click=set_active_page,
            args=(page_id,),
        )


# ---------------------------------------------------------------------------
# System Controls (Hardware / Simulation / Capacitor / Thresholds / CSV Export)
# ---------------------------------------------------------------------------
with st.expander("System Controls: Hardware Serial, Simulation, Capacitor & CSV Export", expanded=False):
    ctrl_c1, ctrl_c2, ctrl_c3 = st.columns([1.25, 1.0, 1.0])

    with ctrl_c1:
        st.markdown("**Data Acquisition Mode**")
        data_mode = st.radio(
            "Input Source",
            options=["Simulation Mode", "ESP32 Hardware (USB Serial)"],
            index=0,
            horizontal=True,
            help="Switch between live ESP32 USB serial acquisition and local simulation.",
        )

        if data_mode == "ESP32 Hardware (USB Serial)":
            if not SERIAL_AVAILABLE:
                st.info(
                    "USB Serial hardware ports are unavailable in this cloud environment. "
                    "Switch to Simulation Mode above or run locally with an ESP32 connected."
                )
            col_p1, col_p2 = st.columns([3, 1])
            ports = list_available_ports()
            port_options = [p.device for p in ports]
            port_labels = {p.device: p.label for p in ports}

            with col_p2:
                st.write("")
                if st.button("Refresh", help="Refresh COM ports", use_container_width=True):
                    st.rerun()

            with col_p1:
                if port_options:
                    selected_port = st.selectbox(
                        "COM Port",
                        options=port_options,
                        format_func=lambda d: port_labels.get(d, d),
                    )
                else:
                    selected_port = st.text_input("COM Port (manual)", value="COM3")

            b_col1, b_col2 = st.columns(2)
            with b_col1:
                baudrate = st.selectbox(
                    "Baud Rate",
                    options=COMMON_BAUDRATES,
                    index=COMMON_BAUDRATES.index(DEFAULT_BAUDRATE),
                )
            with b_col2:
                packet_mode_label = st.selectbox(
                    "Footfall Payload Type",
                    options=["Increment / Event", "Cumulative Counter"],
                    index=0,
                )
            count_mode = "cumulative" if packet_mode_label.startswith("Cumulative") else "increment"

            b_start, b_stop = st.columns(2)
            with b_start:
                if st.button("Start Acquisition", type="primary", use_container_width=True):
                    ok, msg = serial_manager.start(selected_port, baudrate)
                    st.session_state.serial_feedback = msg
            with b_stop:
                if st.button("Stop Acquisition", use_container_width=True):
                    serial_manager.stop()
                    st.session_state.serial_feedback = "Serial acquisition stopped."

            ser_status_ctrl = serial_manager.get_status()
            if ser_status_ctrl["connected"]:
                st.success(
                    f"Connected: {ser_status_ctrl['port']} @ {ser_status_ctrl['baudrate']} baud "
                    f"(Packets: {ser_status_ctrl['packets_received']} | Errors: {ser_status_ctrl['parse_errors']})"
                )
            else:
                st.warning("Disconnected — ESP32 serial stream inactive.")
            if st.session_state.serial_feedback:
                st.caption(st.session_state.serial_feedback)
            if ser_status_ctrl["last_error"]:
                st.error(f"Serial notice: {ser_status_ctrl['last_error']}")
            sim_scenario = "Mixed Realistic"
            sim_running = False
        else:
            count_mode = "increment"
            sim_scenario = st.selectbox(
                "Simulation Scenario",
                options=list(SIMULATION_SCENARIOS.keys()),
                index=0,
            )
            st.caption(SIMULATION_SCENARIOS[sim_scenario]["description"])
            sim_running = st.toggle("Run Live Simulation Stream", value=True)
            if serial_manager.get_status()["connected"]:
                serial_manager.stop()

    with ctrl_c2:
        st.markdown("**Capacitor Parameters (E = ½CV²)**")
        cap_c1, cap_c2 = st.columns([2, 1])
        with cap_c1:
            cap_value = st.number_input(
                "Capacitance (C)",
                min_value=1.0,
                max_value=100000.0,
                value=4700.0,
                step=100.0,
            )
        with cap_c2:
            cap_unit = st.selectbox("Unit", options=["µF", "mF", "F"], index=0)

        max_cap_voltage = st.number_input(
            "Rated Max Capacitor (V)",
            min_value=1.0,
            max_value=50.0,
            value=5.5,
            step=0.5,
        )
        capacitance_farads = convert_capacitance_to_farads(cap_value, cap_unit)

        st.markdown("**Data Export & Maintenance**")
        exp_c1, exp_c2 = st.columns(2)
        with exp_c1:
            st.download_button(
                label="Download Section CSV",
                data=export_csv_bytes(st.session_state.sensor_df),
                file_name=f"smart_flooring_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with exp_c2:
            st.download_button(
                label="Download Mall CSV",
                data=export_csv_bytes(st.session_state.mall_df),
                file_name=f"mall_floor_zones_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        clr_c1, clr_c2 = st.columns(2)
        with clr_c1:
            if st.button("Clear Simulated Data", use_container_width=True):
                st.session_state.sensor_df = clear_history(DEFAULT_CSV_PATH, source_filter="SIMULATED")
                st.session_state.mall_df = clear_mall_history(MALL_CSV_PATH, source_filter="SIMULATED")
                st.rerun()
        with clr_c2:
            if st.button("Reset All Logs", use_container_width=True):
                st.session_state.sensor_df = clear_history(DEFAULT_CSV_PATH, source_filter=None)
                st.session_state.mall_df = clear_mall_history(MALL_CSV_PATH, source_filter=None)
                st.session_state.seen_seq_ids.clear()
                st.session_state.seen_mall_seq_ids.clear()
                st.session_state.last_hw_counters = {"a": None, "b": None}
                st.rerun()

    with ctrl_c3:
        st.markdown("**Sampling & Alert Thresholds**")
        auto_refresh = st.toggle("Auto-Refresh Live View", value=True)
        refresh_seconds = st.select_slider(
            "Update Interval (sec)",
            options=[1.0, 2.0, 3.0, 5.0],
            value=2.0,
        )
        high_density_threshold = st.slider(
            "High-Density Warning Threshold (steps/min)",
            min_value=10,
            max_value=60,
            value=22,
            step=2,
        )


# ---------------------------------------------------------------------------
# Live Data Ingestion + Fragment Rendering
# ---------------------------------------------------------------------------
run_every_interval = refresh_seconds if auto_refresh else None


@st.fragment(run_every=run_every_interval)
def render_live_dashboard() -> None:
    df: pd.DataFrame = st.session_state.sensor_df
    mall_df: pd.DataFrame = st.session_state.mall_df
    ser_status = serial_manager.get_status()
    ml_bundle = get_ml_bundle()

    # 1. Ingest new readings once per refresh tick (strict deduplication)
    new_count = 0
    if data_mode == "ESP32 Hardware (USB Serial)":
        hw_readings = serial_manager.drain_readings()
        if hw_readings:
            df, new_count = append_readings(
                df,
                hw_readings,
                capacitance_farads=capacitance_farads,
                count_mode=count_mode,
                seen_seq_ids=st.session_state.seen_seq_ids,
                last_hw_counters=st.session_state.last_hw_counters,
                csv_path=DEFAULT_CSV_PATH,
            )
            mall_events = convert_hardware_packets_to_mall_events(hw_readings)
            mall_df, _ = append_mall_readings(
                mall_df,
                mall_events,
                capacitance_farads=capacitance_farads,
                seen_mall_seq_ids=st.session_state.seen_mall_seq_ids,
                csv_path=MALL_CSV_PATH,
            )
    elif sim_running:
        prev_cap = float(df["capacitor_voltage"].iloc[-1]) if not df.empty else 1.2
        sim_reading = generate_simulated_reading(
            scenario=sim_scenario,
            prev_cap_voltage=prev_cap,
        )
        df, new_count = append_readings(
            df,
            [sim_reading],
            capacitance_farads=capacitance_farads,
            count_mode="increment",
            csv_path=DEFAULT_CSV_PATH,
        )
        mall_sim_batch = generate_mall_simulation_tick(
            mall_df,
            scenario=sim_scenario,
            capacitance_farads=capacitance_farads,
            dt_seconds=float(refresh_seconds),
        )
        mall_df, _ = append_mall_readings(
            mall_df,
            mall_sim_batch,
            capacitance_farads=capacitance_farads,
            csv_path=MALL_CSV_PATH,
        )

    # Recalculate stored capacitor energy dynamically when capacitance changes
    df = recalculate_stored_energy(df, capacitance_farads)
    mall_df = recalculate_mall_energy(mall_df, capacitance_farads)
    st.session_state.sensor_df = df
    st.session_state.mall_df = mall_df
    st.session_state.last_ingest_count = new_count

    # 2. Compute telemetry summaries
    section_metrics = get_section_metrics(df, recent_window_seconds=60)
    energy_summary = compute_energy_metrics(
        df,
        capacitance_farads=capacitance_farads,
        max_capacitor_voltage=max_cap_voltage,
    )
    crowd_pred = predict_crowd_density(df, ml_bundle, window_seconds=60)
    snapshots, mall_totals = compute_zone_snapshots(
        mall_df, ml_bundle, capacitance_farads=capacitance_farads, window_seconds=60
    )
    snap_by_id = {s["zone_id"]: s for s in snapshots}

    # 3. Clean BMS Top Header (Title, Subtitle, Connection Status, Last Updated)
    if data_mode == "ESP32 Hardware (USB Serial)" and ser_status["connected"]:
        conn_pill = f'<span class="pill pill-hw">● HARDWARE CONNECTED · {ser_status["port"]}</span>'
    elif data_mode == "ESP32 Hardware (USB Serial)":
        conn_pill = '<span class="pill pill-off">○ HARDWARE DISCONNECTED</span>'
    elif sim_running:
        conn_pill = f'<span class="pill pill-sim">◈ SIMULATION MODE · {sim_scenario.upper()}</span>'
    else:
        conn_pill = '<span class="pill pill-off">❚❚ SIMULATION PAUSED</span>'

    density_cls = {
        "LOW": "pill-low",
        "MODERATE": "pill-mod",
        "HIGH": "pill-high",
    }.get(crowd_pred.label, "pill-low")
    crowd_pill = f'<span class="pill {density_cls}">CROWD: {crowd_pred.label}</span>'
    last_ts = section_metrics["last_timestamp"] or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    current_page_id = st.session_state.active_page
    current_page_title = NAV_TITLES.get(current_page_id, "Mall Floor Intelligence")
    page_sub = PAGE_DESCRIPTIONS.get(current_page_id, "")

    st.markdown(
        f"""
        <div class="bms-header">
            <div>
                <div class="bms-header-title">{current_page_title}</div>
                <div class="bms-header-sub">{page_sub}</div>
            </div>
            <div class="bms-header-meta">
                {conn_pill}
                {crowd_pill}
                <span class="meta-time">Updated: {last_ts}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if data_mode == "Simulation Mode":
        st.markdown(
            '<div class="sim-strip"><strong>Simulation Mode Active:</strong> Displaying synthetic sensor readings '
            'tagged <code>SIMULATED</code>. Open <b>System Controls</b> above to connect physical ESP32 hardware.</div>',
            unsafe_allow_html=True,
        )

    energy_val, energy_unit = format_energy_auto(energy_summary.stored_energy_joules)

    # =======================================================================
    # PAGE 1: MALL FLOOR INTELLIGENCE (DEFAULT)
    # =======================================================================
    if current_page_id == "mall_floor":
        total_e_val, total_e_unit = format_energy_auto(mall_totals["total_harvested_j"])
        stored_e_val, stored_e_unit = format_energy_auto(mall_totals["total_stored_j"])
        busiest = max(snapshots, key=lambda s: s["rate_per_min"])
        busiest_hex = MALL_CROWD_COLORS.get(busiest["density_label"], MALL_CROWD_COLORS["NO DATA"])["hex"]

        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            st.markdown(
                render_kpi_card(
                    "Total Mall Footfall",
                    f"{mall_totals['total_footfall']:,}",
                    "Cumulative count across 6 zones",
                    accent="#26745A",
                ),
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                render_kpi_card(
                    "Active Piezo Tiles",
                    f"{mall_totals['total_active_tiles']} / {mall_totals['total_tiles_installed']}",
                    "Tiles registering floor impact",
                    accent="#527568",
                ),
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                render_kpi_card(
                    "Harvested Energy",
                    f"{total_e_val:.2f} {total_e_unit}",
                    f"Stored: {stored_e_val:.2f} {stored_e_unit} (E = ½CV²)",
                    accent="#26745A",
                ),
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                render_kpi_card(
                    "Charging Power",
                    f"{mall_totals['total_power_mw']:.3f} mW",
                    "Instantaneous rate (ΔE / Δt)",
                    accent="#527568",
                ),
                unsafe_allow_html=True,
            )
        with k5:
            st.markdown(
                render_kpi_card(
                    "Peak Activity Zone",
                    busiest["zone_name"],
                    f"{busiest['rate_per_min']:.1f} steps/min · {busiest['density_label']}",
                    accent=busiest_hex,
                ),
                unsafe_allow_html=True,
            )

        st.write("")
        map_col, insp_col = st.columns([1.48, 1.0])
        with map_col:
            render_mall_floor_plan(
                snapshots,
                selected_zone_id=st.session_state.selected_mall_zone,
                key="mall_floor_plan_canvas",
                height=485,
            )
            st.caption(
                "Overlay legend: Emerald Green = Low Density (#26745A) · Amber = Moderate (#D99A35) · "
                "Red = High (#C64B45) · Filled Tile = Active Piezo Sensor."
            )

        with insp_col:
            st.markdown("#### Zone Telemetry Inspector")
            zone_ids = [z.zone_id for z in MALL_ZONES]
            selected_zid = st.selectbox(
                "Select Mall Zone",
                options=zone_ids,
                index=zone_ids.index(st.session_state.selected_mall_zone),
                format_func=lambda zid: ZONE_BY_ID[zid].name,
            )
            st.session_state.selected_mall_zone = selected_zid
            z_spec = ZONE_BY_ID[selected_zid]
            z_snap = snap_by_id[selected_zid]
            z_pal = MALL_CROWD_COLORS.get(z_snap["density_label"], MALL_CROWD_COLORS["NO DATA"])

            st.markdown(
                f"<span class='zone-badge' style='background:{z_pal['bg']};color:{z_pal['text']};border:1px solid {z_pal['hex']};'>"
                f"Crowd Status: {z_snap['density_label']}"
                f"</span> &nbsp; "
                f"<span class='zone-badge' style='background:#F3F5F2;color:#526059;border:1px solid #E3E9E4;'>"
                f"Node: {z_snap['node_id']} · {z_snap['source']}"
                f"</span>",
                unsafe_allow_html=True,
            )
            st.caption(z_spec.description)

            za, zb = st.columns(2)
            with za:
                st.markdown(
                    render_kpi_card(
                        "Zone Footfall",
                        f"{z_snap['total_footfall']:,}",
                        f"Current activity: {z_snap['recent_footfall']} steps ({z_snap['rate_per_min']:.1f}/min)",
                        accent="#26745A",
                    ),
                    unsafe_allow_html=True,
                )
            with zb:
                st.markdown(
                    render_kpi_card(
                        "Generated Energy",
                        f"{z_snap['harvested_energy_mj']:.2f} mJ",
                        f"Stored: {z_snap['stored_energy_mj']:.2f} mJ · {z_snap['power_mw']:.3f} mW",
                        accent="#527568",
                    ),
                    unsafe_allow_html=True,
                )

            st.write("")
            v1, v2, v3 = st.columns(3)
            v1.metric("Generated (V)", f"{z_snap['generated_voltage']:.2f} V")
            v2.metric("Rectified (V)", f"{z_snap['rectified_voltage']:.2f} V")
            v3.metric("Capacitor (V)", f"{z_snap['capacitor_voltage']:.2f} V")

            st.markdown(
                f"**Smart Floor Tile Array** ({z_snap['active_tiles_count']} / {z_snap['total_tiles']} Active · Peak: {z_snap['peak_period']})"
            )
            active_set = set(z_snap["active_tile_nums"])
            tile_html = ['<div class="tile-grid">']
            for t in get_zone_tile_coordinates(z_spec):
                is_act = t["tile_num"] in active_set
                cls = "tile-active" if is_act else "tile-idle"
                lbl = "ACTIVE" if is_act else "IDLE"
                tile_html.append(
                    f'<div class="tile-cell {cls}">'
                    f'<div>{t["tile_id"]}</div>'
                    f'<div style="font-size:0.64rem;">{lbl}</div>'
                    f"</div>"
                )
            tile_html.append("</div>")
            st.markdown("".join(tile_html), unsafe_allow_html=True)

            if data_mode == "Simulation Mode":
                tile_pick = st.selectbox(
                    "Test Tile (Simulation Only)",
                    options=list(range(1, z_spec.total_tiles + 1)),
                    format_func=lambda n: f"{z_spec.short_code}-T{n:02d}",
                )
                btn_ir, btn_pz = st.columns(2)
                with btn_ir:
                    if st.button("Simulate IR Step (+1)", use_container_width=True):
                        ev = {
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "zone_id": selected_zid,
                            "zone_name": z_spec.name,
                            "ir_steps": 1,
                            "active_tiles_count": len(z_snap["active_tile_nums"]),
                            "active_tile_ids": "|".join(str(x) for x in z_snap["active_tile_nums"]),
                            "voltage": z_snap["generated_voltage"],
                            "rectified_voltage": z_snap["rectified_voltage"],
                            "capacitor_voltage": z_snap["capacitor_voltage"],
                            "dt_seconds": 1.0,
                            "source": "SIMULATED",
                        }
                        st.session_state.mall_df, _ = append_mall_readings(
                            mall_df, [ev], capacitance_farads=capacitance_farads, csv_path=MALL_CSV_PATH
                        )
                        st.rerun()
                with btn_pz:
                    if st.button("Simulate Piezo Pulse", use_container_width=True):
                        new_v = 4.25
                        new_rect = 3.85
                        new_cap = min(
                            max_cap_voltage,
                            z_snap["capacitor_voltage"] + max(0.0, new_rect - z_snap["capacitor_voltage"]) * 0.25,
                        )
                        ev = {
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "zone_id": selected_zid,
                            "zone_name": z_spec.name,
                            "ir_steps": 0,
                            "active_tiles_count": 1,
                            "active_tile_ids": str(tile_pick),
                            "voltage": new_v,
                            "rectified_voltage": new_rect,
                            "capacitor_voltage": round(new_cap, 3),
                            "dt_seconds": 1.0,
                            "source": "SIMULATED",
                        }
                        st.session_state.mall_df, _ = append_mall_readings(
                            mall_df, [ev], capacitance_farads=capacitance_farads, csv_path=MALL_CSV_PATH
                        )
                        st.rerun()
            st.caption(
                "IR footfall detection and piezoelectric voltage output are tracked independently."
            )

        st.divider()
        st.markdown("#### Zone-Wise Infrastructure Summary")
        summary_df = pd.DataFrame(
            [
                {
                    "Zone": s["zone_name"],
                    "Crowd Status": s["density_label"],
                    "Total Footfall": s["total_footfall"],
                    "Recent (60s)": s["recent_footfall"],
                    "Rate (/min)": s["rate_per_min"],
                    "Peak Period": s["peak_period"],
                    "Active Tiles": f"{s['active_tiles_count']}/{s['total_tiles']}",
                    "Gen (V)": round(s["generated_voltage"], 2),
                    "Rect (V)": round(s["rectified_voltage"], 2),
                    "Cap (V)": round(s["capacitor_voltage"], 2),
                    "Power (mW)": round(s["power_mw"], 3),
                    "Harvested (mJ)": round(s["harvested_energy_mj"], 2),
                    "Share (%)": s["energy_share_pct"],
                    "Source": s["source"],
                }
                for s in snapshots
            ]
        )
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    # =======================================================================
    # PAGE 2: SECTION-WISE CROWD MONITORING
    # =======================================================================
    elif current_page_id == "section_crowd":
        total_ab = max(1, section_metrics["section_a_total"] + section_metrics["section_b_total"])
        share_a = (section_metrics["section_a_total"] / total_ab) * 100.0
        share_b = (section_metrics["section_b_total"] / total_ab) * 100.0

        def _classify_section_rate(rate: float) -> tuple[str, str]:
            if rate >= high_density_threshold:
                return "HIGH", "#C64B45"
            if rate >= high_density_threshold * 0.55:
                return "MODERATE", "#D99A35"
            return "LOW", "#26745A"

        def _peak_for_column(col_name: str) -> str:
            if df.empty:
                return "—"
            tmp = df.copy()
            tmp["ts_bin"] = pd.to_datetime(tmp["timestamp"]).dt.floor("1min")
            grp = tmp.groupby("ts_bin")[col_name].sum()
            if grp.empty or grp.max() == 0:
                return "—"
            peak_ts = grp.idxmax()
            return f"{peak_ts.strftime('%H:%M')} ({int(grp.max())} steps)"

        sec_a_status, sec_a_color = _classify_section_rate(section_metrics["rate_a_per_min"])
        sec_b_status, sec_b_color = _classify_section_rate(section_metrics["rate_b_per_min"])
        peak_a = _peak_for_column("section_a")
        peak_b = _peak_for_column("section_b")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(
                render_kpi_card(
                    "Section A — Primary Retail Corridor",
                    f"{section_metrics['section_a_total']:,} steps",
                    f"Recent 60s: {section_metrics['recent_a']} steps ({section_metrics['rate_a_per_min']:.1f}/min) · Share: {share_a:.1f}%",
                    accent=sec_a_color,
                ),
                unsafe_allow_html=True,
            )
            st.write("")
            sa1, sa2 = st.columns(2)
            with sa1:
                st.markdown(
                    render_kpi_card("Section A Crowd Density", sec_a_status, f"Threshold: {high_density_threshold}/min", accent=sec_a_color),
                    unsafe_allow_html=True,
                )
            with sa2:
                st.markdown(
                    render_kpi_card("Section A Peak Period", peak_a, "1-minute peak window", accent="#26745A"),
                    unsafe_allow_html=True,
                )

        with col_b:
            st.markdown(
                render_kpi_card(
                    "Section B — Secondary Retail Corridor",
                    f"{section_metrics['section_b_total']:,} steps",
                    f"Recent 60s: {section_metrics['recent_b']} steps ({section_metrics['rate_b_per_min']:.1f}/min) · Share: {share_b:.1f}%",
                    accent=sec_b_color,
                ),
                unsafe_allow_html=True,
            )
            st.write("")
            sb1, sb2 = st.columns(2)
            with sb1:
                st.markdown(
                    render_kpi_card("Section B Crowd Density", sec_b_status, f"Threshold: {high_density_threshold}/min", accent=sec_b_color),
                    unsafe_allow_html=True,
                )
            with sb2:
                st.markdown(
                    render_kpi_card("Section B Peak Period", peak_b, "1-minute peak window", accent="#527568"),
                    unsafe_allow_html=True,
                )

        st.write("")
        ch1, ch2 = st.columns([1.0, 1.35])
        with ch1:
            render_section_comparison_bar(section_metrics, key="sec_page_bar", height=330)
        with ch2:
            if not df.empty:
                tail_df = df.tail(100)
                fig_ts = go.Figure()
                fig_ts.add_trace(
                    go.Scatter(
                        x=tail_df["timestamp"],
                        y=tail_df["cumulative_a"],
                        name="Section A Cumulative",
                        mode="lines",
                        line=dict(color="#26745A", width=2.4),
                    )
                )
                fig_ts.add_trace(
                    go.Scatter(
                        x=tail_df["timestamp"],
                        y=tail_df["cumulative_b"],
                        name="Section B Cumulative",
                        mode="lines",
                        line=dict(color="#527568", width=2.4),
                    )
                )
                apply_bms_plotly_layout(fig_ts, height=330, title="Cumulative Footfall Progression")
                fig_ts.update_yaxes(title_text="Cumulative Steps")
                st.plotly_chart(fig_ts, use_container_width=True, key="sec_page_cum_line")

        st.write("")
        log_a, log_b = st.columns(2)
        with log_a:
            st.markdown("#### Recent Section A Activity")
            sec_a_events = get_recent_activity(df[df["section_a"] > 0], limit=10)
            if sec_a_events.empty:
                st.caption("No Section A IR triggers logged yet.")
            else:
                a_disp = sec_a_events[["timestamp", "section_a", "cumulative_a", "voltage", "source"]].copy()
                a_disp["timestamp"] = pd.to_datetime(a_disp["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
                a_disp.columns = ["Timestamp", "Steps (+)", "Cumulative A", "Voltage (V)", "Source"]
                st.dataframe(a_disp, use_container_width=True, hide_index=True, height=240)

        with log_b:
            st.markdown("#### Recent Section B Activity")
            sec_b_events = get_recent_activity(df[df["section_b"] > 0], limit=10)
            if sec_b_events.empty:
                st.caption("No Section B IR triggers logged yet.")
            else:
                b_disp = sec_b_events[["timestamp", "section_b", "cumulative_b", "voltage", "source"]].copy()
                b_disp["timestamp"] = pd.to_datetime(b_disp["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
                b_disp.columns = ["Timestamp", "Steps (+)", "Cumulative B", "Voltage (V)", "Source"]
                st.dataframe(b_disp, use_container_width=True, hide_index=True, height=240)

    # =======================================================================
    # PAGE 3: PIEZOELECTRIC ENERGY MONITORING
    # =======================================================================
    elif current_page_id == "piezo_energy":
        total_harvest_val, total_harvest_unit = format_energy_auto(
            energy_summary.total_harvested_mj / 1000.0
        )
        mall_total_val, mall_total_unit = format_energy_auto(mall_totals["total_harvested_j"])

        e1, e2, e3, e4, e5 = st.columns(5)
        with e1:
            st.markdown(
                render_kpi_card(
                    "Generated Voltage",
                    f"{energy_summary.generated_voltage:.2f} V",
                    f"Peak: {energy_summary.peak_generated_voltage:.2f} V · Mean: {energy_summary.mean_generated_voltage:.2f} V",
                    accent="#26745A",
                ),
                unsafe_allow_html=True,
            )
        with e2:
            st.markdown(
                render_kpi_card(
                    "Rectified Voltage",
                    f"{energy_summary.rectified_voltage:.2f} V",
                    f"Rectification ratio: {energy_summary.rectification_efficiency_pct:.1f}%",
                    accent="#527568",
                ),
                unsafe_allow_html=True,
            )
        with e3:
            st.markdown(
                render_kpi_card(
                    "Capacitor Voltage",
                    f"{energy_summary.capacitor_voltage:.2f} V",
                    f"Charge state: {energy_summary.charge_percentage:.1f}% of {max_cap_voltage:.1f} V",
                    accent="#26745A",
                ),
                unsafe_allow_html=True,
            )
        with e4:
            st.markdown(
                render_kpi_card(
                    "Stored Energy (E = ½CV²)",
                    f"{energy_val:.2f} {energy_unit}",
                    f"C = {cap_value:g} {cap_unit}",
                    accent="#26745A",
                ),
                unsafe_allow_html=True,
            )
        with e5:
            st.markdown(
                render_kpi_card(
                    "Total Accumulated Energy",
                    f"{mall_total_val:.2f} {mall_total_unit}",
                    f"Primary node: {total_harvest_val:.2f} {total_harvest_unit} · {mall_totals['total_power_mw']:.3f} mW",
                    accent="#26745A",
                ),
                unsafe_allow_html=True,
            )

        st.write("")
        st.markdown(
            f'<div class="bms-card">'
            f'<b>Electrical Quantity Distinction:</b> &nbsp;'
            f'<b>Voltage (V)</b> measures instantaneous electrical potential; &nbsp;'
            f'<b>Power (mW)</b> measures energy transfer rate (ΔE / Δt = <code>{mall_totals["total_power_mw"]:.3f} mW</code>); &nbsp;'
            f'<b>Energy (mJ / J)</b> measures accumulated capacitor charge (<code>E = ½ × C × V²</code>, '
            f'<code>C = {capacitance_farads:.6f} F</code>).'
            f'</div>',
            unsafe_allow_html=True,
        )

        col_v, col_g = st.columns([1.65, 1.0])
        with col_v:
            render_voltage_chart(df, key="energy_page_voltage_line", height=340, tail_n=120)
        with col_g:
            gauge_fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=energy_summary.capacitor_voltage,
                    number={"suffix": " V", "font": {"family": FONT_STACK, "color": "#26332E", "size": 28}},
                    title={"text": "Energy Storage Indicator (Vcap)", "font": {"family": FONT_STACK, "color": "#26332E", "size": 14}},
                    gauge={
                        "axis": {"range": [0, max_cap_voltage], "tickcolor": "#77847D"},
                        "bar": {"color": "#26745A"},
                        "bgcolor": "#F3F5F2",
                        "bordercolor": "#E3E9E4",
                        "steps": [
                            {"range": [0, max_cap_voltage * 0.35], "color": "#EEF2EE"},
                            {"range": [max_cap_voltage * 0.35, max_cap_voltage * 0.70], "color": "#DCE9E2"},
                            {"range": [max_cap_voltage * 0.70, max_cap_voltage], "color": "#C6DFD3"},
                        ],
                    },
                )
            )
            apply_bms_plotly_layout(gauge_fig, height=340)
            st.plotly_chart(gauge_fig, use_container_width=True, key="energy_cap_gauge")

        ec1, ec2 = st.columns([1.1, 1.1])
        with ec1:
            render_energy_history_chart(
                df, capacitance_farads, key="energy_page_bar_history", height=320, tail_n=60
            )
        with ec2:
            fig_zone_comp = go.Figure(
                go.Bar(
                    x=[s["zone_name"] for s in snapshots],
                    y=[s["harvested_energy_mj"] for s in snapshots],
                    marker_color=["#142D27", "#26745A", "#358268", "#527568", "#6B9283", "#88A89B"],
                    text=[f"{s['harvested_energy_mj']:.1f} mJ" for s in snapshots],
                    textposition="auto",
                )
            )
            apply_bms_plotly_layout(fig_zone_comp, height=320, title="Section / Zone Energy Comparison (mJ)")
            fig_zone_comp.update_yaxes(title_text="Harvested Energy (mJ)")
            st.plotly_chart(fig_zone_comp, use_container_width=True, key="energy_zone_comp_bar")

        ts_energy_df = compute_mall_energy_timeseries(mall_df, capacitance_farads, tail_ticks=80)
        if not ts_energy_df.empty:
            fig_z_line = go.Figure()
            emerald_shades = ["#142D27", "#26745A", "#3B8A6E", "#527568", "#779D8E", "#99B5A9"]
            for idx, zone in enumerate(MALL_ZONES):
                if zone.name in ts_energy_df.columns:
                    fig_z_line.add_trace(
                        go.Scatter(
                            x=ts_energy_df["timestamp_min"],
                            y=ts_energy_df[zone.name],
                            name=zone.name,
                            mode="lines",
                            line=dict(color=emerald_shades[idx % len(emerald_shades)], width=1.8),
                        )
                    )
            fig_z_line.add_trace(
                go.Scatter(
                    x=ts_energy_df["timestamp_min"],
                    y=ts_energy_df["Total Mall Energy"],
                    name="Total Mall Stored Energy",
                    mode="lines",
                    line=dict(color="#26332E", width=2.6, dash="dash"),
                )
            )
            apply_bms_plotly_layout(fig_z_line, height=320, title="Multi-Zone Stored Energy Over Time (mJ)")
            fig_z_line.update_yaxes(title_text="Energy (mJ)")
            st.plotly_chart(fig_z_line, use_container_width=True, key="energy_mall_ts_line")

    # =======================================================================
    # PAGE 4: MALL EMERGENCY MONITORING
    # =======================================================================
    elif current_page_id == "mall_emergency":
        rate_a = section_metrics["rate_a_per_min"]
        rate_b = section_metrics["rate_b_per_min"]
        sec_a_high = rate_a >= high_density_threshold
        sec_b_high = rate_b >= high_density_threshold

        high_zones = [
            s for s in snapshots if s["density_label"] == "HIGH" or s["rate_per_min"] >= high_density_threshold
        ]
        mod_zones = [s for s in snapshots if s["density_label"] == "MODERATE" and s not in high_zones]
        overall_warning = len(high_zones) > 0 or sec_a_high or sec_b_high or crowd_pred.label == "HIGH"

        if overall_warning:
            flagged_names = ", ".join(f"{z['zone_name']} ({z['rate_per_min']:.1f}/min)" for z in high_zones) or "Primary Corridor"
            st.markdown(
                f"""
                <div class="emergency-alert">
                    <div style="font-weight:600;font-size:0.98rem;">HIGH-DENSITY CROWD WARNING ACTIVE</div>
                    <div style="font-size:0.86rem;margin-top:0.25rem;">
                        Elevated footfall concentration detected in: <b>{flagged_names}</b>.
                        Threshold: <b>{high_density_threshold} steps/min</b>.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="safe-alert">
                    <div style="font-weight:600;font-size:0.98rem;">ALL MALL ZONES OPERATING WITHIN NORMAL THRESHOLDS</div>
                    <div style="font-size:0.86rem;margin-top:0.25rem;">
                        Overall Crowd Status: <b>{crowd_pred.label}</b> · Moderate zones: <b>{len(mod_zones)}</b> ·
                        Alert threshold: <b>{high_density_threshold} steps/min</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Overall + Section A + Section B Status Cards
        def _sec_lbl(rate: float) -> tuple[str, str]:
            if rate >= high_density_threshold:
                return "HIGH WARNING", "#C64B45"
            if rate >= high_density_threshold * 0.6:
                return "MODERATE", "#D99A35"
            return "NORMAL", "#26745A"

        st_a, col_a_hex = _sec_lbl(rate_a)
        st_b, col_b_hex = _sec_lbl(rate_b)
        overall_lbl = "HIGH WARNING" if overall_warning else ("MODERATE" if len(mod_zones) > 0 else "NORMAL")
        overall_hex = "#C64B45" if overall_warning else ("#D99A35" if len(mod_zones) > 0 else "#26745A")

        em1, em2, em3 = st.columns(3)
        with em1:
            st.markdown(
                render_kpi_card(
                    "Overall Mall Crowd Status",
                    overall_lbl,
                    f"{len(high_zones)} high-density zone(s) · {len(mod_zones)} moderate",
                    accent=overall_hex,
                ),
                unsafe_allow_html=True,
            )
        with em2:
            st.markdown(
                render_kpi_card(
                    "Section A Status",
                    st_a,
                    f"Current rate: {rate_a:.1f} steps/min (Threshold: {high_density_threshold})",
                    accent=col_a_hex,
                ),
                unsafe_allow_html=True,
            )
        with em3:
            st.markdown(
                render_kpi_card(
                    "Section B Status",
                    st_b,
                    f"Current rate: {rate_b:.1f} steps/min (Threshold: {high_density_threshold})",
                    accent=col_b_hex,
                ),
                unsafe_allow_html=True,
            )

        st.write("")
        st.markdown("#### Zone-by-Zone Crowd Status")
        for row_start in (0, 3):
            z_cols = st.columns(3)
            for idx, col in enumerate(z_cols):
                s = snapshots[row_start + idx]
                pal = MALL_CROWD_COLORS.get(s["density_label"], MALL_CROWD_COLORS["NO DATA"])
                with col:
                    st.markdown(
                        render_kpi_card(
                            s["zone_name"],
                            s["density_label"],
                            f"Rate: {s['rate_per_min']:.1f}/min · Total: {s['total_footfall']:,} · {s['source']}",
                            accent=pal["hex"],
                        ),
                        unsafe_allow_html=True,
                    )
            st.write("")

        dist_c1, dist_c2 = st.columns([1.2, 1.0])
        with dist_c1:
            fig_dist = go.Figure(
                go.Bar(
                    x=[s["zone_name"] for s in snapshots],
                    y=[s["rate_per_min"] for s in snapshots],
                    marker_color=[
                        MALL_CROWD_COLORS.get(s["density_label"], MALL_CROWD_COLORS["NO DATA"])["hex"]
                        for s in snapshots
                    ],
                    text=[f"{s['rate_per_min']:.1f}/min" for s in snapshots],
                    textposition="auto",
                )
            )
            fig_dist.add_hline(
                y=high_density_threshold,
                line_dash="dash",
                line_color="#C64B45",
                annotation_text="Warning Threshold",
            )
            apply_bms_plotly_layout(fig_dist, height=320, title="Zone Activity Rate vs Warning Threshold")
            fig_dist.update_yaxes(title_text="Steps / Minute")
            st.plotly_chart(fig_dist, use_container_width=True, key="mall_em_dist_bar")

        with dist_c2:
            if not mall_df.empty:
                recent_mall = mall_df.copy()
                recent_mall["ts_bin"] = pd.to_datetime(recent_mall["timestamp"]).dt.floor("15s")
                piv = (
                    recent_mall.pivot_table(
                        index="ts_bin", columns="zone_name", values="ir_steps", aggfunc="sum"
                    )
                    .fillna(0)
                    .tail(35)
                    .reset_index()
                )
                fig_surge = go.Figure()
                em_shades = ["#142D27", "#26745A", "#527568", "#77847D", "#D99A35", "#C64B45"]
                for i, z in enumerate(MALL_ZONES):
                    if z.name in piv.columns:
                        fig_surge.add_trace(
                            go.Bar(
                                x=piv["ts_bin"],
                                y=piv[z.name],
                                name=z.name,
                                marker_color=em_shades[i % len(em_shades)],
                            )
                        )
                fig_surge.update_layout(barmode="stack")
                apply_bms_plotly_layout(fig_surge, height=320, title="Recent Footfall Activity Across Zones")
                fig_surge.update_yaxes(title_text="Footfall Triggers")
                st.plotly_chart(fig_surge, use_container_width=True, key="mall_em_surge_stack")

        st.markdown("#### Recent High-Activity Footfall Events")
        if not df.empty:
            bursts = df[(df["section_a"] + df["section_b"]) >= 1].tail(10).iloc[::-1]
            if bursts.empty:
                st.caption("No recent footfall triggers logged.")
            else:
                b_view = bursts[
                    ["timestamp", "section_a", "section_b", "voltage", "total_footfall", "source"]
                ].copy()
                b_view["timestamp"] = pd.to_datetime(b_view["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
                b_view.columns = ["Timestamp", "Section A", "Section B", "Voltage (V)", "Cumulative", "Source"]
                st.dataframe(b_view, use_container_width=True, hide_index=True, height=230)

        st.markdown(
            """
            <div class="disclaimer-box">
                <strong>System Scope Disclaimer:</strong> This interface provides zone-level
                <b>crowd-density monitoring</b> from floor-tile and IR zone sensors to support facility situational awareness.
                It does <b>NOT</b> identify individuals, track individual people, or determine validated evacuation routes.
            </div>
            """,
            unsafe_allow_html=True,
        )


render_live_dashboard()
