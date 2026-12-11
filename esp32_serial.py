"""
esp32_serial.py
---------------
Thread-safe USB serial communication manager for the ESP32 Smart Flooring node.

Features:
- Automatic Windows COM port enumeration via PySerial.
- Configurable baud rate (default 115200).
- Background daemon reader thread with queue buffering (prevents UI blocking).
- Dual-format parser supporting JSON lines (primary) and CSV lines (fallback).
- Graceful handling of serial disconnections, port locks, and malformed packets.
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass
from datetime import datetime
import json
import math
import queue
import threading
import time
from typing import Any, Dict, List, Optional

try:
    import serial
    from serial import SerialException
    from serial.tools import list_ports

    SERIAL_AVAILABLE = True
except ImportError:  # Graceful cloud fallback when pyserial is not installed
    serial = None  # type: ignore[assignment]
    SerialException = OSError  # type: ignore[misc, assignment]
    list_ports = None  # type: ignore[assignment]
    SERIAL_AVAILABLE = False


DEFAULT_BAUDRATE = 115200
COMMON_BAUDRATES = [9600, 19200, 38400, 57600, 115200, 230400, 460800, 921600]


@dataclass(frozen=True)
class SerialPortInfo:
    """Metadata describing an available system serial port."""

    device: str
    description: str
    hwid: str

    @property
    def label(self) -> str:
        desc = self.description or "USB Serial Device"
        return f"{self.device} — {desc}"


def list_available_ports() -> List[SerialPortInfo]:
    """Return sorted list of detected serial/COM ports on the local machine."""
    if not SERIAL_AVAILABLE or list_ports is None:
        return []
    ports: List[SerialPortInfo] = []
    try:
        for port in sorted(list_ports.comports(), key=lambda p: p.device):
            ports.append(
                SerialPortInfo(
                    device=port.device,
                    description=port.description or "",
                    hwid=port.hwid or "",
                )
            )
    except Exception:
        return []
    return ports


def _validate_non_negative_int(value: Any, field_name: str) -> int:
    try:
        parsed = int(float(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid integer for '{field_name}': {value!r}") from exc
    if parsed < 0:
        raise ValueError(f"Negative count not allowed for '{field_name}': {parsed}")
    return parsed


def _validate_voltage(value: Any, field_name: str, max_v: float = 100.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid float for '{field_name}': {value!r}") from exc
    if math.isnan(parsed) or math.isinf(parsed):
        raise ValueError(f"Non-finite voltage for '{field_name}': {value!r}")
    if parsed < 0.0:
        parsed = 0.0
    if parsed > max_v:
        raise ValueError(f"Out-of-range voltage for '{field_name}': {parsed}V")
    return round(parsed, 4)


def _normalize_timestamp(raw_ts: Any) -> str:
    """Normalize timestamp string or fallback to current local system time."""
    if raw_ts is None or str(raw_ts).strip() == "":
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    text = str(raw_ts).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y/%m/%d %H:%M:%S", "%d-%m-%Y %H:%M:%S"):
        try:
            dt = datetime.strptime(text[:19], fmt)
            return dt.strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
    # Fallback: if ESP32 sends millis() or custom label, stamp with laptop clock
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _looks_like_timestamp(token: str) -> bool:
    t = token.strip()
    return ("-" in t or ":" in t or "/" in t) and len(t) >= 8


def parse_sensor_line(raw_line: str) -> Optional[Dict[str, Any]]:
    """
    Parse one line received from the ESP32 into a normalized sensor reading dict.

    Supports:
    1. JSON object:
       {"section_a": 1, "section_b": 0, "voltage": 3.8,
        "rectified_voltage": 3.5, "capacitor_voltage": 2.8,
        "timestamp": "2026-12-10 17:00:00"}
    2. CSV line (6 columns, timestamp last or first):
       1,0,3.8,3.5,2.8,2026-12-10 17:00:00
       2026-12-10 17:00:00,1,0,3.8,3.5,2.8
    3. CSV line (5 columns without timestamp):
       1,0,3.8,3.5,2.8

    Returns None for blank lines. Raises ValueError for malformed payloads.
    """
    if raw_line is None:
        return None
    line = raw_line.replace("\x00", "").strip()
    if not line:
        return None

    # Primary: JSON format
    if line.startswith("{") and line.endswith("}"):
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON payload: {exc}") from exc

        if not isinstance(payload, dict):
            raise ValueError("JSON payload must be an object.")

        sec_a = payload.get("section_a", payload.get("sec_a", payload.get("a")))
        sec_b = payload.get("section_b", payload.get("sec_b", payload.get("b")))
        zone_id = payload.get("zone_id", payload.get("zone"))
        ir_count = payload.get("ir_count", payload.get("footfall"))
        active_tiles = payload.get("active_tiles", payload.get("tile_ids"))

        # Support zone-scoped ESP32 node packets (e.g. {"zone_id": "food_court", "ir_count": 1, ...})
        if zone_id is not None and sec_a is None:
            sec_a = ir_count if ir_count is not None else 0
            sec_b = 0 if sec_b is None else sec_b

        volt = payload.get("voltage", payload.get("gen_voltage", payload.get("v_gen")))
        rect_v = payload.get(
            "rectified_voltage",
            payload.get("rect_voltage", payload.get("v_rect", volt)),
        )
        cap_v = payload.get(
            "capacitor_voltage",
            payload.get("cap_voltage", payload.get("v_cap", 0.0)),
        )
        ts = payload.get("timestamp", payload.get("time", payload.get("ts")))

        if sec_a is None or sec_b is None or volt is None:
            raise ValueError("JSON missing required keys (section_a, section_b, voltage).")

        parsed_obj: Dict[str, Any] = {
            "timestamp": _normalize_timestamp(ts),
            "section_a": _validate_non_negative_int(sec_a, "section_a"),
            "section_b": _validate_non_negative_int(sec_b, "section_b"),
            "voltage": _validate_voltage(volt, "voltage"),
            "rectified_voltage": _validate_voltage(rect_v, "rectified_voltage"),
            "capacitor_voltage": _validate_voltage(cap_v, "capacitor_voltage"),
        }
        if zone_id is not None:
            parsed_obj["zone_id"] = str(zone_id).strip()
        if ir_count is not None:
            parsed_obj["ir_count"] = _validate_non_negative_int(ir_count, "ir_count")
        if isinstance(active_tiles, list):
            parsed_obj["active_tiles"] = [
                _validate_non_negative_int(t, "active_tiles") for t in active_tiles
            ]
        return parsed_obj

    # Fallback: CSV format
    if "," in line:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 6:
            if _looks_like_timestamp(parts[0]) and not _looks_like_timestamp(parts[5]):
                ts_raw, a_raw, b_raw, v_raw, r_raw, c_raw = parts
            else:
                a_raw, b_raw, v_raw, r_raw, c_raw, ts_raw = parts
        elif len(parts) == 5:
            a_raw, b_raw, v_raw, r_raw, c_raw = parts
            ts_raw = None
        else:
            raise ValueError(f"Unexpected CSV column count ({len(parts)}): {line!r}")

        return {
            "timestamp": _normalize_timestamp(ts_raw),
            "section_a": _validate_non_negative_int(a_raw, "section_a"),
            "section_b": _validate_non_negative_int(b_raw, "section_b"),
            "voltage": _validate_voltage(v_raw, "voltage"),
            "rectified_voltage": _validate_voltage(r_raw, "rectified_voltage"),
            "capacitor_voltage": _validate_voltage(c_raw, "capacitor_voltage"),
        }

    raise ValueError(f"Unrecognized serial message format: {line[:80]!r}")


class ESP32SerialManager:
    """
    Manages a background PySerial connection to an ESP32 microcontroller.

    Designed to persist cleanly across Streamlit reruns without reopening or
    leaking Windows COM port handles.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._serial: Any = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._queue: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=2000)

        self._connected: bool = False
        self._port: str = ""
        self._baudrate: int = DEFAULT_BAUDRATE
        self._packets_received: int = 0
        self._parse_errors: int = 0
        self._seq_counter: int = 0
        self._last_error: str = ""
        self._last_packet_time: str = ""
        self._last_raw_line: str = ""

        atexit.register(self.stop)

    def start(self, port: str, baudrate: int = DEFAULT_BAUDRATE) -> tuple[bool, str]:
        """
        Open the given COM port and start the background reader thread.
        Returns (success, status_message).
        """
        if not SERIAL_AVAILABLE or serial is None:
            with self._lock:
                self._connected = False
                self._last_error = "PySerial is unavailable in this environment (cloud mode). Use Simulation Mode."
            return False, self._last_error

        if not port or not port.strip():
            return False, "Please select or enter a valid COM port (e.g. COM3)."

        port = port.strip()
        self.stop()

        try:
            ser = serial.Serial(
                port=port,
                baudrate=int(baudrate),
                timeout=0.5,
                write_timeout=0.5,
            )
            # Clear stale startup bytes from ESP32 USB-UART buffer
            try:
                ser.reset_input_buffer()
            except Exception:
                pass
        except (SerialException, OSError, ValueError) as exc:
            with self._lock:
                self._connected = False
                self._last_error = f"Failed to open {port}: {exc}"
            return False, self._last_error

        with self._lock:
            self._serial = ser
            self._port = port
            self._baudrate = int(baudrate)
            self._connected = True
            self._last_error = ""
            self._stop_event.clear()

        thread = threading.Thread(
            target=self._reader_loop,
            name=f"ESP32SerialReader-{port}",
            daemon=True,
        )
        self._thread = thread
        thread.start()
        return True, f"Connected to {port} @ {baudrate} baud."

    def stop(self) -> None:
        """Stop the reader thread and close the serial port cleanly."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)
        self._thread = None

        with self._lock:
            ser = self._serial
            self._serial = None
            self._connected = False
            if ser is not None:
                try:
                    if ser.is_open:
                        ser.close()
                except Exception:
                    pass

    def _reader_loop(self) -> None:
        """Background thread loop reading lines from the ESP32 serial stream."""
        while not self._stop_event.is_set():
            with self._lock:
                ser = self._serial
            if ser is None or not ser.is_open:
                break

            try:
                raw_bytes = ser.readline()
            except (SerialException, OSError, TypeError) as exc:
                with self._lock:
                    self._connected = False
                    self._last_error = f"Serial disconnected ({self._port}): {exc}"
                    if self._serial is not None:
                        try:
                            self._serial.close()
                        except Exception:
                            pass
                        self._serial = None
                break

            if not raw_bytes:
                continue

            try:
                line = raw_bytes.decode("utf-8", errors="replace").strip()
            except Exception as exc:
                with self._lock:
                    self._parse_errors += 1
                    self._last_error = f"Decode error: {exc}"
                continue

            if not line:
                continue

            with self._lock:
                self._last_raw_line = line

            try:
                parsed = parse_sensor_line(line)
            except ValueError as exc:
                with self._lock:
                    self._parse_errors += 1
                    self._last_error = str(exc)
                continue

            if parsed is None:
                continue

            with self._lock:
                self._seq_counter += 1
                self._packets_received += 1
                self._last_packet_time = parsed["timestamp"]
                self._last_error = ""
                parsed["seq_id"] = self._seq_counter
                parsed["source"] = "HARDWARE"

            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
            self._queue.put_nowait(parsed)
            time.sleep(0.01)

    def drain_readings(self) -> List[Dict[str, Any]]:
        """Atomically drain all newly arrived parsed readings from the queue."""
        items: List[Dict[str, Any]] = []
        while True:
            try:
                items.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return items

    def get_status(self) -> Dict[str, Any]:
        """Return thread-safe snapshot of connection health and counters."""
        with self._lock:
            return {
                "connected": self._connected,
                "port": self._port,
                "baudrate": self._baudrate,
                "packets_received": self._packets_received,
                "parse_errors": self._parse_errors,
                "last_error": self._last_error,
                "last_packet_time": self._last_packet_time,
                "last_raw_line": self._last_raw_line,
                "queued_count": self._queue.qsize(),
            }
