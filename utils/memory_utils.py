"""Local system memory inspection helpers (Windows-friendly, stdlib only)."""

import ctypes
import platform
from typing import Optional, Tuple

from utils.config import MIN_AVAILABLE_COMMIT_MB, MIN_FREE_RAM_MB
from utils.exceptions import InsufficientMemoryError


class _MemoryStatusEx(ctypes.Structure):
    """Windows MEMORYSTATUSEX structure for GlobalMemoryStatusEx."""

    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _query_windows_memory_mb() -> Optional[Tuple[float, float]]:
    """Return (available_physical_mb, available_commit_mb) on Windows, else None."""
    if platform.system() != "Windows":
        return None

    try:
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        success = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        if not success:
            return None
        avail_phys_mb = status.ullAvailPhys / (1024 * 1024)
        avail_commit_mb = status.ullAvailPageFile / (1024 * 1024)
        return avail_phys_mb, avail_commit_mb
    except Exception:
        return None


def get_available_ram_mb() -> Optional[float]:
    """Return currently available physical RAM in megabytes, or None if unavailable."""
    mem = _query_windows_memory_mb()
    return mem[0] if mem is not None else None


def ensure_sufficient_memory(
    min_required_mb: int = MIN_FREE_RAM_MB,
    min_commit_mb: int = MIN_AVAILABLE_COMMIT_MB,
) -> Optional[float]:
    """Check that enough free RAM/commit memory is available before loading the AI model."""
    mem = _query_windows_memory_mb()
    if mem is None:
        return None

    available_mb, available_commit_mb = mem
    if available_mb < min_required_mb or available_commit_mb < min_commit_mb:
        raise InsufficientMemoryError(
            f"Insufficient available memory ({available_mb:.0f} MB physical RAM free, "
            f"{available_commit_mb:.0f} MB commit free; at least {min_required_mb} MB "
            f"physical RAM and {min_commit_mb} MB commit recommended). Please close heavy "
            "background applications and try again."
        )
    return available_mb
