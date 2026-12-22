"""Utility function to get RAM size."""

import psutil


def get_available_ram() -> int:
    """
    Get available RAM size in mbytes.

    Returns
    -------
    int
        RAM size in mbytes.
    """
    return psutil.virtual_memory().available / 1024**2
