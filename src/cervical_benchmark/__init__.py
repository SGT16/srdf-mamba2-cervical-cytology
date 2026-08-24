"""Reproducible multi-dataset cervical cytology benchmark."""

import os

# Plot generation runs in WSL subprocesses with DataLoader workers.  Forcing a
# non-interactive backend prevents Tkinter cleanup from aborting an otherwise
# completed training run (Tcl_AsyncDelete / return code -6).
os.environ.setdefault("MPLBACKEND", "Agg")

__version__ = "0.2.0"
