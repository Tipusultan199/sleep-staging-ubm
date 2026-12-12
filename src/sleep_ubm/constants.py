"""Sleep stages and epoch length shared by every module."""

from __future__ import annotations

STAGES = ("W", "N1", "N2", "N3", "REM")
N_STAGES = len(STAGES)
EPOCH_SEC = 30.0
UNKNOWN = -1  # epoch not scored (or scored "?" / movement time)
