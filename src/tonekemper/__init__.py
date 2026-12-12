"""Read-only structural inspection of Kemper rig containers and NAM model files."""

from .formats import InspectionError, inspect_file

__all__ = ["InspectionError", "inspect_file"]
