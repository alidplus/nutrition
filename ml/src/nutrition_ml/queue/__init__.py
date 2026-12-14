"""Persistent local training queue (SQLite, one GPU job at a time)."""

from .store import Store, default_db_path

__all__ = ["Store", "default_db_path"]
