# backend/app/utils/lazy_import.py
import importlib
import threading
from types import ModuleType
from typing import Callable, Optional


class LazyModule:
    """Thread-safe lazy module proxy that defers heavy imports until first attribute access."""

    def __init__(self, module_name: str, on_load: Optional[Callable[[ModuleType], None]] = None):
        self._module_name = module_name
        self._on_load = on_load
        self._mod: Optional[ModuleType] = None
        self._lock = threading.Lock()

    def _load(self) -> ModuleType:
        if self._mod is None:
            with self._lock:
                if self._mod is None:
                    mod = importlib.import_module(self._module_name)
                    if self._on_load is not None:
                        self._on_load(mod)
                    self._mod = mod
        return self._mod

    def __getattr__(self, item: str):
        return getattr(self._load(), item)

    def __repr__(self) -> str:
        state = "loaded" if self._mod is not None else "deferred"
        return f"<LazyModule '{self._module_name}' ({state})>"
