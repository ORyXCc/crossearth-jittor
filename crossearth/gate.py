"""Compatibility imports for the CrossEarth-Gate model."""
from importlib import import_module

_model = import_module("crossearth-gate.model")
CrossEarthGate = _model.CrossEarthGate
GateBlock = _model.GateBlock
Adapter = _model.Adapter
LoRAQKV = _model.LoRAQKV
