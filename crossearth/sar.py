"""Compatibility imports for the CrossEarth-SAR-L model."""
from importlib import import_module

_model = import_module("crossearth-sar.model")
CrossEarthSAR = _model.CrossEarthSAR
SARBackbone = _model.SARBackbone
SARBlock = _model.SARBlock
SARExperts = _model.SARExperts
sar_descriptor = _model.sar_descriptor
