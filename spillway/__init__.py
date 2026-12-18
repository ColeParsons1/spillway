"""Spillway: a pure-Python stable-fluids 2-D solver with HTML playback."""

from .solver import FluidSolver, BandedCholesky
from .scenes import SCENES, get_scene

__all__ = ["FluidSolver", "BandedCholesky", "SCENES", "get_scene"]
__version__ = "0.1.0"
