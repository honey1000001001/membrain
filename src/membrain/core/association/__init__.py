"""
MemBrain — Association Module

Real-time association construction (builder), periodic discovery (discovery),
and co-retrieval-based reinforcement (reinforcement).
"""

from .builder import AssociationBuilder
from .discovery import AssociationDiscoveryEngine
from .reinforcement import AssociationReinforcement

__all__ = [
    "AssociationBuilder",
    "AssociationDiscoveryEngine",
    "AssociationReinforcement",
]
