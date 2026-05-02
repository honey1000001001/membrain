"""
MemBrain — Retrieval Subsystem

Multi-channel memory retrieval with fusion ranking and spreading activation.
"""

from membrain.core.retrieval.cue_match import CueChannel
from membrain.core.retrieval.emotion import EmotionChannel
from membrain.core.retrieval.engine import RetrievalEngine
from membrain.core.retrieval.ranker import FusionRanker
from membrain.core.retrieval.semantic import SemanticChannel
from membrain.core.retrieval.spreading import SpreadingActivation

__all__ = [
    "RetrievalEngine",
    "FusionRanker",
    "SpreadingActivation",
    "SemanticChannel",
    "CueChannel",
    "EmotionChannel",
]
