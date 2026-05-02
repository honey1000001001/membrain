"""
MemBrain — Background Workers

Celery-based background tasks for memory lifecycle management:
  - Consolidation engine (M4.1) — daily memory promotion
  - Decay engine (M4.2) — daily relevance decay
  - Archive engine (M4.3) — weekly cold storage archival
  - Association discovery — daily new association detection
  - Association reinforcement — daily association strength adjustment

Usage:
    # Start a worker:
    celery -A membrain.workers.celery_app worker --loglevel=info

    # Start the beat scheduler:
    celery -A membrain.workers.celery_app beat --loglevel=info

    # Start both together:
    celery -A membrain.workers.celery_app worker --beat --loglevel=info
"""

from .celery_app import app as celery_app

__all__ = ["celery_app"]
