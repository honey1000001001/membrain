"""
MemBrain — Celery Application Setup

Configures the Celery beat schedule for background workers:
  - Association discovery (daily 00:00)
  - Association reinforcement (daily 01:00)
  - Consolidation (daily 02:00)
  - Decay (daily 03:00)
  - Archive (weekly Sunday 04:00)
"""

from __future__ import annotations

import structlog
from celery import Celery
from celery.schedules import crontab

logger = structlog.get_logger(__name__)


def _get_broker_url() -> str:
    """Load broker URL from config, with fallback."""
    try:
        from ..config import load_settings
        settings = load_settings()
        return settings.storage.redis.celery_url
    except Exception:
        logger.warning("Failed to load config for Celery broker, using localhost fallback")
        return "redis://localhost:6379/1"  # password configured via .env


def _load_schedule_config() -> dict:
    """Load schedule hour/day overrides from config."""
    defaults = {
        "consolidation_hour": 2,
        "decay_hour": 3,
        "archive_day": 0,   # Sunday
        "archive_hour": 4,
    }
    try:
        from ..config import load_settings
        settings = load_settings()
        defaults["consolidation_hour"] = settings.consolidation.schedule_hour
        defaults["decay_hour"] = settings.decay.schedule_hour
        defaults["archive_day"] = settings.archive.schedule_day
        defaults["archive_hour"] = settings.archive.schedule_hour
    except Exception:
        pass
    return defaults


# ── Celery app ──────────────────────────────────────────────────────
broker_url = _get_broker_url()

app = Celery(
    "membrain_workers",
    broker=broker_url,
)

app.conf.update(
    # Serialization
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    # Timezone
    timezone="UTC",
    enable_utc=True,
    # Task tracking
    task_track_started=True,
    # Worker prefetch — process one at a time per worker process
    worker_prefetch_multiplier=1,
    # Result backend — we don't need it for periodic tasks
    task_ignore_result=True,
    # Retry on connection loss
    broker_connection_retry_on_startup=True,
    # Eager propagation of errors
    task_reject_on_worker_lost=True,
)

# ── Beat schedule ───────────────────────────────────────────────────
sched = _load_schedule_config()

app.conf.beat_schedule = {
    # M4.x — Association discovery: daily at 00:00
    "association-discovery-daily": {
        "task": "membrain.workers.association_tasks.task_discover_associations",
        "schedule": crontab(hour=0, minute=0),
    },
    # M4.x — Association reinforcement: daily at 01:00
    "association-reinforcement-daily": {
        "task": "membrain.workers.association_tasks.task_reinforce_associations",
        "schedule": crontab(hour=1, minute=0),
    },
    # M4.1 — Consolidation engine: daily at 02:00
    "consolidation-daily": {
        "task": "membrain.workers.consolidation.task_consolidate",
        "schedule": crontab(hour=sched["consolidation_hour"], minute=0),
    },
    # M4.2 — Decay engine: daily at 03:00
    "decay-daily": {
        "task": "membrain.workers.decay.task_decay",
        "schedule": crontab(hour=sched["decay_hour"], minute=0),
    },
    # M4.3 — Archive engine: weekly Sunday at 04:00
    "archive-weekly": {
        "task": "membrain.workers.archive.task_archive",
        "schedule": crontab(
            hour=sched["archive_hour"],
            minute=0,
            day_of_week=sched["archive_day"],
        ),
    },
}

# ── Register tasks from worker modules ──────────────────────────────
# We import the task factory functions and call them to register with this app.
# This is done at module level so autodiscover can find the tasks.

try:
    from .consolidation import _make_consolidation_task
    _make_consolidation_task(app)
except ImportError:
    logger.warning("Could not import consolidation task")

try:
    from .decay import _make_decay_task
    _make_decay_task(app)
except ImportError:
    logger.warning("Could not import decay task")

try:
    from .archive import _make_archive_task
    _make_archive_task(app)
except ImportError:
    logger.warning("Could not import archive task")

try:
    from .association_tasks import _make_association_tasks
    _make_association_tasks(app)
except ImportError:
    logger.warning("Could not import association tasks")

logger.info(
    "Celery app configured",
    broker=broker_url,
    beat_schedule=list(app.conf.beat_schedule.keys()),
)
