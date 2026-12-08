"""Console logging and time-based progress reporting for project pipelines."""

import logging
from time import monotonic


LOGGER_NAME = "semantic_ads_transfer"
LOGGER = logging.getLogger(LOGGER_NAME)


def configure_logging(level: str) -> None:
    """Set up timestamped project messages on stderr or update their level.

    Only the named project logger is configured, so third-party log levels
    stay independent. Keep a single console handler when notebook cells are
    rerun and preserve any handlers already attached to the project logger.
    """
    LOGGER.setLevel(level)
    if not LOGGER.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"))
        LOGGER.addHandler(handler)
    LOGGER.propagate = False


class ProgressLogger:
    """Report the start, periodic counts, and elapsed time of a batch operation.

    For example, a Parquet reader starts a counter in rows, advances it after
    each batch, and marks the operation finished when reading is complete.
    Updates appear no more often than the configured interval and are checked
    at batch boundaries. Short operations still show start and finish messages.
    """

    def __init__(self, task: str, unit: str, *, total: int | None, interval: float) -> None:
        """Start timing a task and report its expected size when known."""
        self.task = task
        self.unit = unit
        self.total = total
        self.interval = interval
        self.completed = 0
        self.started_at = monotonic()
        self.next_report_at = self.started_at + interval
        if total is None:
            LOGGER.info("%s started", task)
        else:
            LOGGER.info("%s started (%s %s)", task, f"{total:,}", unit)

    def advance(self, count: int) -> None:
        """Count the completed items in one batch and log when an update is due."""
        self.completed += count
        now = monotonic()
        if now >= self.next_report_at:
            total = f" / {self.total:,}" if self.total is not None else ""
            LOGGER.info("%s in progress (%s%s %s, %.1fs elapsed)", self.task,
                        f"{self.completed:,}", total, self.unit, now - self.started_at)
            self.next_report_at = now + self.interval

    def finish(self) -> None:
        """Report the final item count and elapsed time after successful completion."""
        LOGGER.info("%s finished (%s %s in %.1fs)", self.task,
                    f"{self.completed:,}", self.unit, monotonic() - self.started_at)
