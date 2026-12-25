"""Local worker runner. Each attempt renews a lease on a separate connection."""
from __future__ import annotations

import threading
import time

from .jobs import JobQueue, process
from .store import Store, Conflict


def run_once(path: str, models, *, lease_seconds: int = 300) -> bool:
    if path == ":memory:":
        raise ValueError("worker requires durable database")
    with Store(path) as store:
        queue = JobQueue(store)
        lease = queue.claim(lease_seconds=lease_seconds)
        if lease is None:
            return False
        stopped = threading.Event()

        def heartbeat():
            try:
                with Store(path) as heartbeat_store:
                    heartbeat_queue = JobQueue(heartbeat_store)
                    while not stopped.wait(max(0.1, lease_seconds/3)):
                        heartbeat_queue.renew(lease, lease_seconds=lease_seconds)
            except Exception:
                # Completion is fenced; losing a heartbeat cannot authorize stale results.
                return

        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        try:
            process(queue, lease, models)
        except Conflict:
            # Another worker recovered the lease. It owns the job now.
            pass
        finally:
            stopped.set()
            thread.join()
        return True


def run(path: str, models, *, once: bool = False, drain: bool = False,
        lease_seconds: int = 300, poll_seconds: float = 1.0) -> int:
    count = 0
    while True:
        worked = run_once(path, models, lease_seconds=lease_seconds)
        count += int(worked)
        if once or (drain and not worked):
            return count
        if not worked:
            time.sleep(poll_seconds)
