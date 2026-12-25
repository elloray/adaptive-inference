"""Memory accounting shared by fixed and paged KV implementations."""
from threading import Lock


class PageBudget:
    """Share a byte ceiling across all active sessions of an engine."""
    def __init__(self, total):
        self.total = self.available = total
        self.lock = Lock()

    def claim(self, size):
        with self.lock:
            if size > self.available:
                raise MemoryError("insufficient free KV pages across sessions")
            self.available -= size

    def release(self, size):
        with self.lock:
            self.available += size
