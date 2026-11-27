"""First come, first served: one question at a time across all users of this UI server.

The Pilot3 pipeline answers one query at a time on one GPU. Without this line, a second user's
request simply blocks with no feedback. With it, each request takes a ticket; the holder of the
first ticket runs, the others are told their place in line and start automatically when it is
their turn.

Tickets of users who leave (closed tab, lost connection) are dropped, so the line cannot get
stuck: a waiting ticket must check in regularly, and a running one is released when its request
ends, or at the latest after `max_hold` seconds.
"""
import itertools
import threading
import time


class TurnQueue:
    def __init__(self, stale_after: float = 15.0, max_hold: float = 360.0):
        self.stale_after = stale_after  # waiting ticket not seen for this long: owner left
        self.max_hold = max_hold        # running ticket held this long: assume it is stuck
        self._lock = threading.Lock()
        self._line = []                 # tickets in arrival order; index 0 runs
        self._seen = {}                 # ticket -> last check-in (waiting tickets)
        self._started = {}              # ticket -> start time (running ticket)
        self._numbers = itertools.count(1)

    def join(self) -> int:
        with self._lock:
            ticket = next(self._numbers)
            self._line.append(ticket)
            self._seen[ticket] = time.monotonic()
            return ticket

    def position(self, ticket: int) -> int:
        """Number of questions ahead of this ticket; 0 means it may run now."""
        with self._lock:
            now = time.monotonic()
            self._prune(now)
            if ticket not in self._line:   # dropped while it could not check in: rejoin
                self._line.append(ticket)
            self._seen[ticket] = now
            return self._line.index(ticket)

    def start(self, ticket: int) -> None:
        with self._lock:
            self._started[ticket] = time.monotonic()

    def leave(self, ticket: int) -> None:
        with self._lock:
            self._drop(ticket)

    def waiting(self) -> int:
        with self._lock:
            return max(0, len(self._line) - 1)

    def _drop(self, ticket: int) -> None:
        if ticket in self._line:
            self._line.remove(ticket)
        self._seen.pop(ticket, None)
        self._started.pop(ticket, None)

    def _prune(self, now: float) -> None:
        for ticket in list(self._line):
            started = self._started.get(ticket)
            if started is not None:
                if now - started > self.max_hold:
                    self._drop(ticket)
            elif now - self._seen.get(ticket, now) > self.stale_after:
                self._drop(ticket)
