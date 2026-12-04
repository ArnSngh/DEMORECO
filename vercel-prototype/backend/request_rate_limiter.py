from threading import Lock
from time import monotonic


class RequestRateLimiter:
    def __init__(
        self,
        general_limit: int = 120,
        agent_limit: int = 10,
        window_seconds: int = 60,
        max_clients: int = 10000,
        clock=monotonic,
    ):
        if general_limit <= 0 or agent_limit <= 0 or window_seconds <= 0:
            raise ValueError("Rate limits and window duration must be positive.")
        if max_clients <= 0:
            raise ValueError("Maximum rate-limit client count must be positive.")
        self.general_limit = general_limit
        self.agent_limit = agent_limit
        self.window_seconds = window_seconds
        self.max_clients = max_clients
        self.clock = clock
        self._requests = {}
        self._lock = Lock()

    def check(self, client_id: str, endpoint: str) -> tuple[bool, int]:
        now = self.clock()
        window = int(now // self.window_seconds)
        key = (client_id, endpoint)
        limit = self.agent_limit if endpoint == "agent" else self.general_limit
        with self._lock:
            current_window, count = self._requests.get(key, (window, 0))
            if current_window != window:
                count = 0
            if count >= limit:
                retry_after = max(
                    1,
                    self.window_seconds - int(now % self.window_seconds),
                )
                return False, retry_after
            if key not in self._requests and len(self._requests) >= self.max_clients:
                self._prune(window)
                if len(self._requests) >= self.max_clients:
                    oldest_key = next(iter(self._requests))
                    self._requests.pop(oldest_key, None)
            self._requests[key] = (window, count + 1)
            return True, 0

    def _prune(self, current_window: int) -> None:
        expired = [
            key
            for key, (window, _count) in self._requests.items()
            if window < current_window
        ]
        for key in expired:
            self._requests.pop(key, None)
