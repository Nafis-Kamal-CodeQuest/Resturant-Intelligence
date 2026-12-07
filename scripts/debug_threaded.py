"""Quick debug: threaded reader with factory that fails after main cap."""
import time
import numpy as np
from ris_edge.video import FrameSource


class FakeCap:
    def __init__(self, n, fps, opened=True, use_counter=False):
        self.n, self.fps, self._i = n, fps, 0
        self._opened = opened
        self.use_counter = use_counter

    def isOpened(self):
        return self._opened

    def grab(self):
        if self._i >= self.n:
            return False
        time.sleep(1.0 / self.fps)
        self._i += 1
        return True

    def retrieve(self):
        pixel = self._i % 256 if self.use_counter else 1
        return True, np.full((2, 2, 3), pixel, np.uint8)

    def release(self):
        pass


gave_main = False
cap = FakeCap(30, 30, use_counter=True)


def factory(_src):
    global gave_main
    if not gave_main:
        gave_main = True
        return cap
    return FakeCap(0, 1, opened=False)


src = FrameSource(
    "rtsp://x", 2.5,
    capture_factory=factory,
    initial_backoff_s=0.05, max_backoff_s=0.1,
    max_retries=1,
)

t0 = time.monotonic()
count = 0
try:
    for t, f in src.frames():
        count += 1
        wall = time.monotonic() - t0
        print(f"  yield {count}: t={t:.2f}s wall={wall:.2f}s pixel={f[0,0,0]} lag={abs(t-wall):.2f}s")
        time.sleep(0.4)
except ConnectionError as e:
    print("ConnectionError (expected):", e)
print(f"done after {time.monotonic()-t0:.2f}s, {count} frames")
