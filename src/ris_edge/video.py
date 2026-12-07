from __future__ import annotations

import logging
import re
import threading
import time
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

log = logging.getLogger(__name__)

_CREDENTIALS = re.compile(r"(?<=//)[^/@\s]*@")

# Default timeouts for live RTSP streams.
# Without these, cv2.VideoCapture blocks ~30–45 s when the camera is unreachable
# (confirmed experimentally: default open blocks ~42 s, default read stall blocks
# ~30 s per grab() call).  10 s open / 15 s read are generous enough for real
# cameras on a LAN but keep reconnect loops responsive.
_DEFAULT_OPEN_TIMEOUT_MS = 10_000
_DEFAULT_READ_TIMEOUT_MS = 15_000


def redact_source(source: str) -> str:
    """Hide user:password in a stream URL so credentials never reach logs (NFR-14)."""
    return _CREDENTIALS.sub("***@", source)


class FrameSource:
    """Yields (timestamp_s, frame) sampled at ~sample_fps.

    Files: timestamp is video time (frame_index / native fps), so replay can run
    faster than real time. A file that ends or fails just ends the iteration.

    Live RTSP: timestamp is seconds since start. If the stream drops (or cannot be
    opened), the source logs the outage and reconnects with exponential backoff.
    Outages are kept in `self.outages` as (start_s, end_s) pairs, and the optional
    on_offline(t) / on_online(t, outage_s) callbacks fire so later phases can emit
    camera_offline / camera_online events. max_retries is the number of consecutive
    failed connection attempts allowed before ConnectionError (None = retry forever).

    OpenCV connect / read timeouts (live streams only):
        open_timeout_ms (default 10 000): how long cv2.VideoCapture() blocks when
            the server is unreachable. Without this, OpenCV defaults to ~30–42 s.
        read_timeout_ms (default 15 000): how long grab() blocks when no frame
            arrives (a stalled stream). Without this, OpenCV defaults to ~30 s per
            call, effectively blocking the reconnect loop indefinitely.
        Both are passed via the CAP_PROP_OPEN_TIMEOUT_MSEC / CAP_PROP_READ_TIMEOUT_MSEC
        constructor params (requires OpenCV ≥ 4.1 with the FFMPEG backend).
        Set either to 0 to use OpenCV defaults (not recommended for production).
        These parameters are bypassed when capture_factory is injected (fake camera
        in tests), so all existing tests continue to pass without change.

    Timing notes:
        - Stall detection latency: when the publisher stalls without dropping the
          connection, grab() blocks until read_timeout_ms expires before returning
          False. With the default 15 s read timeout, stall detection takes up to
          15 s. Tune lower via read_timeout_ms if faster detection is needed.
        - Outage start time: offline_since is recorded when the failure is first
          detected (the first failed open() or grab()), not when the stream
          actually stopped sending frames. The gap between the stream stalling
          and detection is at most read_timeout_ms.

    Live RTSP frame handling (reader thread):
        A background reader thread owns the capture and loops grab()/retrieve() as
        fast as frames arrive.  After each successful retrieve() it stores
        (grab_time, frame) in a single "_latest" slot, overwriting the previous one.
        grab_time is self._clock() taken right after grab() returns.

        The frames() generator wakes every 1/sample_fps seconds, reads _latest, and
        yields (grab_time - start, frame).  It never yields the same frame object
        twice.  If detection is slower than the interval, the next sample takes the
        newest available frame and skips everything in between — frames are never
        queued.

        ConnectionError and other fatal exceptions from the reader thread are
        forwarded to the generator via a one-item exception slot and re-raised there.
    """

    def __init__(
        self,
        source: str | Path,
        sample_fps: float = 5.0,
        *,
        capture_factory: Callable | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        initial_backoff_s: float = 1.0,
        max_backoff_s: float = 30.0,
        max_retries: int | None = None,
        on_offline: Callable[[float], None] | None = None,
        on_online: Callable[[float, float], None] | None = None,
        open_timeout_ms: int = _DEFAULT_OPEN_TIMEOUT_MS,
        read_timeout_ms: int = _DEFAULT_READ_TIMEOUT_MS,
    ):
        if sample_fps <= 0:
            raise ValueError("sample_fps must be > 0")
        self.source = str(source)
        self.sample_fps = sample_fps
        self.is_live = self.source.lower().startswith(("rtsp://", "rtsps://"))
        self.outages: list[tuple[float, float]] = []
        self._capture_factory = capture_factory  # None → real cv2.VideoCapture (with timeouts for live)
        self._sleep = sleep           # used by both reader thread (backoff) and generator (interval)
        self._clock = clock
        self.initial_backoff_s = initial_backoff_s
        self.max_backoff_s = max_backoff_s
        self.max_retries = max_retries
        self.on_offline = on_offline
        self.on_online = on_online
        self.open_timeout_ms = open_timeout_ms
        self.read_timeout_ms = read_timeout_ms
        self._name = redact_source(self.source)

    def frames(self) -> Iterator[tuple[float, np.ndarray]]:
        if self.is_live:
            yield from self._live_frames()
        else:
            yield from self._file_frames()

    def _make_capture(self):
        """Build the capture object. Tests can inject capture_factory; live
        streams get explicit Open/Read timeouts so a dead camera cannot block
        the reconnect loop for 30–45 s per attempt (verified on this install)."""
        if self._capture_factory is not None:
            return self._capture_factory(self.source)
        if self.is_live:
            params = []
            if self.open_timeout_ms > 0:
                params.extend([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.open_timeout_ms])
            if self.read_timeout_ms > 0:
                params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.read_timeout_ms])
            if params:
                return cv2.VideoCapture(self.source, cv2.CAP_FFMPEG, params=params)
        return cv2.VideoCapture(self.source)

    def _file_frames(self) -> Iterator[tuple[float, np.ndarray]]:
        if not Path(self.source).exists():
            raise FileNotFoundError(self.source)
        cap = self._make_capture()
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {self.source}")
        try:
            native_fps = cap.get(cv2.CAP_PROP_FPS)
            if native_fps <= 0:
                raise RuntimeError("Video reports no frame rate")
            interval = 1.0 / self.sample_fps
            next_t = 0.0
            idx = 0
            while cap.grab():
                t = idx / native_fps
                idx += 1
                if t + 1e-9 >= next_t:
                    ok, frame = cap.retrieve()
                    if not ok:
                        break
                    yield t, frame
                    next_t += interval
        finally:
            cap.release()

    def _live_frames(self) -> Iterator[tuple[float, np.ndarray]]:
        start = self._clock()

        # Shared state between reader thread and generator.
        # _latest: (grab_time_absolute, frame) or None — written by reader, read by generator.
        # _error:  exception instance to re-raise in generator, or None.
        # _stop:   set by generator to tell reader to exit cleanly.
        _latest_lock = threading.Lock()
        _latest: list = [None]       # [None | (float, np.ndarray)]
        _error:  list = [None]       # [None | BaseException]
        _stop = threading.Event()

        def _reader() -> None:
            cap = None
            offline_since: float | None = None
            backoff = self.initial_backoff_s
            failures = 0
            seq = 0

            def go_offline() -> None:
                nonlocal offline_since
                if offline_since is None:
                    offline_since = self._clock() - start
                    log.warning("Camera offline: %s", self._name)
                    if self.on_offline:
                        self.on_offline(offline_since)

            try:
                while not _stop.is_set():
                    if cap is None:
                        cap = self._make_capture()
                        if not cap.isOpened():
                            cap.release()
                            cap = None
                            go_offline()
                            failures += 1
                            if self.max_retries is not None and failures > self.max_retries:
                                raise ConnectionError(
                                    f"Could not connect to {self._name} "
                                    f"after {self.max_retries} retries"
                                )
                            self._sleep(backoff)
                            backoff = min(backoff * 2, self.max_backoff_s)
                            continue
                        now = self._clock() - start
                        if offline_since is not None:
                            self.outages.append((offline_since, now))
                            log.warning("Camera back online: %s (offline for %.1f s)",
                                        self._name, now - offline_since)
                            if self.on_online:
                                self.on_online(now, now - offline_since)
                            offline_since = None
                        else:
                            log.info("Camera connected: %s", self._name)

                    if not cap.grab():
                        cap.release()
                        cap = None
                        go_offline()
                        self._sleep(backoff)
                        continue

                    grab_time = self._clock()
                    backoff = self.initial_backoff_s
                    failures = 0

                    ok, frame = cap.retrieve()
                    if not ok:
                        cap.release()
                        cap = None
                        go_offline()
                        self._sleep(backoff)
                        continue

                    seq += 1
                    with _latest_lock:
                        _latest[0] = (grab_time, frame, seq)

            except BaseException as exc:
                _error[0] = exc
            finally:
                if cap is not None:
                    cap.release()

        t = threading.Thread(target=_reader, name="rtsp-reader", daemon=True)
        t.start()

        interval = 1.0 / self.sample_fps
        next_wake = self._clock() + interval
        last_seq = -1   # sequence counter: skip if same as last yielded

        try:
            while True:
                # Sleep until the next sample time.
                now = self._clock()
                wait = next_wake - now
                if wait > 0:
                    self._sleep(wait)
                next_wake += interval
                # Keep next_wake from drifting behind real time (e.g. after a long detection).
                now = self._clock()
                if next_wake < now:
                    next_wake = now + interval

                # Re-raise any reader thread exception.
                if _error[0] is not None:
                    raise _error[0]

                # Reader thread finished without error means stream ended.
                if not t.is_alive() and _error[0] is None:
                    # Yield whatever is still in the slot, then stop.
                    with _latest_lock:
                        slot = _latest[0]
                    if slot is not None and slot[2] != last_seq:
                        grab_time, frame, seq = slot
                        last_seq = seq
                        yield grab_time - start, frame
                    break

                with _latest_lock:
                    slot = _latest[0]

                if slot is None:
                    continue  # no frame yet
                grab_time, frame, seq = slot
                if seq == last_seq:
                    continue  # same frame as last sample, skip
                last_seq = seq
                yield grab_time - start, frame

        finally:
            _stop.set()
            t.join(timeout=max(2.0, self.max_backoff_s))