import time

import cv2
import numpy as np
import pytest

from ris_edge.video import FrameSource, redact_source


def make_video(path, fps=10, seconds=3, size=(64, 48)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(fps * seconds):
        w.write(np.full((size[1], size[0], 3), (i * 5) % 255, np.uint8))
    w.release()


def test_samples_at_requested_rate(tmp_path):
    p = tmp_path / "v.avi"
    make_video(p)
    out = list(FrameSource(p, sample_fps=5).frames())
    assert 14 <= len(out) <= 16
    assert out[0][0] == 0.0
    assert out[0][1].shape == (48, 64, 3)
    times = [t for t, _ in out]
    assert times == sorted(times)


def test_sample_rate_above_native_yields_every_frame(tmp_path):
    p = tmp_path / "v.avi"
    make_video(p)
    assert len(list(FrameSource(p, sample_fps=30).frames())) == 30


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(FrameSource(tmp_path / "nope.avi").frames())


# ---- live / reconnect tests: fake camera + fake clock, no real network ----

def live_source(caps, **kw):
    """Build a FrameSource backed by a sequence of fake caps (real clock + real sleep)."""
    it = iter(caps)

    def factory(src):
        return next(it, FakeCap(n_frames=0, opened=False))

    return FrameSource(
        "rtsp://cam/stream", sample_fps=5, capture_factory=factory,
        initial_backoff_s=0.05, max_backoff_s=0.2, **kw,
    )


class FakeCap:
    """Delivers n_frames frames at real_fps using real time.sleep, then drops.

    opened=False simulates a cap that cannot connect.
    If use_counter=True, each frame's pixel encodes self._i % 256 (useful for
    detecting duplicate yields). Otherwise encodes cap_id (useful for identifying
    which cap a frame came from across reconnects).
    """

    def __init__(self, n_frames=0, opened=True, real_fps=50, cap_id=0, use_counter=False):
        self.n_frames = n_frames
        self._opened = opened
        self.real_fps = real_fps
        self.cap_id = cap_id
        self.use_counter = use_counter
        self._i = 0
        self.released = False

    def isOpened(self):
        return self._opened

    def grab(self):
        if self._i >= self.n_frames:
            return False
        time.sleep(1.0 / self.real_fps)
        self._i += 1
        return True

    def retrieve(self):
        pixel = self._i % 256 if self.use_counter else self.cap_id
        return True, np.full((2, 2, 3), pixel, np.uint8)

    def release(self):
        self.released = True


def test_live_reconnects_after_loss_and_records_outage():
    # Cap 1 delivers 10 frames, then drops.
    # Cap 2 (opened=False) simulates a failed reconnect attempt.
    # Cap 3 delivers 10 more frames.
    # After that all caps are exhausted → ConnectionError (max_retries=1 on empty).
    caps = [
        FakeCap(n_frames=10, opened=True,  cap_id=1),
        FakeCap(n_frames=0,  opened=False, cap_id=2),
        FakeCap(n_frames=10, opened=True,  cap_id=3),
    ]
    src = live_source(caps, max_retries=1)
    got = []
    with pytest.raises(ConnectionError):
        for t, frame in src.frames():
            got.append((t, int(frame[0, 0, 0])))

    ids = [i for _, i in got]
    times = [t for t, _ in got]

    # Must have seen frames from both working caps.
    assert 1 in ids
    assert 3 in ids
    # Timestamps monotonically increasing.
    assert times == sorted(times)
    # Gap between last cap-1 frame and first cap-3 frame reflects the outage.
    last_1  = max(t for t, i in got if i == 1)
    first_3 = min(t for t, i in got if i == 3)
    assert first_3 > last_1
    # One outage recorded.
    assert len(src.outages) == 1
    start, end = src.outages[0]
    assert end > start


def test_live_starts_offline_then_connects_and_fires_callbacks():
    # First two open attempts fail, third delivers 5 frames, then all fail.
    offline_calls: list[float] = []
    online_calls:  list[tuple] = []

    connect_count = 0

    class SequencedCap2:
        def __init__(self):
            nonlocal connect_count
            connect_count += 1
            # Only the third attempt succeeds; all others fail.
            self._succeed = (connect_count == 3)
            self._i = 0

        def isOpened(self):
            return self._succeed

        def grab(self):
            if self._i >= 5:
                return False
            time.sleep(1.0 / 50)
            self._i += 1
            return True

        def retrieve(self):
            return True, np.full((2, 2, 3), 3, np.uint8)

        def release(self):
            pass

    src = FrameSource(
        "rtsp://cam/stream", sample_fps=5,
        capture_factory=lambda _: SequencedCap2(),
        initial_backoff_s=0.05, max_backoff_s=0.2,
        max_retries=3,
        on_offline=lambda t: offline_calls.append(t),
        on_online=lambda t, d: online_calls.append((t, d)),
    )
    got = []
    with pytest.raises(ConnectionError):
        for t, frame in src.frames():
            got.append(int(frame[0, 0, 0]))

    # Got frames from the third cap.
    assert set(got) == {3}
    # on_offline fired at least once (at startup).
    assert len(offline_calls) >= 1
    # on_online fired once (when the third cap connected).
    assert len(online_calls) == 1
    outage_duration = online_calls[0][1]
    assert outage_duration > 0


def test_live_gives_up_after_max_retries():
    src = live_source([], max_retries=2)
    with pytest.raises(ConnectionError):
        list(src.frames())


def test_redact_source_hides_credentials():
    assert redact_source("rtsp://admin:secret@192.168.1.10:554/stream") == \
        "rtsp://***@192.168.1.10:554/stream"
    assert redact_source("rtsp://192.168.1.10:554/stream") == "rtsp://192.168.1.10:554/stream"
    assert redact_source("data/sample.mp4") == "data/sample.mp4"


# ---- live open/read timeout parameters (no real network; factory-captured) ----

def test_live_default_timeouts_are_10s_open_15s_read(monkeypatch):
    """When no timeout params are given, the defaults (10 000 ms open, 15 000 ms read)
    are passed to VideoCapture.  Monkeypatches cv2.VideoCapture to record the call
    without touching the network."""
    import ris_edge.video as video_mod

    recorded = {}

    class StubCap:
        def isOpened(self):
            return False

        def release(self):
            pass

    def fake_videocapture(*args, **kwargs):
        recorded["args"] = args
        recorded["kwargs"] = kwargs
        return StubCap()

    monkeypatch.setattr(video_mod.cv2, "VideoCapture", fake_videocapture)

    src = video_mod.FrameSource("rtsp://localhost:8554/cam1", sample_fps=5, max_retries=0)
    with pytest.raises(ConnectionError):
        list(src.frames())

    # defaults must be the documented values
    params = list(recorded["kwargs"]["params"])
    i = params.index(video_mod.cv2.CAP_PROP_OPEN_TIMEOUT_MSEC)
    assert params[i + 1] == video_mod._DEFAULT_OPEN_TIMEOUT_MS  # 10 000
    j = params.index(video_mod.cv2.CAP_PROP_READ_TIMEOUT_MSEC)
    assert params[j + 1] == video_mod._DEFAULT_READ_TIMEOUT_MS  # 15 000


def test_live_timeout_params_passed_to_video_capture(monkeypatch):
    """The real (non-factory) live path builds cv2.VideoCapture with timeout params.

    We monkeypatch cv2.VideoCapture with a stub that records its arguments and
    reports 'not opened', so _make_capture is exercised end to end without any
    network access.
    """
    import ris_edge.video as video_mod

    recorded = {}

    class StubCap:
        def isOpened(self):
            return False

        def release(self):
            pass

    def fake_videocapture(*args, **kwargs):
        recorded["args"] = args
        recorded["kwargs"] = kwargs
        return StubCap()

    monkeypatch.setattr(video_mod.cv2, "VideoCapture", fake_videocapture)

    src = video_mod.FrameSource(
        "rtsp://localhost:8554/cam1", sample_fps=5,
        max_retries=0, open_timeout_ms=7000, read_timeout_ms=9000,
    )
    with pytest.raises(ConnectionError):
        list(src.frames())

    args = recorded["args"]
    kwargs = recorded["kwargs"]
    assert args[0] == "rtsp://localhost:8554/cam1"
    assert args[1] == video_mod.cv2.CAP_FFMPEG
    params = list(kwargs["params"])
    # params is a flat [prop, value, prop, value] list
    assert video_mod.cv2.CAP_PROP_OPEN_TIMEOUT_MSEC in params
    assert video_mod.cv2.CAP_PROP_READ_TIMEOUT_MSEC in params
    i = params.index(video_mod.cv2.CAP_PROP_OPEN_TIMEOUT_MSEC)
    assert params[i + 1] == 7000
    j = params.index(video_mod.cv2.CAP_PROP_READ_TIMEOUT_MSEC)
    assert params[j + 1] == 9000


def test_live_zero_timeouts_open_plain(monkeypatch):
    """open_timeout_ms=0 and read_timeout_ms=0 fall back to a plain
    VideoCapture(source) call (OpenCV defaults)."""
    import ris_edge.video as video_mod

    recorded = {}

    class StubCap:
        def isOpened(self):
            return False

        def release(self):
            pass

    def fake_videocapture(*args, **kwargs):
        recorded["args"] = args
        recorded["kwargs"] = kwargs
        return StubCap()

    monkeypatch.setattr(video_mod.cv2, "VideoCapture", fake_videocapture)

    src = video_mod.FrameSource(
        "rtsp://localhost:8554/cam1", sample_fps=5,
        max_retries=0, open_timeout_ms=0, read_timeout_ms=0,
    )
    with pytest.raises(ConnectionError):
        list(src.frames())
    # single positional arg, no params
    assert recorded["args"] == ("rtsp://localhost:8554/cam1",)


def test_file_source_ignores_timeout_params(monkeypatch, tmp_path):
    """A file source must NOT be forced through the FFMPEG-with-params path:
    it calls plain VideoCapture(source) so the default (MSMF) backend is used."""
    import cv2
    import ris_edge.video as video_mod

    recorded = {}

    def make_video(path, fps=10, seconds=1, size=(64, 48)):
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
        for i in range(fps * seconds):
            w.write(np.full((size[1], size[0], 3), i % 255, np.uint8))
        w.release()

    p = tmp_path / "v.avi"
    make_video(p)

    real_videocapture = cv2.VideoCapture

    def fake_videocapture(*args, **kwargs):
        recorded["args"] = args
        return real_videocapture(*args, **kwargs)

    monkeypatch.setattr(video_mod.cv2, "VideoCapture", fake_videocapture)

    n = len(list(video_mod.FrameSource(p, sample_fps=30).frames()))
    assert n == 10
    assert recorded["args"] == (str(p),)  # plain single-argument call


# ---- threaded reader tests ----

def test_threaded_reader_no_duplicate_frames_and_bounded_lag():
    """Producer at 30 fps, consumer sleeping 400 ms per frame.

    Asserts:
    - No frame is yielded twice (checked via sequence counter embedded in frame pixel).
    - Timestamps increase monotonically.
    - Every yielded timestamp is within 1 s of the producer's real elapsed time
      at that moment (no growing backlog).
    - At least some frames are skipped (consumer is much slower than producer).
    """
    n_producer_frames = 90           # 3 s of 30-fps content
    consumer_sleep_s  = 0.40         # ~2.5 fps consumer (slower than 30 fps producer)
    sample_fps        = 2.5
    producer_fps      = 30.0

    cap = FakeCap(n_frames=n_producer_frames, real_fps=producer_fps, cap_id=1, use_counter=True)
    gave_main = False

    def factory(_src):
        nonlocal gave_main
        if not gave_main:
            gave_main = True
            return cap
        return FakeCap(n_frames=0, opened=False)  # all subsequent opens fail → ConnectionError

    test_start = time.monotonic()

    src = FrameSource(
        "rtsp://cam/stream",
        sample_fps=sample_fps,
        capture_factory=factory,
        initial_backoff_s=0.05, max_backoff_s=0.1,
        max_retries=1,   # give up after one failed reconnect once producer finishes
    )

    yielded_seq    = []
    yielded_times  = []

    with pytest.raises(ConnectionError):   # reader gives up after max_retries once producer ends
        for t, frame in src.frames():
            wall_now = time.monotonic()
            producer_elapsed = wall_now - test_start
            assert abs(t - producer_elapsed) < 1.0, (
                f"timestamp {t:.3f}s is more than 1 s away from real elapsed "
                f"{producer_elapsed:.3f}s — backlog growing"
            )
            yielded_times.append(t)
            yielded_seq.append(int(frame[0, 0, 0]))
            time.sleep(consumer_sleep_s)

    # No duplicate sequence values (each frame pixel encodes cap._i % 256).
    assert len(yielded_seq) == len(set(yielded_seq)), \
        f"duplicate frame yielded: {yielded_seq}"

    # Monotonically increasing timestamps.
    assert yielded_times == sorted(yielded_times)

    # Consumer is slower than producer → some frames must have been skipped.
    # Producer sends 90 frames at 30 fps = 3 s.
    # Consumer at 2.5 fps over 3 s yields at most ~12 frames.
    assert len(yielded_seq) <= 12, f"too many frames: {len(yielded_seq)} (expected ≤12)"

    # At least a few frames were actually yielded.
    assert len(yielded_seq) >= 2


def test_threaded_reader_connection_error_propagates():
    """ConnectionError from the reader thread reaches the generator."""
    src = FrameSource(
        "rtsp://cam/stream",
        sample_fps=5,
        capture_factory=lambda _: FakeCap(n_frames=0, opened=False),
        initial_backoff_s=0.05, max_backoff_s=0.1,
        max_retries=1,
    )
    with pytest.raises(ConnectionError):
        list(src.frames())


def test_threaded_reader_offline_then_online_callbacks():
    """Reader thread fires on_offline / on_online callbacks correctly."""
    offline_times: list[float] = []
    online_info:   list[tuple] = []

    connect_count = 0

    class SequencedCap:
        """First open fails; second open succeeds and delivers 10 frames; all after fail."""
        def __init__(self):
            nonlocal connect_count
            connect_count += 1
            self._succeed = (connect_count == 2)
            self._i = 0

        def isOpened(self):
            return self._succeed

        def grab(self):
            if self._i >= 10:
                return False
            time.sleep(1.0 / 30)
            self._i += 1
            return True

        def retrieve(self):
            return True, np.zeros((2, 2, 3), np.uint8)

        def release(self):
            pass

    src = FrameSource(
        "rtsp://cam/stream",
        sample_fps=5,
        capture_factory=lambda _: SequencedCap(),
        initial_backoff_s=0.05, max_backoff_s=0.1,
        max_retries=2,
        on_offline=lambda t: offline_times.append(t),
        on_online=lambda t, d: online_info.append((t, d)),
    )

    frames = []
    with pytest.raises(ConnectionError):
        for t, frame in src.frames():
            frames.append(frame)
    assert len(frames) >= 1
    assert len(offline_times) >= 1   # fired at startup failure
    assert len(online_info)   == 1   # fired once when second cap connected
    assert len(src.outages)   == 1
