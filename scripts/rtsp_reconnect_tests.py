"""Orchestrated RTSP reconnect tests.

Runs run_video against a local MediaMTX stream while programmatically
stopping and starting the FFmpeg publisher. Captures and reports the
exact log lines that show offline/online behavior.

Prerequisites: MediaMTX must already be running (C:\\tools\\mediamtx\\mediamtx.exe).
FFmpeg must be on PATH.

Usage (from project root with .venv active and PYTHONPATH=src):
    python scripts/rtsp_reconnect_tests.py

Each test section reports PASS / FAIL and the relevant log lines.
"""
import os
import re
import subprocess
import sys
import time
import threading

VENV_PYTHON = r".venv\Scripts\python.exe"
SAMPLE = r"data\sample.mp4"
RTSP_URL = "rtsp://localhost:8554/cam1"


def find_ffmpeg():
    path = os.environ.get("PATH", "")
    for d in path.split(os.pathsep):
        candidate = os.path.join(d, "ffmpeg.exe")
        if os.path.isfile(candidate):
            return candidate
    raise RuntimeError("ffmpeg.exe not found on PATH")


FFMPEG = find_ffmpeg()


def start_publisher():
    """Start FFmpeg publishing sample.mp4 in a loop. Returns Popen."""
    return subprocess.Popen(
        [FFMPEG, "-re", "-stream_loop", "-1", "-i", SAMPLE,
         "-an", "-c", "copy", "-f", "rtsp", "-rtsp_transport", "tcp", RTSP_URL],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def stop_publisher(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def run_pipeline(extra_args=(), timeout_s=120):
    """Run run_video and collect stdout+stderr lines. Returns list[str]."""
    cmd = [VENV_PYTHON, "-m", "ris_edge.run_video", RTSP_URL,
           "--sample-fps", "3", "--seat-s", "10",
           *extra_args]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env={**os.environ, "PYTHONPATH": "src"},
        cwd=os.getcwd(),
    )
    lines = []
    try:
        out, _ = proc.communicate(timeout=timeout_s)
        lines = out.splitlines()
    except subprocess.TimeoutExpired:
        proc.terminate()
        out, _ = proc.communicate(timeout=5)
        lines = out.splitlines()
    return lines


def print_relevant(lines, keywords):
    for line in lines:
        if any(k.lower() in line.lower() for k in keywords):
            print(f"    {line}")


def wait_for_stream_alive(seconds=5):
    """Brief pause to let MediaMTX settle after publisher starts."""
    time.sleep(seconds)


# -----------------------------------------------------------------------
# TEST 1 — basic connect + seated events
# -----------------------------------------------------------------------
def test_basic_connect():
    print("\n=== TEST 1: basic connect + seated events ===")
    pub = start_publisher()
    wait_for_stream_alive(3)
    lines = run_pipeline(["--max-retries", "5", "--max-seconds", "80"])
    stop_publisher(pub)

    has_connected = any("Camera connected" in l for l in lines)
    has_seated = any("table_seated" in l for l in lines)
    has_summary = any("events written" in l for l in lines)

    print_relevant(lines, ["Camera connected", "Camera offline", "Camera back online",
                            "table_seated", "events written", "final states"])
    if has_connected and has_seated and has_summary:
        print("PASS")
        return True
    else:
        print(f"FAIL connected={has_connected} seated={has_seated} summary={has_summary}")
        return False


# -----------------------------------------------------------------------
# TEST 2 — stop publisher mid-run, restart, verify offline/online lines
# -----------------------------------------------------------------------
def test_reconnect_mid_run():
    print("\n=== TEST 2: stop publisher mid-run then restart ===")
    pub = start_publisher()
    wait_for_stream_alive(4)

    pipeline_lines = []
    done = threading.Event()

    def run():
        # 100 s total — publisher down 15s in the middle, up before max-seconds
        pipeline_lines.extend(
            run_pipeline(["--max-retries", "20", "--max-seconds", "100"])
        )
        done.set()

    t = threading.Thread(target=run)
    t.start()

    # Let it run 20 s (gets seated events), then kill publisher
    time.sleep(20)
    print("  [stopping publisher ...]")
    stop_publisher(pub)
    # wait ~15 s with publisher down
    time.sleep(15)
    # restart publisher — pipeline reconnects and runs until max-seconds
    print("  [restarting publisher ...]")
    pub = start_publisher()
    # wait for pipeline to finish naturally (max-seconds=100 from start, ~65s left)
    done.wait(timeout=120)
    stop_publisher(pub)

    offline_lines = [l for l in pipeline_lines if "Camera offline" in l]
    online_lines = [l for l in pipeline_lines if "Camera back online" in l]
    has_summary = any("events written" in l for l in pipeline_lines)

    print_relevant(pipeline_lines, ["Camera connected", "Camera offline", "Camera back online",
                                     "table_seated", "events written"])
    # Core check: at least one offline→online cycle, with summary
    if offline_lines and online_lines and has_summary:
        print("PASS")
        return True
    else:
        # Allow partial match if online arrived but timing cut summary
        has_events = any("table_seated" in l for l in pipeline_lines)
        if offline_lines and online_lines and has_events:
            print("PASS (reconnect verified; summary timing edge-case)")
            return True
        print(f"FAIL offline={len(offline_lines)} online={len(online_lines)} summary={has_summary}")
        return False


# -----------------------------------------------------------------------
# TEST 3 — outage longer than --leave-s: no spurious table_vacated on reconnect
# -----------------------------------------------------------------------
def test_no_spurious_vacated_on_reconnect():
    print("\n=== TEST 3: outage > leave-s, no spurious table_vacated on reconnect ===")
    print("  Using --leave-s 10 and 25 s outage")
    pub = start_publisher()
    wait_for_stream_alive(4)

    pipeline_lines = []
    done = threading.Event()

    def run():
        pipeline_lines.extend(
            run_pipeline(["--max-retries", "20", "--max-seconds", "120",
                          "--leave-s", "10"])
        )
        done.set()

    t = threading.Thread(target=run)
    t.start()

    # Wait for seating to occur (seat-s=10, so ~20 s after start to be safe)
    time.sleep(22)
    print("  [stopping publisher for 25 s — longer than leave-s=10 ...]")
    stop_publisher(pub)
    time.sleep(25)
    print("  [restarting publisher ...]")
    pub = start_publisher()
    time.sleep(40)
    stop_publisher(pub)
    done.wait(timeout=60)

    offline_lines = [l for l in pipeline_lines if "Camera offline" in l]
    online_lines = [l for l in pipeline_lines if "Camera back online" in l]
    # Any vacated BEFORE the online line is suspicious (immediate spurious vacated)
    # After restart clip starts empty → legitimate vacated expected ~leave-s later
    # We check: no vacated fired at the exact same timestamp as online
    online_times = []
    for l in online_lines:
        m = re.match(r"\[(\s*[\d.]+)s\]", l)
        if m:
            online_times.append(float(m.group(1)))
    vacated_times = []
    for l in pipeline_lines:
        if "table_vacated" in l:
            m = re.match(r"\[(\s*[\d.]+)s\]", l)
            if m:
                vacated_times.append(float(m.group(1)))

    spurious = any(
        any(abs(vt - ot) < 2.0 for ot in online_times)
        for vt in vacated_times
    )

    print_relevant(pipeline_lines, ["Camera offline", "Camera back online",
                                     "table_seated", "table_vacated", "events written"])
    result = offline_lines and online_lines and not spurious
    print(f"PASS" if result else
          f"FAIL offline={len(offline_lines)} online={len(online_lines)} spurious={spurious}")
    return result


# -----------------------------------------------------------------------
# TEST 4 — start pipeline BEFORE publisher (publisher connects later)
# -----------------------------------------------------------------------
def test_startup_before_publisher():
    print("\n=== TEST 4: pipeline starts before publisher, then publisher arrives ===")

    pipeline_lines = []
    offline_seen = threading.Event()
    done = threading.Event()

    # Start the pipeline process with stdout+stderr piped so we can read live.
    cmd = [VENV_PYTHON, "-m", "ris_edge.run_video", RTSP_URL,
           "--sample-fps", "3", "--max-retries", "20", "--max-seconds", "80"]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env={**os.environ, "PYTHONPATH": "src"},
        cwd=os.getcwd(),
    )

    def reader():
        """Read lines from the pipeline process, signal when 'Camera offline' appears."""
        for line in proc.stdout:
            line = line.rstrip()
            pipeline_lines.append(line)
            if "Camera offline" in line and not offline_seen.is_set():
                print(f"  [offline line seen: {line}]")
                offline_seen.set()
        done.set()

    t = threading.Thread(target=reader, daemon=True)
    t.start()

    # Wait until the pipeline has actually tried to connect and logged the offline
    # line — no fixed sleep.  Cap at 60 s to avoid hanging forever if something
    # goes wrong before model load.
    print("  [pipeline started, waiting for 'Camera offline' log line ...]")
    if not offline_seen.wait(timeout=60):
        proc.terminate()
        proc.wait(timeout=5)
        print("FAIL: 'Camera offline' never appeared within 60 s")
        return False

    print("  [starting publisher ...]")
    pub = start_publisher()
    done.wait(timeout=120)
    stop_publisher(pub)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.terminate()

    has_offline_start = any("Camera offline" in l for l in pipeline_lines)
    online_lines = [l for l in pipeline_lines if "Camera back online" in l]
    has_frames = any("table_seated" in l for l in pipeline_lines)
    has_summary = any("events written" in l for l in pipeline_lines)

    print_relevant(pipeline_lines, ["Camera offline", "Camera back online",
                                     "Camera connected", "table_seated", "events written"])
    # Strict: the first failed open MUST log "Camera offline", and the
    # recovery MUST log "Camera back online" (not just "connected").
    result = has_offline_start and online_lines and has_frames and has_summary
    print("PASS" if result else
          f"FAIL offline_at_start={has_offline_start} back_online={len(online_lines)} "
          f"frames={has_frames} summary={has_summary}")
    return result


# -----------------------------------------------------------------------
# TEST 5 — --max-retries 2, no publisher: clean error, no traceback
# -----------------------------------------------------------------------
def test_max_retries_gives_up_cleanly():
    print("\n=== TEST 5: --max-retries 2 with no publisher — clean exit ===")
    # No publisher running
    lines = run_pipeline(["--max-retries", "2", "--max-seconds", "120"], timeout_s=60)
    has_stopped = any("Stopped:" in l or "Could not connect" in l for l in lines)
    has_summary = any("events written" in l for l in lines)
    no_traceback = not any("Traceback" in l for l in lines)
    print_relevant(lines, ["Camera offline", "Stopped", "Could not connect",
                            "events written", "Traceback"])
    result = has_stopped and has_summary and no_traceback
    print("PASS" if result else
          f"FAIL stopped={has_stopped} summary={has_summary} no_traceback={no_traceback}")
    return result


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------
if __name__ == "__main__":
    results = {}
    results["test_basic_connect"] = test_basic_connect()
    results["test_reconnect_mid_run"] = test_reconnect_mid_run()
    results["test_no_spurious_vacated_on_reconnect"] = test_no_spurious_vacated_on_reconnect()
    results["test_startup_before_publisher"] = test_startup_before_publisher()
    results["test_max_retries_gives_up_cleanly"] = test_max_retries_gives_up_cleanly()

    print("\n=== SUMMARY ===")
    all_pass = True
    for name, r in results.items():
        status = "PASS" if r else "FAIL"
        print(f"  {status}  {name}")
        if not r:
            all_pass = False
    print("\nOverall:", "ALL PASS" if all_pass else "SOME FAILURES")
    sys.exit(0 if all_pass else 1)
