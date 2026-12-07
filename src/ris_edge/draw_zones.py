import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .zone_builder import PolygonBuilder

MAX_W = 1280
FONT = cv2.FONT_HERSHEY_SIMPLEX


def grab_frame(video: str, at_s: float) -> np.ndarray:
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video}")
    cap.set(cv2.CAP_PROP_POS_MSEC, at_s * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Could not read a frame at that time")
    return frame


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("video", nargs="?", default="data/sample.mp4")
    p.add_argument("at_s", nargs="?", type=float, default=0.0,
                   help="time in the video (seconds) to take the snapshot from")
    p.add_argument("--camera", default="cam_1", help="camera id stored with every table")
    p.add_argument("--out", default="data/zones.json")
    args = p.parse_args()
    out = Path(args.out)

    frame = grab_frame(args.video, args.at_s)
    scale = min(1.0, MAX_W / frame.shape[1])
    builder = PolygonBuilder(camera_id=args.camera)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            builder.add_point(x / scale, y / scale)  # store original-pixel coords

    win = "Draw table zones"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    def to_view(points):
        return [(int(x * scale), int(y * scale)) for x, y in points]

    print("Left-click: add point | Enter: finish table | u: undo point | s: save+quit | q/Esc: quit")
    while True:
        view = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame.copy()
        for table_id, poly in builder.finished:
            pts = to_view(poly)
            cv2.polylines(view, [np.array(pts, np.int32)], True, (0, 255, 0), 2)
            cv2.putText(view, table_id, pts[0], FONT, 0.8, (0, 255, 0), 2)
        if builder.current:
            pts = to_view(builder.current)
            cv2.polylines(view, [np.array(pts, np.int32)], False, (0, 255, 255), 2)
            for pt in pts:
                cv2.circle(view, pt, 4, (0, 255, 255), -1)
        cv2.imshow(win, view)

        key = cv2.waitKey(30) & 0xFF
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in (13, ord("n")):
            if builder.finish() is None:
                print("Need at least 3 points")
        elif key == ord("u"):
            builder.undo()
        elif key == ord("s"):
            builder.finish()  # close an unfinished polygon (no-op if < 3 points)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(builder.to_dict(), indent=2), encoding="utf-8")
            print(f"Saved {len(builder.finished)} table(s) for {args.camera} to {out}")
            break
        elif key in (27, ord("q")):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()