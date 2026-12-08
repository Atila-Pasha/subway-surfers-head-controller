"""Control Subway Surfers with webcam head turns and nods on Linux."""

import argparse
from collections import deque
from contextlib import ExitStack
from pathlib import Path
import shutil
import signal
from statistics import median, quantiles
import sys
from threading import Condition, Event, Thread
from time import monotonic
from urllib.parse import urlsplit
from urllib.request import getproxies, proxy_bypass

import cv2
import mediapipe as mp
import numpy as np

from camera_exposure import camera_exposure
from head_turn import DEFAULT_NOD_DEGREES, DEFAULT_TURN_DEGREES, HeadTurnDetector, player_pose
from chrome_input import ChromeInput, MAX_KEY_AGE
from x11_windows import WINDOW_CLASS, X11Windows

PROJECT = Path(__file__).resolve().parent
GAME_URL = "https://poki.com/en/g/subway-surfers"
MAX_FRAME_AGE = MAX_KEY_AGE
LOW_LIGHT_LUT = np.rint((np.arange(256, dtype=np.float32) / 255) ** 0.65 * 255).astype(np.uint8)


def prepare_face_image(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Sample brightness sparsely. Leave well-lit frames at their original contrast.
    sample = cv2.cvtColor(rgb[::16, ::16], cv2.COLOR_RGB2GRAY)
    if np.percentile(sample, 90) < 43:
        return cv2.LUT(rgb, LOW_LIGHT_LUT)
    return rgb


class LatestCamera:
    def __init__(self, args):
        self.args = args
        self.condition = Condition()
        self.stopping = Event()
        self.latest = None
        self.error = None
        self.format = None
        self.exposure = None
        self.thread = Thread(target=self._read, name="webcam", daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stopping.set()
        self.thread.join(timeout=1)

    def _read(self):
        cap = cv2.VideoCapture(self.args.camera, cv2.CAP_V4L2)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open /dev/video{self.args.camera}. Check access or close another camera app.")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.args.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.args.height)
            cap.set(cv2.CAP_PROP_FPS, self.args.fps)
            # One buffer stalls this camera while OpenCV dequeues it.
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
            self.format = (
                int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                cap.get(cv2.CAP_PROP_FPS),
            )

            with camera_exposure(self.args.camera, self.args.exposure_ms) as exposure:
                self.exposure = exposure
                sequence = 0
                while not self.stopping.is_set():
                    ok, frame = cap.read()
                    timestamp = monotonic()
                    if not ok:
                        raise RuntimeError("The camera stopped delivering frames.")
                    sequence += 1
                    with self.condition:
                        # Keep only the newest frame if inference falls behind.
                        self.latest = (sequence, timestamp, frame)
                        self.condition.notify()
        except (OSError, RuntimeError, cv2.error) as exc:
            with self.condition:
                self.error = exc
                self.condition.notify()
        finally:
            cap.release()

    def next(self, after):
        with self.condition:
            ready = self.condition.wait_for(
                lambda: self.error or (self.latest and self.latest[0] > after), timeout=3
            )
            if self.error:
                raise RuntimeError(str(self.error))
            if not ready:
                raise RuntimeError("No frame from the camera for three seconds.")
            return self.latest


def browser_proxy_args():
    # A dedicated Chrome profile still needs the proxy configured in this shell.
    proxies = getproxies()
    proxy = proxies.get("https")
    if not proxy or proxy_bypass("poki.com"):
        return []
    try:
        address = urlsplit(proxy if "://" in proxy else f"http://{proxy}")
    except ValueError:
        return []
    if address.scheme not in ("http", "https", "socks4", "socks5") or not address.hostname:
        return []
    if address.username is not None or address.password is not None:
        return []  # Keep credentials out of the browser's process arguments.

    options = [f"--proxy-server={address.scheme}://{address.netloc}"]
    if bypass := proxies.get("no"):
        options.append(f"--proxy-bypass-list={bypass.replace(',', ';')}")
    return options


def open_game(browser, windows):
    if browser is None:
        candidates = ("google-chrome", "chromium", "chromium-browser", "brave-browser")
        browser = next((path for name in candidates if (path := shutil.which(name))), None)
    if browser is None:
        raise RuntimeError("Install Chrome/Chromium or use --browser /path/to/chrome.")
    command = [
        browser,
        "--ozone-platform=x11",
        f"--class={WINDOW_CLASS.decode()}",
        f"--user-data-dir={PROJECT / '.browser-profile'}",
        "--lang=en-US",
        "--no-first-run",
        "--no-default-browser-check",
        *browser_proxy_args(),
        f"--app={GAME_URL}",
    ]
    return ChromeInput(command, GAME_URL, windows)


def summarize(values):
    if not values:
        return "—"
    p95 = quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0]
    return f"{median(values):.1f}/{p95:.1f} ms"


def open_face_landmarker(model):
    tasks = mp.tasks.vision
    options = tasks.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=tasks.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.50,
        min_face_presence_confidence=0.50,
        min_tracking_confidence=0.50,
        output_facial_transformation_matrixes=True,
    )
    return tasks.FaceLandmarker.create_from_options(options)


def run(args):
    model = PROJECT / "models" / "face_landmarker.task"
    if not model.is_file():
        raise RuntimeError("Face model is missing. Run ./setup.sh first.")

    cv2.setNumThreads(1)

    with ExitStack() as stack:
        windows = None if args.diagnose else stack.enter_context(X11Windows())
        keyboard = None
        preview = None
        if not args.no_preview:
            try:
                from face_preview import PreviewProcess
            except ImportError as exc:
                raise RuntimeError("The avatar needs Tkinter and Pillow. Use --no-preview to run without it.") from exc
            preview = PreviewProcess(args.diagnose)
            stack.callback(preview.close)
        landmarker = stack.enter_context(open_face_landmarker(model))
        camera = stack.enter_context(LatestCamera(args))
        sequence, captured, frame = camera.next(0)
        width, height, fps = camera.format
        detector = HeadTurnDetector(args.turn_degrees, args.nod_degrees, args.down_degrees)

        exposure = f", {camera.exposure:g} ms exposure" if camera.exposure is not None else ""
        print(f"Camera: {width}x{height}, {fps:g} fps reported by the driver{exposure}.", flush=True)
        if windows:
            print("Opening the game in Chrome.", flush=True)
            keyboard = stack.enter_context(open_game(args.browser, windows))
            print("Click the game to start. Look straight, then turn left/right or lift/lower your chin.", flush=True)
        else:
            print("Camera diagnostics. Look straight, then turn or nod. No keys will be sent.", flush=True)

        started = last_report = monotonic()
        first_sequence = sequence
        frames = dropped = late = faces = recognized = sent = 0
        calibrated = False
        frame_latencies, key_latencies = deque(maxlen=300), deque(maxlen=300)

        while True:
            # Drop a frame if setup or scheduling already made it too old to act on.
            if monotonic() - captured <= MAX_FRAME_AGE:
                rgb = prepare_face_image(frame)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(image, int(captured * 1000))
                frames += 1
                matrices = result.facial_transformation_matrixes
                faces += bool(matrices)
                pose = player_pose(matrices[0], args.mirrored_camera) if matrices else None
                if monotonic() - captured > MAX_FRAME_AGE:
                    late += 1
                    pose = None
                command = detector.update(pose, captured)
                if not calibrated and detector.center is not None:
                    print("Ready. Neutral head position set.", flush=True)
                    calibrated = True
                if command:
                    recognized += 1
                    if keyboard and keyboard.tap(command, captured):
                        sent += 1
                        key_latencies.append((monotonic() - captured) * 1000)
                    if args.diagnose:
                        angle = detector.pose
                        print(f"{command} (yaw {angle.yaw:+.1f}°, pitch {angle.pitch:+.1f}°)", flush=True)
                frame_latencies.append((monotonic() - captured) * 1000)
                if preview:
                    preview.update(detector.pose, pose is not None, not detector.needs_center, detector.direction)
            else:
                dropped += 1
                detector.update(None, captured)

            now = monotonic()
            finished = args.seconds is not None and now - started >= args.seconds
            if (args.stats or args.diagnose) and (finished or now - last_report >= 5):
                delivery = f"{sent}/{recognized} commands queued" if keyboard else f"{recognized} commands"
                print(
                    f"{(sequence - first_sequence + 1) / (now - started):.1f} capture fps | "
                    f"{frames / (now - started):.1f} processed fps | "
                    f"{dropped} dropped, {late} late | face in {faces}/{frames} frames | "
                    f"{delivery} | read→result p50/p95 {summarize(frame_latencies)} | "
                    f"read→browser queue p50/p95 {summarize(key_latencies)}",
                    flush=True,
                )
                last_report = now
            if finished:
                break
            if keyboard and keyboard.failure:
                raise RuntimeError(keyboard.failure)
            next_sequence, captured, frame = camera.next(sequence)
            dropped += next_sequence - sequence - 1
            sequence = next_sequence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="V4L2 camera index (default: 0)")
    parser.add_argument("--width", type=int, default=640, help="Requested camera width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Requested camera height (default: 480)")
    parser.add_argument("--fps", type=int, default=60, help="Requested camera rate (default: 60)")
    parser.add_argument(
        "--exposure-ms", type=float, default=10,
        help="Manual exposure in milliseconds when supported (default: 10, 0 leaves camera settings alone)",
    )
    parser.add_argument(
        "--turn-degrees", type=float, default=DEFAULT_TURN_DEGREES,
        help="Left/right rotation from neutral in degrees (default: %(default)s)",
    )
    parser.add_argument(
        "--nod-degrees", type=float, default=DEFAULT_NOD_DEGREES,
        help="Jump nod angle in degrees (default: %(default)s). Scales the roll angle unless overridden.",
    )
    parser.add_argument(
        "--down-degrees", type=float,
        help="Override the roll nod angle (default: about 8.5 degrees)",
    )
    parser.add_argument(
        "--mirrored-camera", "--mirror", action="store_true",
        help="Use if the camera already mirrors its frames",
    )
    parser.add_argument("--no-preview", action="store_true", help="Disable the corner avatar")
    parser.add_argument("--browser", help="Path to a Chrome/Chromium binary")
    parser.add_argument("--diagnose", action="store_true", help="Preview and log head motions without opening the game")
    parser.add_argument("--seconds", type=float, help="Stop after this many seconds")
    parser.add_argument("--stats", action="store_true", help="Print throughput and latency every five seconds")
    args = parser.parse_args()
    if args.camera < 0 or min(args.width, args.height, args.fps) <= 0:
        parser.error("Use a nonnegative camera index and positive resolution and FPS.")
    if args.exposure_ms != 0 and not 0.1 <= args.exposure_ms <= 100:
        parser.error("Use an exposure between 0.1 and 100 ms, or 0 to leave it untouched.")
    if not all(
        angle is None or 6 <= angle <= 45 for angle in (args.turn_degrees, args.nod_degrees, args.down_degrees)
    ):
        parser.error("Use turn and nod angles from 6 to 45 degrees.")
    if args.seconds is not None and not 0 < args.seconds < float("inf"):
        parser.error("Use a finite positive duration.")

    def stop(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        run(args)
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
