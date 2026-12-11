"""Control Subway Surfers with webcam head turns and nods."""

import argparse
from collections import deque
from contextlib import ExitStack, nullcontext
import os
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

from face_tracking import PlayerTracker
from head_turn import DEFAULT_NOD_DEGREES, DEFAULT_TURN_DEGREES, HeadTurnDetector
from chrome_input import ChromeInput, MAX_KEY_AGE, MEMORY_CHECK_INTERVAL
WINDOWS = sys.platform == "win32"
if WINDOWS:
    from win32_windows import Win32Windows as GameWindows
else:
    from camera_exposure import camera_exposure
    from x11_windows import WINDOW_CLASS, X11Windows as GameWindows

PROJECT = Path(__file__).resolve().parent
GAME_URL = "https://poki.com/en/g/subway-surfers"
MAX_FRAME_AGE = MAX_KEY_AGE
LOW_LIGHT_LUT = np.rint((np.arange(256, dtype=np.float32) / 255) ** 0.65 * 255).astype(np.uint8)
INFERENCE_DUTY_LIMIT = 0.82


class InferenceBudget:
    """Leave time for Chrome and capture when detection runs continuously."""

    def __init__(self, now):
        self.available = MAX_FRAME_AGE
        self.updated = now
        self.estimated_cost = 0.0

    def can_process(self, now, captured):
        self.available = min(MAX_FRAME_AGE, self.available + (now - self.updated) * INFERENCE_DUTY_LIMIT)
        self.updated = now
        # If the machine is very slow, still sample fresh frames to detect recovery.
        age_limit = MAX_FRAME_AGE - min(self.estimated_cost, MAX_FRAME_AGE * 0.8)
        return self.available >= 0 and now - captured <= age_limit

    def charge(self, duration):
        self.available -= duration
        self.estimated_cost += (duration - self.estimated_cost) * 0.15


def prepare_face_image(frame, contrast):
    if contrast is None:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Sample the center so a bright background has less influence on exposure correction.
    height, width = frame.shape[:2]
    sample = frame[height // 4:height - height // 4:16, width // 4:width - width // 4:16]
    low, middle, high = np.percentile(cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY), (10, 50, 90))
    strength = min(0.65, max(0.0, (85 - middle) / 85, (65 - (high - low)) / 100))
    if not strength:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    lightness = ycc[:, :, 0]
    if high < 55:
        lightness = cv2.LUT(lightness, LOW_LIGHT_LUT)
    boosted = contrast.apply(lightness)
    ycc[:, :, 0] = cv2.addWeighted(lightness, 1 - strength, boosted, strength, 0)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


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

    def _open_camera(self):
        backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF) if WINDOWS else (cv2.CAP_V4L2,)
        for backend in backends:
            cap = None
            keep = False
            try:
                cap = cv2.VideoCapture(self.args.camera, backend)
                if not cap.isOpened():
                    continue
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.args.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.args.height)
                cap.set(cv2.CAP_PROP_FPS, self.args.fps)
                if not WINDOWS:
                    # One V4L2 buffer stalls the camera while OpenCV dequeues it.
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
                    keep = True
                    return cap, None

                ok, frame = cap.read()
                if ok:
                    keep = True
                    return cap, (monotonic(), frame)
            except cv2.error:
                if not WINDOWS:
                    raise
            finally:
                if cap is not None and not keep:
                    cap.release()

        if WINDOWS:
            raise RuntimeError(
                f"Cannot open camera {self.args.camera}. Enable camera access for desktop apps "
                "and close any other app using it."
            )
        raise RuntimeError(f"Cannot open /dev/video{self.args.camera}. Check access or close another camera app.")

    def _read(self):
        cap = None
        try:
            cap, first = self._open_camera()
            self.format = (
                int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                cap.get(cv2.CAP_PROP_FPS),
            )

            exposure_context = nullcontext() if WINDOWS else camera_exposure(self.args.camera, self.args.exposure_ms)
            with exposure_context as exposure:
                self.exposure = exposure
                sequence = 0
                while not self.stopping.is_set():
                    if first is None:
                        ok, frame = cap.read()
                        timestamp = monotonic()
                        if not ok:
                            raise RuntimeError("The camera stopped delivering frames.")
                    else:
                        timestamp, frame = first
                        first = None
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
            if cap is not None:
                cap.release()

    def next(self, after):
        timeout = 8 if WINDOWS and not after else 3
        with self.condition:
            ready = self.condition.wait_for(
                lambda: self.error or (self.latest and self.latest[0] > after), timeout=timeout
            )
            if self.error:
                raise RuntimeError(str(self.error))
            if not ready:
                raise RuntimeError(f"No frame from the camera for {timeout} seconds.")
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


def find_browser():
    names = ("chrome.exe", "chromium.exe", "brave.exe") if WINDOWS else (
        "google-chrome", "chromium", "chromium-browser", "brave-browser",
    )
    for name in names:
        if path := shutil.which(name):
            return path
    if WINDOWS:
        locations = ("Google/Chrome/Application/chrome.exe", "Chromium/Application/chrome.exe",
                     "BraveSoftware/Brave-Browser/Application/brave.exe")
        for directory in ("LOCALAPPDATA", "PROGRAMFILES", "PROGRAMFILES(X86)"):
            if base := os.environ.get(directory):
                for location in locations:
                    path = Path(base) / location
                    if path.is_file():
                        return str(path)
    return None


def open_game(browser, windows):
    browser = browser or find_browser()
    if browser is None:
        raise RuntimeError("Install Chrome/Chromium or use --browser with the path to its executable.")
    platform_args = [] if WINDOWS else ["--ozone-platform=x11", f"--class={WINDOW_CLASS.decode()}"]
    command = [
        browser,
        *platform_args,
        f"--user-data-dir={PROJECT / '.browser-profile'}",
        "--lang=en-US",
        "--no-first-run",
        "--no-default-browser-check",
        *browser_proxy_args(),
        f"--app={GAME_URL}",
    ]
    game = ChromeInput(command, GAME_URL, windows)
    if WINDOWS:
        windows.browser_pid = game.pid
    return game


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
        num_faces=2,
        min_face_detection_confidence=0.50,
        min_face_presence_confidence=0.50,
        min_tracking_confidence=0.50,
        output_facial_transformation_matrixes=True,
    )
    return tasks.FaceLandmarker.create_from_options(options)


def run(args):
    model = PROJECT / "models" / "face_landmarker.task"
    if not model.is_file():
        setup = "setup.cmd" if WINDOWS else "./setup.sh"
        raise RuntimeError(f"Face model is missing. Run {setup} first.")

    cv2.setNumThreads(1)

    with ExitStack() as stack:
        windows = None if args.diagnose else stack.enter_context(GameWindows())
        keyboard = None
        landmarker = stack.enter_context(open_face_landmarker(model))
        camera = stack.enter_context(LatestCamera(args))
        sequence, captured, frame = camera.next(0)
        width, height, fps = camera.format
        detector = HeadTurnDetector(args.turn_degrees, args.nod_degrees, args.down_degrees)
        tracker = PlayerTracker(args.mirrored_camera)
        contrast = None if args.no_color_filter else cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        exposure = f", {camera.exposure:g} ms exposure" if camera.exposure is not None else ""
        print(f"Camera: {width}x{height}, {fps:g} fps reported by the driver{exposure}.", flush=True)
        if windows:
            print("Opening the game in Chrome.", flush=True)
            keyboard = stack.enter_context(open_game(args.browser, windows))
            print("Center yourself close to the camera and look straight until Ready. Click the game to start.", flush=True)
        else:
            print("Camera diagnostics. Center yourself close to the camera and look straight, then turn or nod.", flush=True)

        preview = None
        if not args.no_preview:
            try:
                from face_preview import PreviewProcess
            except ImportError as exc:
                raise RuntimeError("The avatar needs Tkinter and Pillow. Use --no-preview to run without it.") from exc
            preview = PreviewProcess(args.diagnose, keyboard.pid if WINDOWS and keyboard else None)
            stack.callback(preview.close)

        started = last_report = monotonic()
        budget = InferenceBudget(started)
        next_memory_check = started
        first_sequence = sequence
        frames = dropped = paced = late = faces = recognized = sent = 0
        calibrated = False
        frame_latencies, key_latencies = deque(maxlen=300), deque(maxlen=300)

        while True:
            processing_started = monotonic()
            has_budget = budget.can_process(processing_started, captured)
            # Drop a frame if setup or scheduling already made it too old to act on.
            if processing_started - captured > MAX_FRAME_AGE:
                dropped += 1
                detector.update(None, captured)
            elif not has_budget:
                dropped += 1
                paced += 1
            else:
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=prepare_face_image(frame, contrast))
                result = landmarker.detect_for_video(image, int(captured * 1000))
                frames += 1
                pose = tracker.update(frame, result, captured)
                del image, result
                processed = monotonic()
                budget.charge(processed - processing_started)
                if processed - captured > MAX_FRAME_AGE:
                    late += 1
                    pose = None
                faces += pose is not None
                command = detector.update(pose, captured)
                if not calibrated and detector.center is not None:
                    print("Ready. Player locked and neutral head position set.", flush=True)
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

            now = monotonic()
            finished = args.seconds is not None and now - started >= args.seconds
            if (args.stats or args.diagnose) and (finished or now - last_report >= 5):
                delivery = f"{sent}/{recognized} commands queued" if keyboard else f"{recognized} commands"
                print(
                    f"{(sequence - first_sequence + 1) / (now - started):.1f} capture fps | "
                    f"{frames / (now - started):.1f} processed fps | "
                    f"{dropped} dropped ({paced} paced), {late} late | player in {faces}/{frames} frames | "
                    f"{delivery} | read→result p50/p95 {summarize(frame_latencies)} | "
                    f"read→browser queue p50/p95 {summarize(key_latencies)}",
                    flush=True,
                )
                last_report = now
            if finished:
                break
            if keyboard and keyboard.failure:
                raise RuntimeError(keyboard.failure)
            if keyboard and now >= next_memory_check:
                keyboard.maintain_memory(now)
                next_memory_check = now + MEMORY_CHECK_INTERVAL
            next_sequence, captured, frame = camera.next(sequence)
            dropped += next_sequence - sequence - 1
            sequence = next_sequence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--width", type=int, default=640, help="Requested camera width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Requested camera height (default: 480)")
    parser.add_argument("--fps", type=int, default=60, help="Requested camera rate (default: 60)")
    parser.add_argument(
        "--exposure-ms", type=float, default=10,
        help="Linux camera exposure in milliseconds (default: 10, 0 leaves it unchanged)",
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
    parser.add_argument("--no-color-filter", action="store_true", help="Use unfiltered camera frames for tracking")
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
