# Subway Surfers Head Controller

Play [Subway Surfers on Poki](https://poki.com/en/g/subway-surfers) on Linux or Windows with head movements tracked by a webcam. Turn left or right to switch lanes. Lift or lower your chin to jump or roll.

## Setup

Clone the repository and enter the project directory.

```bash
git clone https://github.com/Atila-Pasha/subway-surfers-head-controller.git
cd subway-surfers-head-controller
```

You need a webcam, Chrome or Chromium, and Python with `venv` and Tkinter.

### Linux

Use X11 or Wayland with XWayland. On Debian or Ubuntu, this command installs the system packages.

```bash
sudo apt install python3 python3-venv python3-tk libx11-6 libxext6 libgl1
./setup.sh
./run.sh --stats
```

### Windows

Install current Chrome or Chromium and 64-bit [Python 3.12–3.14](https://www.python.org/downloads/windows/) with Tcl/Tk. Enable camera access for desktop apps under **Settings → Privacy & security → Camera**. Run the launchers from PowerShell or Command Prompt.

```powershell
.\setup.cmd
.\run.cmd --stats
```

Both setup scripts install dependencies into a local virtual environment and download the official MediaPipe face model with a checksum check.

## Play

Sit near the camera, center your face, and look straight until the avatar says **Ready**. Then click inside the game. The controller locks onto you for that session. If you leave the frame, move back into view and look straight to resume. Restart the controller to switch players.

| Head motion | Game action |
| --- | --- |
| Turn toward your left shoulder | Change lanes to the left |
| Turn toward your right shoulder | Change lanes to the right |
| Lift your chin | Jump |
| Lower your chin | Roll under an obstacle |

Turn and nod controls can follow each other before the first axis returns to center. To repeat a move in the same direction, let your head return partway, then move again. Holding a turn or nod sends one key press. Press `Ctrl+C` in the terminal to stop.

## Diagnostics and tuning

```bash
./run.sh --diagnose --seconds 15
```

On Windows, use `.\run.cmd --diagnose --seconds 15`. Diagnostics show the avatar, print detected motions and angles, and disable gameplay input.

| Option | What it does |
| --- | --- |
| `--stats` | Shows capture and processing rates, recognized and queued commands, and processing latency. |
| `--turn-degrees 13` | Sets the left and right turn threshold. The default is 13 degrees. |
| `--nod-degrees 11` | Sets the jump threshold and scales the roll threshold. The default is 11 degrees. |
| `--down-degrees 8.5` | Sets the roll threshold independently. The default is 8.5 degrees. |
| `--mirrored-camera` | Corrects left and right when the webcam already mirrors its frames. |
| `--camera 2` | Selects camera index 2. |
| `--no-color-filter` | Uses unfiltered camera frames for face detection. |
| `--no-preview` | Hides the avatar. |

On Linux with a supported camera, the controller uses 10 ms exposure and restores the previous setting when it exits normally. The detection filter boosts brightness and local contrast in dim or low-contrast frames. If tracking is unreliable in low light, try more light or `--exposure-ms 20`. Use `--exposure-ms 0` to use the existing exposure setting on Linux. Windows uses the camera driver's exposure settings.

## How it works

The controller runs MediaPipe face tracking locally and processes the newest available camera frame. It sends key events to the focused game tab through Chrome's private DevTools pipe. It keeps gameplay input separate from the click-through avatar, which receives only head angles and control status. All camera frames stay in local processing. The preview shows the avatar, and gameplay input uses the private browser connection.

The reported latency covers the time between OpenCV returning a frame and either pose recognition or queueing a key for Chrome. Camera exposure and game rendering are outside that measurement.

MediaPipe tracks the locked player in single-face video mode between full-frame searches. The controller checks that the tracked face matches the player and searches for up to two faces whenever tracking is uncertain. When a face disappears, it can retry with a border around the camera image to help recover a face near the edge.

`--stats` counts frames skipped to leave processing time for the game as `paced` and frames with very little motion as `unchanged`. Late results still update head tracking, while only fresh results can send game input. After ten minutes, the controller can ask its dedicated Chrome window to release reclaimable memory once the game has been out of focus for at least five seconds. The game page stays open at its current state.

The game opens in a dedicated local browser profile. Close an earlier controller and game window before restarting. Use `--browser` with the path to a browser executable to select a custom installation. The game window uses the shell's HTTPS proxy when configured without credentials.

[MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) provides face pose data. Subway Surfers is developed by SYBO.
