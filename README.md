# Subway Surfers Head Controller

Play [Subway Surfers on Poki](https://poki.com/en/g/subway-surfers) on Linux with head movements tracked by a webcam. Turn left or right to switch lanes. Lift or lower your chin to jump or roll.

## Setup

Clone the repository and run the setup script from the project directory.

```bash
git clone https://github.com/Atila-Pasha/subway-surfers-head-controller.git
cd subway-surfers-head-controller
./setup.sh
```

You need a webcam, Python 3 with `venv`, `curl`, and Chrome or Chromium. Run the controller on X11 or on Wayland with XWayland. The game-window focus check uses `libX11`. The avatar also needs Tkinter and `libXext`.

This command installs the system packages on Debian or Ubuntu.

```bash
sudo apt install python3 python3-venv python3-tk curl libx11-6 libxext6 libgl1
```

Setup installs the Python dependencies in a local virtual environment and downloads the official MediaPipe face model. It verifies the model checksum before installing it.

## Play

```bash
./run.sh --stats
```

Look straight at the camera until the avatar says **Ready**, then click inside the game.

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

Diagnostics show the avatar, print detected motions and angles, and disable gameplay input.

| Option | What it does |
| --- | --- |
| `--stats` | Shows capture and processing rates, recognized and queued commands, and processing latency. |
| `--turn-degrees 13` | Sets the left and right turn threshold. The default is 13 degrees. |
| `--nod-degrees 11` | Sets the jump threshold and scales the roll threshold. The default is 11 degrees. |
| `--down-degrees 8.5` | Sets the roll threshold independently. The default is 8.5 degrees. |
| `--mirrored-camera` | Corrects left and right when the webcam already mirrors its frames. |
| `--camera 2` | Selects `/dev/video2`. |
| `--no-preview` | Hides the avatar. |

On supported cameras, the controller uses 10 ms exposure and restores the previous setting when it exits normally. It brightens dim frames before detection. If tracking is unreliable in low light, try more light or `--exposure-ms 20`. Use `--exposure-ms 0` to leave the camera's exposure setting alone.

## How it works

The controller runs MediaPipe face tracking locally and processes the newest available camera frame. It sends key events to the focused game tab through Chrome's private DevTools pipe. It keeps gameplay input separate from the click-through avatar, which receives only head angles and control status. All camera frames stay in local processing. The preview shows the avatar, and gameplay input uses the private browser connection.

The reported latency covers the time between OpenCV returning a frame and either pose recognition or queueing a key for Chrome. Camera exposure and game rendering are outside that measurement.

The game opens in a dedicated local browser profile. Close an earlier controller and game window before restarting. Use `--browser /path/to/chrome` to select a browser binary. The game window uses the shell's HTTPS proxy when configured without credentials.

[MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) provides face pose data. Subway Surfers is developed by SYBO.
