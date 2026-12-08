"""Display the head avatar in a process that never receives camera frames."""

import argparse
import os
from pathlib import Path
import struct
import subprocess
import sys
import tkinter as tk

from PIL import Image, ImageDraw, ImageFont, ImageTk

from avatar import Avatar
WINDOWS = sys.platform == "win32"
if WINDOWS:
    import msvcrt
    from win32_windows import Win32Windows
else:
    from x11_windows import X11Windows

SIZE, RADIUS, MARGIN = 216, 20, 14
PANEL, BORDER, MUTED, ACCENT = (15, 23, 36), (48, 65, 81), (166, 185, 204), (112, 246, 207)
DIRECTIONS = (None, "Left", "Right", "Up", "Down")
COMMANDS = {"Left": ("Left", -1, 0), "Right": ("Right", 1, 0),
            "Up": ("Up / Jump", 0, -1), "Down": ("Down / Roll", 0, 1)}
STATUS = ("Move into view", "Look straight", "Ready")
PACKET = struct.Struct("=fffBB")


class PreviewProcess:
    def __init__(self, diagnostic: bool, browser_pid: int | None = None):
        command = [sys.executable, str(Path(__file__).resolve())]
        if diagnostic:
            command.append("--diagnostic")
        if browser_pid is not None:
            command.extend(("--browser-pid", str(browser_pid)))
        options = (
            {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS}
            if WINDOWS else {"start_new_session": True}
        )
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, bufsize=0, **options)
        self.pipe = self.process.stdin
        os.set_blocking(self.pipe.fileno(), False)
        self.available = True
        self.unwritten = b""

    def close(self) -> None:
        self.pipe.close()
        try:
            self.process.wait(timeout=0.4)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=0.4)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def update(self, pose, detected: bool, ready: bool, direction: str | None) -> None:
        if not self.available:
            return

        angles = (pose.yaw, pose.pitch, pose.roll) if detected and pose is not None else (0.0, 0.0, 0.0)
        state = 0 if not detected else 2 if ready else 1
        command = DIRECTIONS.index(direction) if detected else 0
        packet = self.unwritten or PACKET.pack(*angles, state, command)
        try:
            written = os.write(self.pipe.fileno(), packet)
            if written or self.unwritten:
                self.unwritten = packet[written:]
        except BlockingIOError:
            pass  # Drop full packets when the overlay falls behind.
        except BrokenPipeError:
            self.available = False


class TileArtwork:
    def __init__(self):
        fonts = (
            Path("/usr/share/fonts/truetype/noto/NotoSans-SemiBold.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        )
        path = next((path for path in fonts if path.is_file()), None)
        self.font = ImageFont.truetype(str(path), 18) if path else ImageFont.load_default(size=18)
        self.avatar = Avatar()
        self.base = Image.new("RGB", (SIZE, SIZE), PANEL)
        draw = ImageDraw.Draw(self.base)
        draw.rounded_rectangle((1, 1, SIZE - 2, SIZE - 2), RADIUS, outline=BORDER, width=1)
        draw.ellipse((41, 12, 175, 150), outline=(32, 54, 74), width=1)
        draw.ellipse((70, 141, 146, 151), fill=(11, 18, 30))
        draw.line((28, 79, 45, 79), fill=(38, 68, 87), width=1)
        draw.line((171, 79, 188, 79), fill=(38, 68, 87), width=1)

    def draw(self, yaw: float, pitch: float, roll: float, state: int, direction: str | None) -> Image.Image:
        image = self.base.copy()
        draw = ImageDraw.Draw(image)
        self.avatar.draw(draw, yaw, pitch, roll)
        active = direction is not None
        hi = ACCENT if active else MUTED
        draw.rounded_rectangle((14, 163, SIZE - 15, 201), 12, fill=(26, 47, 51) if active else (23, 34, 49))

        label, label_x = STATUS[state], SIZE / 2
        if active:
            label, dx, dy = COMMANDS[direction]
            cx, cy = 43, 182
            tip_x, tip_y = cx + 8 * dx, cy + 8 * dy
            elbow_x, elbow_y = tip_x - 5 * dx, tip_y - 5 * dy
            draw.line((cx - 6 * dx, cy - 6 * dy, tip_x, tip_y), fill=hi, width=2)
            draw.line((elbow_x + 4 * dy, elbow_y - 4 * dx, tip_x, tip_y,
                       elbow_x - 4 * dy, elbow_y + 4 * dx), fill=hi, width=2)
            label_x = 123

        draw.text((label_x, 182), label, font=self.font, fill=hi, anchor="mm")
        return image


class PreviewWindow:
    def __init__(self, windows, diagnostic: bool):
        self.windows = windows
        self.diagnostic = diagnostic
        self.root = tk.Tk(className="SubwayHeadAvatar")
        self.root.withdraw()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        if WINDOWS:
            self.root.attributes("-disabled", True)
        else:
            self.root.attributes("-type", "tooltip")
        self.root.configure(bg="#0f1724")
        self.label = tk.Label(self.root, borderwidth=0, highlightthickness=0, takefocus=False)
        self.label.pack()
        self.root.geometry(f"{SIZE}x{SIZE}")
        self.root.update_idletasks()
        self.window = self.root.winfo_id()
        self.windows.make_click_through(self.window)
        self.artwork = TileArtwork()
        self.image = None
        self.showing = False
        self.position = None
        self.drawn = None

    def update(self, packet) -> None:
        if self.diagnostic:
            position = (self.root.winfo_screenwidth() - SIZE - MARGIN, 44)
        else:
            game = self.windows.focused_window()
            bounds = self.windows.bounds(game) if game else None
            if bounds is None:
                if self.showing:
                    self.root.withdraw()
                    self.showing = False
                return
            x, y, width, _ = bounds
            position = (x + width - SIZE - MARGIN, y + MARGIN)
            if not WINDOWS:
                position = tuple(max(0, coordinate) for coordinate in position)

        yaw, pitch, roll, status, command = packet
        angles = tuple(round(angle * 2) / 2 for angle in (yaw, pitch, roll))
        direction = DIRECTIONS[command]
        state = (*angles, status, direction)
        if state != self.drawn:
            self.image = ImageTk.PhotoImage(self.artwork.draw(*state), master=self.root)
            self.label.configure(image=self.image)
            self.drawn = state
        if position != self.position and not WINDOWS:
            self.root.geometry(f"{SIZE}x{SIZE}+{position[0]}+{position[1]}")
        if not self.showing:
            self.root.deiconify()
            self.root.update_idletasks()
            # Tk may create an outer window when the toplevel first maps.
            if WINDOWS:
                self.windows.make_click_through(self.window)
            else:
                parent, root = self.windows.parent(self.window)
                if parent and parent != root:
                    self.windows.make_click_through(parent)
            self.showing = True
        if position != self.position:
            if WINDOWS:
                self.windows.move_avatar(self.window, *position)
            self.position = position


def run_window(window: PreviewWindow) -> None:
    fd = sys.stdin.fileno()
    if WINDOWS:
        msvcrt.setmode(fd, os.O_BINARY)
    os.set_blocking(fd, False)
    pending = bytearray()

    def poll():
        try:
            while True:
                data = os.read(fd, 4096)
                if not data:
                    window.root.quit()
                    return
                pending.extend(data)
        except BlockingIOError:
            pass
        except OSError:
            window.root.quit()
            return

        complete = len(pending) // PACKET.size * PACKET.size
        if complete:
            # Render only the most recent pose if the overlay fell behind.
            window.update(PACKET.unpack_from(pending, complete - PACKET.size))
            del pending[:complete]
        window.root.after(16, poll)

    window.root.after(0, poll)
    try:
        window.root.mainloop()
    finally:
        window.root.destroy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--browser-pid", type=int)
    args = parser.parse_args()
    try:
        if WINDOWS:
            windows = Win32Windows(args.browser_pid)
        else:
            os.nice(5)  # Keep CPU contention from the overlay below the controller.
            windows = X11Windows()
        with windows:
            run_window(PreviewWindow(windows, args.diagnostic))
    except (OSError, RuntimeError, tk.TclError) as exc:
        print(f"Avatar preview: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
