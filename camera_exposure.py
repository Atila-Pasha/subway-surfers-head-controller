"""Temporarily shorten V4L2 exposure time to keep the camera responsive."""

from contextlib import contextmanager
import fcntl
import struct
import sys

# V4L2 UAPI values for the supported Linux x86-64 and arm64 architectures.
GET_CONTROL = 0xC008561B
SET_CONTROL = 0xC008561C
EXPOSURE_MODE = 0x009A0901
EXPOSURE_TIME = 0x009A0902
MANUAL = 1
CONTROL = struct.Struct("=Ii")


def get_control(device, control):
    data = bytearray(CONTROL.pack(control, 0))
    fcntl.ioctl(device, GET_CONTROL, data)
    return CONTROL.unpack(data)[1]


def set_control(device, control, value):
    fcntl.ioctl(device, SET_CONTROL, CONTROL.pack(control, value))


@contextmanager
def camera_exposure(index, milliseconds):
    if not milliseconds:
        yield None
        return

    device = None
    changed = False
    actual = None
    try:
        try:
            device = open(f"/dev/video{index}", "rb+", buffering=0)
            previous_mode = get_control(device, EXPOSURE_MODE)
            previous_time = get_control(device, EXPOSURE_TIME)
            set_control(device, EXPOSURE_MODE, MANUAL)
            changed = True
            set_control(device, EXPOSURE_TIME, round(milliseconds * 10))
            actual = get_control(device, EXPOSURE_TIME) / 10
        except OSError:
            # Unsupported cameras keep their existing settings.
            if changed:
                set_control(device, EXPOSURE_MODE, previous_mode)
                changed = False

        yield actual
    finally:
        if device is not None:
            try:
                if changed:
                    try:
                        set_control(device, EXPOSURE_TIME, previous_time)
                    finally:
                        set_control(device, EXPOSURE_MODE, previous_mode)
            except OSError as exc:
                print(f"Couldn't restore camera exposure: {exc}", file=sys.stderr)
            finally:
                device.close()
