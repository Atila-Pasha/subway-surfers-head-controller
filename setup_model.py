"""Install the verified MediaPipe face model for either platform."""

import hashlib
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

MODEL = Path(__file__).resolve().parent / "models" / "face_landmarker.task"
CHECKSUM = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def install_model(path=MODEL):
    if path.is_file() and checksum(path) == CHECKSUM:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        with NamedTemporaryFile(dir=path.parent, prefix="face_landmarker.", delete=False) as output:
            temporary = Path(output.name)
        try:
            with urlopen(URL, timeout=30) as response, temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
            if checksum(temporary) != CHECKSUM:
                raise OSError("The face model download does not match its expected checksum.")
            temporary.replace(path)
            return
        except OSError:
            if attempt == 2:
                raise
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        install_model()
    except OSError as exc:
        raise SystemExit(f"Could not install the face model: {exc}") from exc
