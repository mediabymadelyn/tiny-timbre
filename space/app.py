"""Hugging Face Space entry point: runs src/tiny_timbre/demo.py exactly as `python -m
tiny_timbre.demo` does locally, pointed at the data that build_space.py put in data/."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from tiny_timbre.demo import main  # noqa: E402

if __name__ == "__main__":
    data = HERE / "data"
    main(["--results-dir", str(data / "results"),
          "--metadata-dir", str(data / "fma_metadata"),
          "--mels-dir", str(data / "mels_medium"),
          "--audio-dir", str(data / "fma_medium"),
          "--cache-dir", str(data / "demo_audio")])
