"""Allow source imports from within the Earth-Adapter project directory."""
from pathlib import Path
import sys

if __name__ == "earth_adapter":
    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.append(root)
