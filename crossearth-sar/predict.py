"""Predict a class-ID mask with CrossEarth-SAR-L."""
from crossearth_core.predict import main as run_predict


def main():
    run_predict("crossearth_sar")


if __name__ == "__main__":
    main()
