"""Predict a class-ID mask with CrossEarth-Gate."""
from crossearth_core.predict import main as run_predict


def main():
    run_predict("crossearth_gate")


if __name__ == "__main__":
    main()
