"""Predict a class-ID mask with Earth-Adapter."""
from crossearth_core.predict import main as run_predict


def main():
    run_predict("earth_adapter")


if __name__ == "__main__":
    main()
