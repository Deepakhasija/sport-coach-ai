"""Smoke test — verify all dependencies are installed and importable."""

import sys

def main():
    print(f"Python: {sys.version}")
    print("---")

    import cv2
    print(f"OpenCV: {cv2.__version__}")

    import mediapipe as mp
    print(f"MediaPipe: {mp.__version__}")

    import numpy as np
    print(f"NumPy: {np.__version__}")

    import google.genai
    print(f"Google GenAI: {google.genai.__version__}")

    from importlib.metadata import version as pkg_version
    print(f"python-dotenv: {pkg_version('python-dotenv')}")

    print("---")
    print("All dependencies OK.")

if __name__ == "__main__":
    main()
