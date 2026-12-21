import os
import sys


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


if __package__:
    from .mri_scanner.pipeline import main
else:
    from mri_scanner.pipeline import main


if __name__ == "__main__":
    main(sys.argv[1:], SCRIPT_DIR)
