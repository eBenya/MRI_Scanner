import os


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


if __package__:
    from .mri_scanner.installer import main
else:
    from mri_scanner.installer import main


if __name__ == "__main__":
    main(SCRIPT_DIR)
