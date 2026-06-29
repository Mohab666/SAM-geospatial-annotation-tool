"""
Project-wide constants and logging configuration.

These values are referenced from several mixins (image_loading, sam_inference,
interactive_ui), so they live in one shared module rather than being duplicated
or passed around explicitly.
"""
import logging

# Setup logging
logging.basicConfig(
    filename='tool_errors.log',
    level=logging.ERROR,
    format='%(asctime)s - %(message)s'
)

# Constants
MAX_CLASSES = 20
MAX_SAM_CACHE_SIZE = 50  # bounds the predict_mask cache so it can't grow unbounded over a long session

# NOTE: Mohab is saying hi to the reader, please update this to point at your local SAM checkpoint file before running.
CHECKPOINT_PATH = r"C:\SAMProject\sam_vit_b_01ec64.pth"

VALID_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.jp2', '.j2k')
GEOSPATIAL_EXTENSIONS = ('.tif', '.tiff', '.jp2', '.j2k')
