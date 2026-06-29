"""
sam_segmenter: interactive SAM-based image segmentation for geospatial and
standard imagery.

Public API:
    SAMSegmenter       - the main controller class (see segmenter.py)
    DeltaCompressedState - compressed differential undo-history checkpoint
"""
from .segmenter import SAMSegmenter
from .delta_state import DeltaCompressedState

__all__ = ["SAMSegmenter", "DeltaCompressedState"]

__version__ = "0.1.0"
