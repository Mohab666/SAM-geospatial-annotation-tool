"""
SAMSegmenter: the central controller (methodology 3.2).

Owns the SAM model and predictor, the loaded image and its metadata, the
active annotation state, the interactive OpenCV-based event loop, and all
export routines. The actual operational behavior is implemented by the
mixins below; this module is responsible only for construction, state
lifecycle (reset_state), and GPU teardown (unload_model).
"""
import getpass
import logging
from collections import deque, OrderedDict
from datetime import datetime

import torch
from segment_anything import sam_model_registry, SamPredictor

from .constants import CHECKPOINT_PATH
from .mixins.image_loading import ImageLoaderMixin
from .mixins.sam_inference import SAMInferenceMixin
from .mixins.overlay import OverlayMixin
from .mixins.undo import UndoMixin
from .mixins.removal import RemovalMixin
from .mixins.stats import StatsMixin
from .mixins.export import ExportMixin
from .mixins.interactive_ui import InteractiveUIMixin


class SAMSegmenter(
    ImageLoaderMixin,
    SAMInferenceMixin,
    OverlayMixin,
    UndoMixin,
    RemovalMixin,
    StatsMixin,
    ExportMixin,
    InteractiveUIMixin,
):
    def __init__(self, model_type="vit_l", max_megapixels=16.0):
        try:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.max_megapixels = max_megapixels
            print(f"Using device: {self.device}")

            if model_type not in sam_model_registry:
                raise ValueError(f"Invalid model_type: {model_type}")
            self.reset_state()

            # User metadata
            self.annotator_id = getpass.getuser()
            self.project_name = "Unnamed Project"
            self.dataset_source = "Unknown"
            self.acquisition_date = datetime.now().strftime("%Y-%m-%d")
            self.dataset_split = "train"

            # Default classes
            self.classes = {
                1: {"name": "Urban", "color": (255, 0, 0), "alpha": 0.4},
                2: {"name": "Vegetation", "color": (0, 255, 0), "alpha": 0.4},
                3: {"name": "Water", "color": (0, 0, 255), "alpha": 0.4}
            }
            self.current_class_id = 1
            self.point_mode = "add"
            self.box_mode = "add"

            # Load SAM model
            self.sam = sam_model_registry[model_type](checkpoint=CHECKPOINT_PATH).to(self.device)
            self.predictor = SamPredictor(self.sam)

        except Exception as e:
            logging.error(f"Initialization failed: {str(e)}", exc_info=True)
            print(f"Initialization failed! Technical details saved in tool_errors.log")
            raise

    def reset_state(self):
        self.image = None
        self.image_display = None
        self.segmentation_overlay = None
        self._original_image = None
        self._scale_factor = 1.0
        self.image_path = None
        self.image_meta = {
            'is_geospatial': False,
            'original_crs': None,
            'transform': None
        }

        # Segmentation state
        self.mode = "point"
        self.box_start = None
        self.last_mask = None
        self.last_overlay = None
        self.combined_mask = None
        self.label_map = None
        self.class_mask = {}
        self.class_stats = {}
        self.mask_history = deque()
        # Cached full-state snapshots kept in sync with mask_history so undo
        # can do an O(1) lookup instead of replaying the whole delta chain.
        self._state_cache = deque()
        self._sam_output_cache = OrderedDict()

    def unload_model(self):
        try:
            if hasattr(self, 'predictor'):
                del self.predictor
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("GPU memory freed")
        except Exception as e:
            logging.error(f"Error unloading model: {str(e)}", exc_info=True)
            print("Failed to free GPU memory! Technical details saved in tool_errors.log")
