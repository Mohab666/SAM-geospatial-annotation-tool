"""
DeltaCompressedState: compressed differential representation of one
annotation-state checkpoint, as described in methodology 3.6.1.

Used exclusively by the undo mixin (mixins/undo.py) to build the compact,
serialisable history kept in SAMSegmenter.mask_history.
"""
import pickle
import zlib
import logging

import numpy as np


class DeltaCompressedState:
    def __init__(self, current_state, previous_state=None):
        try:
            if previous_state is None:
                self.delta = {
                    'class_mask': {k: v.copy() for k, v in current_state['class_mask'].items()},
                    'combined_mask': current_state['combined_mask'].copy() if current_state['combined_mask'] is not None else None,
                    'label_map': current_state['label_map'].copy() if current_state['label_map'] is not None else None,
                    'class_stats': {k: v.copy() for k, v in current_state['class_stats'].items()}
                }
            else:
                self.delta = {}
                mask_delta = {}
                for class_id, mask in current_state['class_mask'].items():
                    if class_id not in previous_state['class_mask'] or not np.array_equal(mask, previous_state['class_mask'][class_id]):
                        mask_delta[class_id] = mask.copy()
                self.delta['class_mask'] = mask_delta

                if (current_state['combined_mask'] is not None and
                        (previous_state['combined_mask'] is None or
                         not np.array_equal(current_state['combined_mask'], previous_state['combined_mask']))):
                    self.delta['combined_mask'] = current_state['combined_mask'].copy()
                else:
                    self.delta['combined_mask'] = None

                if (current_state['label_map'] is not None and
                        (previous_state['label_map'] is None or
                         not np.array_equal(current_state['label_map'], previous_state['label_map']))):
                    self.delta['label_map'] = current_state['label_map'].copy()
                else:
                    self.delta['label_map'] = None

                stats_delta = {}
                for class_id, stats in current_state['class_stats'].items():
                    if (class_id not in previous_state['class_stats'] or
                            stats != previous_state['class_stats'][class_id]):
                        stats_delta[class_id] = stats.copy()
                self.delta['class_stats'] = stats_delta

            self.compressed_data = zlib.compress(pickle.dumps(self.delta))
        except Exception as e:
            logging.error(f"Error in DeltaCompressedState initialization: {str(e)}", exc_info=True)
            raise

    def reconstruct_state(self, previous_state=None):
        try:
            delta = pickle.loads(zlib.decompress(self.compressed_data))

            if previous_state is None:
                return delta

            reconstructed = {}
            # Deep-copy every retained per-class entry (not just the outer
            # dict) so the reconstructed state never aliases arrays/dicts
            # still owned by previous_state.
            reconstructed['class_mask'] = {k: v.copy() for k, v in previous_state['class_mask'].items()}
            for class_id, mask in delta['class_mask'].items():
                reconstructed['class_mask'][class_id] = mask.copy()

            if delta['combined_mask'] is not None:
                reconstructed['combined_mask'] = delta['combined_mask'].copy()
            else:
                reconstructed['combined_mask'] = previous_state['combined_mask'].copy() if previous_state['combined_mask'] is not None else None

            if delta['label_map'] is not None:
                reconstructed['label_map'] = delta['label_map'].copy()
            else:
                reconstructed['label_map'] = previous_state['label_map'].copy() if previous_state['label_map'] is not None else None

            reconstructed['class_stats'] = {k: v.copy() for k, v in previous_state['class_stats'].items()}
            for class_id, stats in delta['class_stats'].items():
                reconstructed['class_stats'][class_id] = stats.copy()

            return reconstructed
        except Exception as e:
            logging.error(f"Error in reconstruct_state: {str(e)}", exc_info=True)
            raise
