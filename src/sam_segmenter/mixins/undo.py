"""
UndoMixin: reversible editing via delta-compressed history and snapshot
caching (methodology 3.6).

_store_undo_state pushes a DeltaCompressedState onto mask_history (3.6.1)
and an uncompressed full-state snapshot onto the parallel _state_cache deque
(3.6.2). undo_last_action restores the live state from the last entry of
_state_cache in O(1), independent of history depth.
"""
import logging

import cv2

from ..delta_state import DeltaCompressedState


class UndoMixin:
    def _store_undo_state(self):
        try:
            current_state = {
                'class_mask': {k: v.copy() for k, v in self.class_mask.items()},
                'combined_mask': self.combined_mask.copy() if self.combined_mask is not None else None,
                'label_map': self.label_map.copy() if self.label_map is not None else None,
                'class_stats': {k: v.copy() for k, v in self.class_stats.items()}
            }

            # The last entry already sitting in _state_cache is the prior
            # checkpoint's full state. Passing it in lets the constructor
            # take its differential branch (per-class np.array_equal diffing)
            # instead of always falling back to a full deep copy.
            previous_state = self._state_cache[-1] if len(self._state_cache) > 0 else None
            delta_state = DeltaCompressedState(current_state, previous_state)
            self.mask_history.append(delta_state)
            # Keep an in-memory full-state snapshot alongside the compressed
            # delta. This is what makes undo O(1) instead of replaying the
            # entire history (see _reconstruct_previous_state / undo_last_action).
            self._state_cache.append(current_state)
        except Exception as e:
            logging.error(f"Error storing undo state: {str(e)}", exc_info=True)
            print("Failed to store undo state! Technical details saved in tool_errors.log")

    def _reconstruct_previous_state(self, index):
        try:
            if index < 0 or index >= len(self._state_cache):
                return None
            return self._state_cache[index]
        except Exception as e:
            logging.error(f"Error reconstructing previous state: {str(e)}", exc_info=True)
            print("Failed to reconstruct previous state! Technical details saved in tool_errors.log")
            return None

    def undo_last_action(self):
        try:
            if len(self.mask_history) == 0:
                print("No segmentations to undo")
                return

            # O(1) lookup: the state right before the last action is the
            # most recently appended snapshot in self._state_cache (it was
            # captured by _store_undo_state() immediately before that
            # action's mutation), so there's no need to replay the full
            # delta history from scratch on every undo.
            if len(self._state_cache) >= 1:
                previous_state = self._state_cache[-1]
            else:
                previous_state = {
                    'class_mask': {},
                    'combined_mask': None,
                    'label_map': None,
                    'class_stats': {}
                }

            # Copy out of the cache so further edits to the live state can't
            # mutate the cached snapshot in place.
            self.class_mask = {k: v.copy() for k, v in previous_state['class_mask'].items()}
            self.combined_mask = previous_state['combined_mask'].copy() if previous_state['combined_mask'] is not None else None
            self.label_map = previous_state['label_map'].copy() if previous_state['label_map'] is not None else None
            self.class_stats = {k: v.copy() for k, v in previous_state['class_stats'].items()}

            self.mask_history.pop()
            self._state_cache.pop()

            self._rebuild_overlay(force=True)
            cv2.imshow("SAM Interactive", self.segmentation_overlay)
            cv2.waitKey(1)

        except Exception as e:
            logging.error(f"Undo failed: {str(e)}", exc_info=True)
            print("Undo failed! Technical details saved in tool_errors.log")
            if hasattr(self, 'last_overlay') and self.last_overlay is not None:
                self.segmentation_overlay = self.last_overlay.copy()
                cv2.imshow("SAM Interactive", self.segmentation_overlay)
