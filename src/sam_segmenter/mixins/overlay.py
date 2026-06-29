"""
OverlayMixin: multi-class annotation state updates and alpha-blended overlay
compositing (methodology 3.5).

update_overlay applies the incremental, single-mask blending path (3.5.1 /
3.5.2); _rebuild_overlay recomputes the full overlay from the categorical
label_map whenever a global state change occurs (3.5.2 / 3.5.3).
"""
import logging

import cv2
import numpy as np


class OverlayMixin:
    def update_overlay(self, mask, class_id=None, confidence=1.0):
        try:
            if mask is None or mask.size == 0:
                raise ValueError("Invalid mask provided")

            if class_id is None:
                class_id = self.current_class_id
            elif class_id not in self.classes:
                raise ValueError(f"Invalid class_id: {class_id}")

            if mask.shape != (self.image.shape[0], self.image.shape[1]):
                raise ValueError("Mask dimensions don't match image dimensions")

            if self.label_map is None:
                self.label_map = np.zeros((self.image.shape[0], self.image.shape[1]), dtype=np.uint8)

            existing_mask = self.label_map > 0
            new_area = mask > 0
            overlap = np.logical_and(existing_mask, new_area)

            if np.any(overlap):
                print("Warning: This area already has segmentation. Skipping duplicate.")
                return False

            # Undo checkpoint is captured first, before ANY state mutation -
            # including the class_stats entry below - so the snapshot truly
            # reflects the state immediately prior to this action.
            self._store_undo_state()

            if class_id not in self.class_stats:
                self.class_stats[class_id] = {
                    "total_pixels": 0,
                    "confidence_sum": 0.0
                }

            if mask.ndim == 3 and mask.shape[0] == 1:
                 mask = mask[0]  # Safely drops the batch channel without collapsing 1-pixel dimensions

            if class_id not in self.class_mask:
                self.class_mask[class_id] = np.zeros_like(mask)

            if self.class_mask[class_id].shape != mask.shape:
                raise ValueError("Mask shape mismatch during update")
            self.class_mask[class_id] = cv2.bitwise_or(self.class_mask[class_id], mask)

            if self.combined_mask is None:
                self.combined_mask = np.zeros_like(mask)
            self.combined_mask = cv2.bitwise_or(self.combined_mask, mask)

            self.label_map[mask > 0] = class_id

            mask_pixels = np.sum(mask > 0)
            self.class_stats[class_id]["total_pixels"] += mask_pixels
            self.class_stats[class_id]["confidence_sum"] += confidence * mask_pixels

            class_props = self.classes.get(class_id)
            if not class_props:
                raise ValueError(f"Class properties not found for id {class_id}")

            color = class_props["color"]
            if len(color) != 3 or any(not isinstance(c, int) or c < 0 or c > 255 for c in color):
                raise ValueError(f"Invalid color format for class {class_id}")
            color_bgr = np.array([color[2], color[1], color[0]], dtype=np.uint8)

            base_alpha = class_props["alpha"]
            if not 0 <= base_alpha <= 1:
                raise ValueError(f"Invalid alpha value {base_alpha} for class {class_id}")

            mask_float = (mask / 255.0).astype(np.float32)
            overlay = self.segmentation_overlay.astype(np.float32)

            for c in range(3):
                overlay[:, :, c] = (
                        overlay[:, :, c] * (1 - base_alpha * mask_float) +
                        color_bgr[c] * (base_alpha * mask_float))

            self.segmentation_overlay = overlay.astype(np.uint8)
            self.last_mask = mask
            self.last_class = class_id

            return True

        except Exception as e:
            logging.error(f"Overlay update failed: {str(e)}", exc_info=True)
            print("Overlay update failed! Technical details saved in tool_errors.log")
            if self.last_overlay is not None:
                self.segmentation_overlay = self.last_overlay.copy()
            return False

    def _rebuild_overlay(self, force=False):
        try:
            if self.image_display is None:
                return

            # Create base overlay from current display image
            overlay = self.image_display.copy()

            if self.label_map is None or not np.any(self.label_map > 0):
                self.segmentation_overlay = overlay
                return

            # Resize label map to match current display dimensions
            display_h, display_w = overlay.shape[:2]
            resized_label_map = cv2.resize(
                self.label_map,
                (display_w, display_h),  # OpenCV uses (width, height) order
                interpolation=cv2.INTER_NEAREST  # Preserve hard edges
            )

            # Convert to float for alpha blending
            overlay_float = overlay.astype(np.float32)
            class_ids = np.unique(resized_label_map)
            class_ids = class_ids[class_ids != 0]

            for class_id in class_ids:
                if class_id not in self.classes:
                    continue

                # Create mask from resized labels
                mask = (resized_label_map == class_id).astype(np.float32)
                if np.sum(mask) == 0:
                    continue

                # Get class properties
                class_props = self.classes[class_id]
                alpha = class_props["alpha"]
                color = np.array(class_props["color"][::-1], dtype=np.float32)  # BGR format

                # Alpha blending
                color_layer = np.zeros_like(overlay_float)
                color_layer[:] = color  # Fill with class color

                # Blend using the mask
                mask_3d = mask[:, :, np.newaxis]
                overlay_float = overlay_float * (1 - alpha * mask_3d) + color_layer * alpha * mask_3d

            # Finalize overlay
            self.segmentation_overlay = np.clip(overlay_float, 0, 255).astype(np.uint8)
            self.last_overlay = self.segmentation_overlay.copy()

        except Exception as e:
            logging.error(f"Error rebuilding overlay: {str(e)}", exc_info=True)
            print("Failed to rebuild overlay! Technical details saved in tool_errors.log")
