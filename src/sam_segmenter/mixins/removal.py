"""
RemovalMixin: class/point/box-level mask removal operations
(methodology 3.7.2).

All three granularities checkpoint state via _store_undo_state() before
mutation and conclude with a forced overlay rebuild via _rebuild_overlay()
(defined in mixins/overlay.py).
"""
import logging

import cv2
import numpy as np


class RemovalMixin:
    def _toggle_delete_mode(self):
        try:
            if self.mode == "point":
                self.point_mode = "remove" if self.point_mode == "add" else "add"
                print(f"Point mode switched to {self.point_mode}")
            elif self.mode == "box":
                self.box_mode = "remove" if self.box_mode == "add" else "add"
                print(f"Box mode switched to {self.box_mode}")
        except Exception as e:
            logging.error(f"Error toggling delete mode: {str(e)}", exc_info=True)
            print("Failed to toggle delete mode! Technical details saved in tool_errors.log")

    def _remove_mask_at_point(self, x, y):
        try:
            if self.label_map is None or not np.any(self.label_map > 0):
                print("No segmentation to remove")
                return

            clicked_class = self.label_map[y, x]
            if clicked_class == 0:
                print("No segmentation at clicked point")
                return

            mask = np.zeros((self.label_map.shape[0] + 2, self.label_map.shape[1] + 2), dtype=np.uint8)
            temp_mask = (self.label_map == clicked_class).astype(np.uint8) * 255

            cv2.floodFill(temp_mask, mask, (x, y), 255, flags=4 | (255 << 8))

            mask = mask[1:-1, 1:-1]
            mask = (mask > 0).astype(np.uint8) * 255

            self._store_undo_state()

            if clicked_class in self.class_mask:
                self.class_mask[clicked_class] = cv2.bitwise_and(
                    self.class_mask[clicked_class],
                    cv2.bitwise_not(mask)
                )

            if self.combined_mask is not None:
                self.combined_mask = cv2.bitwise_and(
                    self.combined_mask,
                    cv2.bitwise_not(mask)
                )

            removed_pixels = np.sum(mask > 0)
            self.label_map[mask > 0] = 0

            if clicked_class in self.class_stats:
                self.class_stats[clicked_class]["total_pixels"] = max(
                    0, self.class_stats[clicked_class]["total_pixels"] - removed_pixels
                )

            self._rebuild_overlay(force=True)
            cv2.imshow("SAM Interactive", self.segmentation_overlay)
        except Exception as e:
            logging.error(f"Error removing mask at point: {str(e)}", exc_info=True)
            print("Failed to remove mask! Technical details saved in tool_errors.log")

    def _remove_all_objects_of_class(self, class_id):
        try:
            if class_id not in self.classes:
                print(f"Invalid class ID: {class_id}")
                return

            if class_id not in self.class_mask or np.sum(self.class_mask[class_id]) == 0:
                print(f"No objects of class {class_id} to remove")
                return

            print(f"Selected class {class_id}: {self.classes[class_id]['name']}")
            print(f"Press 'y' to confirm deleting all objects of class {class_id}")
            if cv2.waitKey(0) & 0xFF == ord('y'):
                self._store_undo_state()

                mask = (self.label_map == class_id).astype(np.uint8) * 255

                if class_id in self.class_mask:
                    self.class_mask[class_id] = np.zeros_like(self.class_mask[class_id])

                if self.combined_mask is not None:
                    self.combined_mask = cv2.bitwise_and(
                        self.combined_mask,
                        cv2.bitwise_not(mask))

                removed_pixels = np.sum(mask > 0)
                self.label_map[self.label_map == class_id] = 0

                if class_id in self.class_stats:
                    self.class_stats[class_id]["total_pixels"] = 0

                self._rebuild_overlay(force=True)
                cv2.imshow("SAM Interactive", self.segmentation_overlay)
                print(f"Removed all objects of class {class_id}")
            else:
                print("Deletion canceled")
        except Exception as e:
            logging.error(f"Error removing all objects of class: {str(e)}", exc_info=True)
            print("Failed to remove objects! Technical details saved in tool_errors.log")

    def _remove_mask_in_box(self, box):
        try:
            if self.label_map is None or not np.any(self.label_map > 0):
                print("No segmentation to remove")
                return

            x1, y1, x2, y2 = box
            box_mask = np.zeros_like(self.label_map, dtype=np.uint8)
            box_mask[y1:y2, x1:x2] = 255

            affected_classes = np.unique(self.label_map[y1:y2, x1:x2])
            affected_classes = [c for c in affected_classes if c != 0]

            if not affected_classes:
                print("No segmentation in selected box")
                return

            self._store_undo_state()

            # Create precise removal mask
            remove_mask = np.zeros_like(self.label_map, dtype=np.uint8)
            for class_id in affected_classes:
                class_region = (self.label_map == class_id).astype(np.uint8)
                remove_mask = cv2.bitwise_or(remove_mask, cv2.bitwise_and(class_region, box_mask))

            # Apply removal to all data structures
            for class_id in affected_classes:
                if class_id in self.class_mask:
                    self.class_mask[class_id] = cv2.bitwise_and(
                        self.class_mask[class_id],
                        cv2.bitwise_not(remove_mask)
                    )

            if self.combined_mask is not None:
                self.combined_mask = cv2.bitwise_and(
                    self.combined_mask,
                    cv2.bitwise_not(remove_mask)
                )

            # Update class statistics first, while label_map still reflects
            # each class's pre-removal extent. Computing this AFTER zeroing
            # label_map would always read back 0 removed pixels, since the
            # comparison would run against an already-cleared label_map.
            for class_id in affected_classes:
                if class_id in self.class_stats:
                    removed_pixels = np.sum(np.logical_and(self.label_map == class_id, remove_mask))
                    self.class_stats[class_id]["total_pixels"] = max(
                        0, self.class_stats[class_id]["total_pixels"] - removed_pixels
                    )

            # Update label map
            self.label_map[remove_mask > 0] = 0

            # Force visual update
            self._rebuild_overlay(force=True)
            cv2.imshow("SAM Interactive", self.segmentation_overlay)
            cv2.waitKey(1)
        except Exception as e:
            logging.error(f"Error removing mask in box: {str(e)}", exc_info=True)
            print("Failed to remove mask in box! Technical details saved in tool_errors.log")
