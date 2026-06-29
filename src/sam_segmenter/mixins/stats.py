"""
StatsMixin: derived statistics and instance counting (methodology 3.7.3).
"""
import logging

import cv2
import numpy as np


class StatsMixin:
    def calculate_class_balance(self):
        try:
            if not hasattr(self, 'image') or not hasattr(self, 'image_meta'):
                return {}

            total_pixels = self.image.shape[0] * self.image.shape[1]
            if total_pixels <= 0:
                return {}

            balance = {}
            for class_id, stats in self.class_stats.items():
                try:
                    coverage = (stats["total_pixels"] / total_pixels) * 100
                    avg_confidence = (stats["confidence_sum"] / stats["total_pixels"]) if stats[
                                                                                              "total_pixels"] > 0 else 0
                    instances = self._count_instances_from_label_map(class_id)

                    balance[class_id] = {
                        "coverage_percent": round(coverage, 2),
                        "average_confidence": round(avg_confidence, 3),
                        "instances": instances
                    }
                except (KeyError, ZeroDivisionError):
                    continue

            return balance
        except Exception as e:
            logging.error(f"Error calculating class balance: {str(e)}", exc_info=True)
            print("Failed to calculate class balance! Technical details saved in tool_errors.log")
            return {}

    def _count_instances_from_label_map(self, class_id):
        """Count actual instances of a class from the label map"""
        try:
            if self.label_map is None or class_id not in self.classes:
                return 0

            class_mask = (self.label_map == class_id).astype(np.uint8)
            num_labels, _ = cv2.connectedComponents(class_mask)
            return max(0, num_labels - 1)
        except Exception as e:
            logging.error(f"Error counting instances: {str(e)}", exc_info=True)
            print("Failed to count instances! Technical details saved in tool_errors.log")
            return 0
