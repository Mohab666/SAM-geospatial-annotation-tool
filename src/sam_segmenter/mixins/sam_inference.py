"""
SAMInferenceMixin: SAM prompt handling, best-mask selection, and the bounded
LRU inference cache (methodology 3.4.1 / 3.4.2).
"""
import logging

import numpy as np

from ..constants import MAX_SAM_CACHE_SIZE


class SAMInferenceMixin:
    def predict_mask(self, input_point=None, input_box=None):
        try:
            if input_point is not None and input_box is not None:
                raise ValueError("Cannot provide both input_point and input_box")

            cache_key = None
            if input_point is not None:
                if not isinstance(input_point, np.ndarray):
                    input_point = np.array(input_point)
                if input_point.ndim != 2 or input_point.shape[1] != 2:
                    raise ValueError("input_point must be Nx2 array")
                cache_key = f"point_{input_point.tobytes()}"
            elif input_box is not None:
                if not isinstance(input_box, np.ndarray):
                    input_box = np.array(input_box)
                if input_box.size != 4:
                    raise ValueError("input_box must have 4 elements [x1,y1,x2,y2]")
                cache_key = f"box_{input_box.tobytes()}"
            else:
                raise ValueError("Either input_point or input_box must be provided")

            if cache_key in self._sam_output_cache:
                # Refresh recency so frequently-reused prompts survive eviction
                self._sam_output_cache.move_to_end(cache_key)
                return self._sam_output_cache[cache_key]

            if input_point is not None:
                masks, scores, _ = self.predictor.predict(
                    point_coords=input_point,
                    point_labels=np.array([1]),
                    multimask_output=True
                )
            elif input_box is not None:
                masks, scores, _ = self.predictor.predict(
                    box=input_box,
                    multimask_output=True
                )

            if len(masks) == 0:
                return None, 0.0

            best_idx = np.argmax(scores)
            result = (masks[best_idx].astype(np.uint8) * 255, scores[best_idx])

            self._sam_output_cache[cache_key] = result
            self._sam_output_cache.move_to_end(cache_key)
            # Bound the cache so it can't grow unbounded over a long labeling session
            if len(self._sam_output_cache) > MAX_SAM_CACHE_SIZE:
                self._sam_output_cache.popitem(last=False)

            return result

        except Exception as e:
            logging.error(f"Prediction failed: {str(e)}", exc_info=True)
            print("Prediction failed! Technical details saved in tool_errors.log")
            return None, 0.0
