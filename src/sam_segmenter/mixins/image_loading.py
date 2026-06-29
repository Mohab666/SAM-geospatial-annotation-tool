"""
ImageLoaderMixin: image acquisition and adaptive resolution management
(methodology 3.3).

Covers megapixel-bounded adaptive downsampling (_calculate_downsample_factor,
_smart_resize), the two format-specific loading paths for standard imagery
vs. geospatial/wavelet-compressed rasters (_load_with_pillow,
_load_geospatial), and the top-level load_image entry point that routes
between them and (re)initializes per-image SAM/annotation state.
"""
import math
import os
import time
from collections import OrderedDict

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from PIL import Image
import logging

from ..constants import GEOSPATIAL_EXTENSIONS


class ImageLoaderMixin:
    def _calculate_downsample_factor(self, height, width):
        current_mp = (height * width) / 1_000_000
        if current_mp <= self.max_megapixels:
            return 1.0

        scale_factor = math.sqrt(self.max_megapixels / current_mp)
        rounded_factor = 1 / round(1 / scale_factor)
        return max(0.1, rounded_factor)

    def _smart_resize(self, image, scale_factor):
        if scale_factor == 1.0:
            return image

        height, width = image.shape[:2]
        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)

        if scale_factor < 1.0:
            return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        else:
            return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)

    def _load_with_pillow(self, path):
        try:
            img = Image.open(path)

            if img.mode == 'I;16':
                img = img.point(lambda i: i * (1. / 256)).convert('L')

            if img.mode != 'RGB':
                img = img.convert('RGB')

            img_array = np.array(img)
            original_h, original_w = img_array.shape[:2]

            scale_factor = self._calculate_downsample_factor(original_h, original_w)
            self._scale_factor = scale_factor

            if scale_factor < 1.0:
                img_array = self._smart_resize(img_array, scale_factor)
                logging.info(f"Downsampled from {original_w}x{original_h} to {img_array.shape[1]}x{img_array.shape[0]}")

            return img_array, None

        except Exception as e:
            logging.error(f"Pillow load error: {str(e)}", exc_info=True)
            raise ValueError(f"Error loading image with Pillow: {str(e)}")

    def _load_geospatial(self, path):
        try:
            with rasterio.open(path) as src:
                original_h, original_w = src.shape
                scale_factor = self._calculate_downsample_factor(original_h, original_w)
                self._scale_factor = scale_factor

                # Always read all available bands
                bands = list(range(1, src.count + 1))

                if scale_factor < 1.0:
                    new_w = int(original_w * scale_factor)
                    new_h = int(original_h * scale_factor)
                    img = src.read(
                        bands,
                        out_shape=(len(bands), new_h, new_w),
                        resampling=Resampling.average
                    )
                    transform = src.transform * src.transform.scale(
                        (src.width / new_w),
                        (src.height / new_h)
                    )
                else:
                    img = src.read(bands)
                    transform = src.transform

                img = np.moveaxis(img, 0, -1)

                # Handle RGB conversion
                if img.shape[-1] == 1:
                    img = np.repeat(img, 3, axis=-1)
                elif img.shape[-1] == 2:
                    img = np.concatenate([img, np.zeros_like(img[:, :, :1])], axis=-1)
                elif img.shape[-1] >= 3:
                    img = img[:, :, :3]

                if img.dtype != np.uint8:
                    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

                self.image = img

                meta = {
                    'crs': str(src.crs) if src.crs else None,
                    'transform': list(transform),
                    'bounds': list(src.bounds),
                    'original_shape': (original_h, original_w)
                }
                return self.image, meta

        except Exception as e:
            logging.error(f"Rasterio load error: {str(e)}", exc_info=True)
            raise ValueError(f"Error loading geospatial image: {str(e)}")

    def load_image(self, image_path):
        try:
            self.load_start_time = time.time()
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"File not found: {image_path}")

            lower_path = image_path.lower()
            if lower_path.endswith(GEOSPATIAL_EXTENSIONS):
                self._original_image, meta = self._load_geospatial(image_path)
                self.image_meta.update({
                    'is_geospatial': True,
                    'original_crs': meta['crs'],
                    'transform': meta['transform'],
                    'original_shape': meta['original_shape'],
                    'downsampled': self._scale_factor < 1.0
                })
            else:
                self._original_image, _ = self._load_with_pillow(image_path)
                self.image_meta.update({
                    'is_geospatial': False,
                    'original_shape': self._original_image.shape[:2],
                    'downsampled': self._scale_factor < 1.0
                })

            self.image = self._original_image
            self.image_display = cv2.cvtColor(self.image, cv2.COLOR_RGB2BGR)
            self.segmentation_overlay = self.image_display.copy()
            self.last_overlay = self.segmentation_overlay.copy()
            self.image_path = image_path

            # Initialize SAM
            self._sam_output_cache = OrderedDict()
            self.predictor.set_image(self.image)

            # Reset segmentation state
            self.class_mask.clear()
            self.combined_mask = None
            self.class_stats.clear()
            self.label_map = np.zeros((self.image.shape[0], self.image.shape[1]), dtype=np.uint8)
            self.mask_history.clear()
            self._state_cache.clear()

            load_time = time.time() - self.load_start_time
            print(f"\nImage loaded in: {load_time:.2f} seconds")
            if self.image_meta['downsampled']:
                orig_h, orig_w = self.image_meta['original_shape']
                print(f"Downsampled from {orig_w}x{orig_h} to {self.image.shape[1]}x{self.image.shape[0]} "
                      f"(scale factor: {self._scale_factor:.2f})")

        except Exception as e:
            logging.error(f"Failed to load image: {str(e)}", exc_info=True)
            print(f"Failed to load image! Technical details saved in tool_errors.log")
            raise
