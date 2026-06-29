"""
Unit tests for the megapixel-bounded adaptive downsampling math
(methodology §3.3.1), isolated from the rest of SAMSegmenter.
"""
from sam_segmenter.mixins.image_loading import ImageLoaderMixin


class _Dummy(ImageLoaderMixin):
    """Minimal stand-in exposing only the attribute _calculate_downsample_factor needs."""
    def __init__(self, max_megapixels):
        self.max_megapixels = max_megapixels


def test_no_downsample_when_under_budget():
    loader = _Dummy(max_megapixels=16.0)
    factor = loader._calculate_downsample_factor(height=2000, width=2000)  # 4 MP
    assert factor == 1.0


def test_downsample_factor_is_reciprocal_of_integer():
    loader = _Dummy(max_megapixels=16.0)
    # 8000x8000 = 64 MP, well over the 16 MP budget
    factor = loader._calculate_downsample_factor(height=8000, width=8000)
    assert factor < 1.0
    # snapped to 1/round(1/s) -> 1/n for some integer n
    n = round(1 / factor)
    assert abs(factor - 1.0 / n) < 1e-9


def test_downsample_factor_clamped_to_minimum():
    loader = _Dummy(max_megapixels=16.0)
    # Pathologically large raster
    factor = loader._calculate_downsample_factor(height=100000, width=100000)
    assert factor >= 0.1
