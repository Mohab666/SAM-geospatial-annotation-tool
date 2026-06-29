"""
Unit tests for DeltaCompressedState (methodology §3.6.1).

These only depend on numpy, so they run without SAM/torch/rasterio installed.
"""
import numpy as np

from sam_segmenter.delta_state import DeltaCompressedState


def _make_state(class_id, mask, total_pixels, confidence_sum):
    label_map = np.where(mask > 0, class_id, 0).astype(np.uint8)
    return {
        'class_mask': {class_id: mask.copy()},
        'combined_mask': mask.copy(),
        'label_map': label_map,
        'class_stats': {class_id: {"total_pixels": total_pixels, "confidence_sum": confidence_sum}},
    }


def test_first_checkpoint_is_full_copy():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:5, 2:5] = 255
    state = _make_state(1, mask, total_pixels=9, confidence_sum=8.0)

    delta_state = DeltaCompressedState(state, previous_state=None)

    assert np.array_equal(delta_state.delta['class_mask'][1], mask)
    assert np.array_equal(delta_state.delta['label_map'], state['label_map'])


def test_differential_branch_omits_unchanged_class():
    mask_a = np.zeros((10, 10), dtype=np.uint8)
    mask_a[0:3, 0:3] = 255
    state_a = _make_state(1, mask_a, total_pixels=9, confidence_sum=9.0)

    # State B only adds a NEW class (2); class 1 is untouched.
    mask_b = np.zeros((10, 10), dtype=np.uint8)
    mask_b[5:7, 5:7] = 255
    state_b = {
        'class_mask': {1: mask_a.copy(), 2: mask_b.copy()},
        'combined_mask': np.maximum(mask_a, mask_b),
        'label_map': np.where(mask_a > 0, 1, np.where(mask_b > 0, 2, 0)).astype(np.uint8),
        'class_stats': {
            1: {"total_pixels": 9, "confidence_sum": 9.0},
            2: {"total_pixels": 4, "confidence_sum": 3.5},
        },
    }

    delta_state = DeltaCompressedState(state_b, previous_state=state_a)

    # Class 1 unchanged -> must NOT appear in the delta's class_mask
    assert 1 not in delta_state.delta['class_mask']
    # Class 2 is new -> must appear
    assert 2 in delta_state.delta['class_mask']
    assert np.array_equal(delta_state.delta['class_mask'][2], mask_b)


def test_reconstruct_state_roundtrip_and_no_aliasing():
    mask_a = np.zeros((10, 10), dtype=np.uint8)
    mask_a[0:3, 0:3] = 255
    state_a = _make_state(1, mask_a, total_pixels=9, confidence_sum=9.0)

    mask_b = mask_a.copy()
    mask_b[6:8, 6:8] = 255
    state_b = _make_state(1, mask_b, total_pixels=13, confidence_sum=12.0)

    delta_state = DeltaCompressedState(state_b, previous_state=state_a)
    reconstructed = delta_state.reconstruct_state(state_a)

    assert np.array_equal(reconstructed['class_mask'][1], state_b['class_mask'][1])

    # Mutating the reconstructed state must never affect state_a.
    reconstructed['class_stats'][1]['total_pixels'] = 999
    assert state_a['class_stats'][1]['total_pixels'] == 9
