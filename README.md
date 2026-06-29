# SAM Segmenter

Interactive, class-aware image segmentation tool built on Meta's
[Segment Anything Model (SAM)](https://github.com/facebookresearch/segment-anything),
purpose-built for both standard imagery and geospatial rasters. Supports
point/box-prompted segmentation with cached inference, multi-class
annotation with a delta-compressed undo history, and export to PNG label
maps, CSV, COCO, and Pascal VOC formats.

This repository is the reference implementation accompanying the
_Methodology and System Design_ chapter (§3) of the associated paper —
see [Project Structure](#project-structure) below for how each module maps
to a specific section.

## Features

- **Adaptive resolution management** — bounds peak memory by downsampling
  any input raster to a configurable megapixel ceiling, with a recoverable
  mapping back to source-resolution coordinates.
- **Dual loading paths** — Pillow for standard imagery (`.png`/`.jpg`/`.jpeg`),
  `rasterio` for geospatial/wavelet-compressed rasters (`.tif`/`.tiff`/`.jp2`/`.j2k`),
  preserving CRS and affine transform metadata.
- **Cached SAM inference** — image embeddings computed once per image; a
  bounded LRU cache eliminates redundant decoder passes for repeated prompts.
- **Multi-class annotation** — up to 20 user-defined classes, each with its
  own color and alpha-blended overlay.
- **O(1) undo** — a parallel delta-compressed history (`mask_history`) and
  full-state snapshot cache (`_state_cache`) give constant-time undo
  independent of session length.
- **Three removal granularities** — point/connected-region, whole-class, and
  box-region removal, each individually undoable.
- **Multi-format export** — visual mask PNG, categorical label-map PNG, CSV
  statistics, COCO JSON, Pascal VOC XML, plus a provenance/metadata JSON
  written on every export.

## Project Structure

```
sam-segmenter/
├── src/sam_segmenter/
│   ├── __init__.py            # public API: SAMSegmenter, DeltaCompressedState
│   ├── constants.py           # MAX_CLASSES, MAX_SAM_CACHE_SIZE, CHECKPOINT_PATH, ...
│   ├── delta_state.py         # DeltaCompressedState               (3.6.1)
│   ├── segmenter.py           # SAMSegmenter: __init__/reset_state/unload_model (3.2)
│   └── mixins/
│       ├── image_loading.py   # downsampling, Pillow/rasterio loaders (3.3)
│       ├── sam_inference.py   # predict_mask + bounded LRU cache    (3.4)
│       ├── overlay.py         # update_overlay, _rebuild_overlay    (3.5)
│       ├── undo.py            # _store_undo_state, undo_last_action (3.6)
│       ├── removal.py         # point/class/box removal operations  (3.7.2)
│       ├── stats.py           # calculate_class_balance, instances  (3.7.3)
│       ├── export.py          # export_masks + COCO/Pascal builders (3.8)
│       └── interactive_ui.py  # mouse/keyboard event loop, run()
├── scripts/
│   └── run_segmenter.py       # CLI entry point
├── tests/
│   ├── test_delta_state.py
│   └── test_image_loading.py
├── requirements.txt
├── pyproject.toml
└── LICENSE
```

`SAMSegmenter` is assembled via multiple inheritance from the eight mixins
above — each mixin owns one cohesive concern, but all of them operate on the
same shared instance state (`self.image`, `self.label_map`, `self.class_mask`,
etc.), exactly as in the original single-class design. Every method keeps
its original name and signature.

## Installation

```bash
git clone https://github.com/Mohab666/SAM-geospatial-annotation-tool.git
cd SAM-geospatial-annotation-tool

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

> **Note on `pycocotools` on Windows:** it requires a C build toolchain. If
> the plain install fails, use `pip install pycocotools-windows` instead.

### Download a SAM checkpoint

This tool expects a local SAM checkpoint file (e.g. `sam_vit_b_01ec64.pth`).
Download one from the
[official SAM repository](https://github.com/facebookresearch/segment-anything#model-checkpoints),
then point `CHECKPOINT_PATH` in `src/sam_segmenter/constants.py` at it:

```python
CHECKPOINT_PATH = r"/path/to/your/sam_vit_b_01ec64.pth"
```

The `model_type` you instantiate `SAMSegmenter` with (`"vit_b"`, `"vit_l"`,
or `"vit_h"`) must match the checkpoint you downloaded.

## Usage

```bash
python scripts/run_segmenter.py
```

You'll be prompted for an image path, then an OpenCV window opens with the
following controls:

| Key / Action            | Effect                                                         |
| ----------------------- | -------------------------------------------------------------- |
| Left click (point mode) | Add or remove a SAM-predicted mask at the click                |
| Click + drag (box mode) | Add or remove a SAM-predicted mask in the box                  |
| `p`                     | Switch to point mode                                           |
| `b`                     | Switch to box mode                                             |
| `d`                     | Toggle add/remove for the current tool                         |
| `1`–`9`                 | Select active class                                            |
| `n`                     | Create a new class (name + RGB color)                          |
| `c`                     | Remove all objects of the current class                        |
| `Ctrl+Z`                | Undo last action                                               |
| `e`                     | Export (prompts for format: visual/labels/csv/coco/pascal/all) |
| `r`                     | Reset all segmentations (with confirmation)                    |
| `Esc`                   | Exit                                                           |

Exported files (and `tool_errors.log`) are written next to the source image
by default, or to a directory you pass to `export_masks(output_dir=...)`.

## Running Tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

The included tests cover `DeltaCompressedState`'s differential logic and the
megapixel-bounded downsampling math, and run without SAM/torch/rasterio
installed.

## License

MIT — see [LICENSE](LICENSE).
