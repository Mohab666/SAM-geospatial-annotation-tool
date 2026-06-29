#!/usr/bin/env python3
"""
CLI entry point for the interactive SAM segmentation tool.

Usage:
    python scripts/run_segmenter.py
"""
import logging
import traceback

from sam_segmenter import SAMSegmenter

if __name__ == "__main__":
    try:
        segmenter = SAMSegmenter(model_type="vit_b")
        image_path = input("Image path: ").strip()
        segmenter.load_image(image_path)
        segmenter.run()
    except Exception as e:
        logging.error(f"Main execution error: {str(e)}", exc_info=True)
        print(f"Error: {str(e)}")
        print("Technical details saved in tool_errors.log")
        traceback.print_exc()
        input("Press Enter to exit...")
