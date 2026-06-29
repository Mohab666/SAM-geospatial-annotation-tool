"""
Mixin classes implementing each cohesive concern of SAMSegmenter, split out
1:1 along the methodology document's section boundaries (§3.3-§3.8). The
final SAMSegmenter class (sam_segmenter/segmenter.py) composes all of them
via multiple inheritance, so every method keeps its original name and shares
the same `self` instance state across files.
"""
