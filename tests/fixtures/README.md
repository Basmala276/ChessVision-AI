# Test fixtures

`notebook_crop_*.png` are 462x462 crops cut from the **output figure of notebook cell 15** (the
"warped 800x800" demo). They are real ChessReD photos, but downscaled and with the notebook's corner
overlay (red dots, blue outline, green labels) drawn on top, so recognition on them is degraded on
purpose. They are only used as **smoke tests** (the pipeline runs end to end and returns a
well-formed response); they are not accuracy tests and are not shown in the sample gallery.

G019_IMG000 belongs to a training game, G076_IMG099 to a test game.

Accuracy against ground truth is tested in `tests/test_samples.py` on the real held-out photos
installed by `scripts/prepare_samples.py` (skipped when no samples are installed).
