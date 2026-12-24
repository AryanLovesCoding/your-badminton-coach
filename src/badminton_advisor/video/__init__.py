"""Video analysis: a whole rally or a whole match -> rallies, shots, feedback and a match report.

Process split (see app/video_jobs.py): everything that needs PyTorch (YOLO pose, ShuttleNet)
runs in `vision_stage.run` inside a torch-only child process; everything that needs LightGBM
(the planner) runs in `coach.run` inside a LightGBM-only child process. The modules that are
pure numpy / OpenCV (io, segment, track, hits, strokes, score_ocr, doubles) can be imported by
either side, so none of them may import torch or lightgbm at module level.
"""
