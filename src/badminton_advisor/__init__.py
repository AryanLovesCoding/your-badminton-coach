import os as _os

# PyTorch and LightGBM both ship an OpenMP runtime; tolerate the duplicate (see app/vision_worker.py).
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
