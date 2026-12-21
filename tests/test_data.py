import json

import numpy as np
import pandas as pd
import pytest

from badminton_advisor.data.shuttleset import STROKES_FILE, _match_geometry, pixels_to_metres


def test_pixels_to_metres_maps_annotated_corners_to_court_corners():
    # real homography row from ShuttleSet (Momota vs Chou, Fuzhou Open 2019)
    row = pd.Series({
        "homography_matrix": json.dumps([[1.0606627138451856, 0.3439667138673875, -497.8978610611467],
                                         [0.011919581725440269, 4.586662980083068, -1176.8442597836183],
                                         [4.8478780487874024e-06, 0.002012572611469505, 1.0]]),
        "upleft_x": 407.6, "upright_x": 867.0, "downleft_x": 307.2, "downright_x": 973.0,
        "upleft_y": 308.6, "upright_y": 307.4, "downleft_y": 671.2, "downright_y": 669.4,
    })
    H, bounds = _match_geometry(row)
    x, y = pixels_to_metres([407.6, 973.0], [308.6, 669.4], H, bounds)
    assert np.allclose([x[0], y[0]], [0, 0], atol=0.05)
    assert np.allclose([x[1], y[1]], [6.1, 13.4], atol=0.05)


@pytest.mark.skipif(not STROKES_FILE.exists(), reason="run scripts/download_data.py first")
def test_processed_strokes_are_in_hitter_frame():
    df = pd.read_csv(STROKES_FILE)
    assert df["match_id"].nunique() >= 90
    assert (df["hit_y"] > 6.7).all()
    assert (df["opp_y"] < 6.7).mean() > 0.99  # small annotation noise around the net is tolerated
    # almost all of A's shots land on B's half
    assert (df["land_y"].dropna() < 6.7).mean() > 0.95
    assert set(df["hitter_wins"].unique()) <= {0, 1}
