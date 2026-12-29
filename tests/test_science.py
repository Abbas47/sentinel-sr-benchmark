import numpy as np
import pytest
from affine import Affine
from rasterio.enums import Resampling

from sentinel_sr.raster import average_blocks, calibration, fresh_directory, metrics, same_grid


@pytest.mark.parametrize("applied,expected", [(True, 0.0), (False, -0.1)])
def test_offset_is_not_applied_twice(applied, expected):
    asset = {"raster:bands": [{"scale": 0.0001, "offset": -0.1}]}
    assert calibration(asset, {"earthsearch:boa_offset_applied": applied}) == (0.0001, expected)


def test_unknown_offset_state_is_rejected():
    with pytest.raises(ValueError, match="unknown BOA"):
        calibration({"raster:bands": [{"scale": 0.0001, "offset": -0.1}]}, {})


def test_missing_calibration_is_rejected():
    with pytest.raises(ValueError, match="Missing radiometric"):
        calibration({}, {})


def test_georeferenced_nearest_preserves_original_footprint_means():
    original = np.arange(4 * 2 * 3, dtype="float32").reshape(4, 2, 3) / 100
    transform = Affine(10, 0, 500000, 0, -10, 4800000)
    high = same_grid(original, transform, "EPSG:32616", (20, 30),
                     transform * Affine.scale(0.1), "EPSG:32616", Resampling.nearest)
    np.testing.assert_allclose(average_blocks(high, 10), original, atol=1e-7)


def test_georeferencing_shift_is_respected():
    original = np.tile(np.array([[0.1, 0.2, 0.3]], dtype="float32"), (4, 2, 1))
    transform = Affine(10, 0, 500000, 0, -10, 4800000)
    shifted = same_grid(original, transform, "EPSG:32616", (2, 3),
                        transform * Affine.translation(1, 0), "EPSG:32616", Resampling.nearest)
    np.testing.assert_allclose(shifted[:, :, 0], original[:, :, 1])
    assert np.isnan(shifted[:, :, -1]).all()


def test_masked_pixels_cannot_affect_metrics():
    original = np.full((4, 2, 2), 0.2, dtype="float32")
    predicted = original.copy()
    predicted[:, 0, 0] = 1e6
    valid = np.ones((2, 2), dtype=bool)
    valid[0, 0] = False
    score = metrics(original, predicted, valid)
    assert score["valid_pixels"] == 3
    assert all(v["rmse"] == 0 for v in score["bands"].values())


def test_known_bias_in_reflectance_units():
    original = np.full((4, 2, 2), 0.2, dtype="float32")
    score = metrics(original, original + 0.1, np.ones((2, 2), bool))
    for band in score["bands"].values():
        assert band["rmse"] == pytest.approx(0.1)
        assert band["bias"] == pytest.approx(0.1)
        assert band["psnr_range_1_db"] == pytest.approx(20)
    assert score["ndvi_mae"] == 0


def test_invalid_prediction_and_zero_ndvi_denominator():
    reference = np.zeros((4, 2, 2), dtype="float32")
    prediction = reference.copy()
    prediction[:, 0, 0] = np.nan
    score = metrics(reference, prediction, np.ones((2, 2), bool))
    assert score["valid_pixels"] == 3
    assert score["ndvi_mae"] is None
    assert score["mean_spectral_angle_deg"] is None


def test_no_valid_overlap_is_an_error():
    with pytest.raises(ValueError, match="No valid"):
        metrics(np.zeros((4, 2, 2)), np.zeros((4, 2, 2)), np.zeros((2, 2), bool))


def test_block_average_uses_every_pixel():
    source = np.array([[[1, 3], [5, 7]]], dtype="float32")
    np.testing.assert_array_equal(average_blocks(source, 2), [[[4]]])
    with pytest.raises(ValueError, match="divisible"):
        average_blocks(source, 3)


def test_existing_outputs_are_not_overwritten(tmp_path):
    out = fresh_directory(tmp_path / "results")
    (out / "keep.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        fresh_directory(out)
    assert (out / "keep.txt").read_text() == "keep"
