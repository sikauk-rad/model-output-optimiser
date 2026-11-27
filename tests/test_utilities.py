import warnings

import numpy as np
import pytest

from app_utilities.numbers import get_optimal_uintype

from model_output_optimiser.datatypes import NumpyNumber
from model_output_optimiser.exceptions import (
    BoundError, 
    ElementsNotFoundError,
    FeatureMismatchError, 
    ShapeError,
)
from model_output_optimiser.utilities import (
    validate_bounds,
    get_data_bounds,
    scale_data_to_bounds,
    generate_numeric_combinations,
    generate_bounds_combinations,
    get_pairwise_distance_metric,
    get_element_positions,
)

# --- Fixtures ---
@pytest.fixture
def bounds_dict():
    return {'a': (0, 1), 'b': (0, 2), 'c': (0, 3)}

@pytest.fixture
def bounds_array():
    return np.array([[0, 1], [0, 2], [0, 3]], dtype=np.float32)

@pytest.fixture
def feature_names():
    return ['a', 'b', 'c']

@pytest.fixture
def data():
    return np.array([[1, 2, 3], [4, np.nan, 6], [7, 8, 9]], dtype=np.float32)

# --- Tests for validate_bounds ---
@pytest.mark.parametrize("lb,ub,lb_min,lb_max,ub_min,ub_max", [
    (0, 1, 0, 2, 1, 3),
    (1, 2, 0, 2, 1, 3),
])
def test_validate_bounds_valid(lb, ub, lb_min, lb_max, ub_min, ub_max):
    # Should not raise
    validate_bounds(
        lb, 
        ub, 
        lb_min, 
        lb_max, 
        ub_min, 
        ub_max,
    )

@pytest.mark.parametrize("lb,ub,lb_min,lb_max,ub_min,ub_max,err", [
    (2, 1, 0, 2, 1, 3, BoundError),  # lower > upper
    (-1, 1, 0, 2, 1, 3, BoundError), # lower < lb_min
    (3, 4, 0, 2, 1, 5, BoundError),  # lower > lb_max
    (0, 0, 0, 2, 1, 3, BoundError),  # upper < ub_min
    (0, 4, 0, 2, 1, 3, BoundError),  # upper > ub_max
])
def test_validate_bounds_invalid(lb, ub, lb_min, lb_max, ub_min, ub_max, err):
    with pytest.raises(err):
        validate_bounds(
            lb, 
            ub, 
            lb_min, 
            lb_max, 
            ub_min, 
            ub_max,
        )

# --- Tests for get_data_bounds ---
def test_get_data_bounds_valid(data):
    bounds = get_data_bounds(data)
    np.testing.assert_allclose(
        bounds, 
        np.array([[1,7],[2,8],[3,9]], dtype=np.float32),
    )

def test_get_data_bounds_shape_error():
    arr = np.ones((3,3,3))
    with pytest.raises(ShapeError):
        get_data_bounds(arr)
    arr = np.ones((1,3))
    with pytest.raises(ShapeError):
        get_data_bounds(arr)

def test_get_data_bounds_dtype(data):
    bounds = get_data_bounds(data, dtype=np.float64)
    assert bounds.dtype == np.float64

# --- Tests for scale_data_to_bounds ---
def test_scale_data_to_bounds_valid():
    data = np.array([[1, 2], [3, 4]], dtype=np.float32)
    bounds = np.array([[1, 3], [2, 4]], dtype=np.float32)
    scaled = scale_data_to_bounds(data, bounds)
    np.testing.assert_allclose(scaled, np.array([[0,0],[1,1]], dtype=np.float32))

def test_scale_data_to_bounds_shape_error():
    data = np.ones((2,3))
    bounds = np.ones((2,2))
    with pytest.raises(ShapeError):
        scale_data_to_bounds(data, bounds)

def test_scale_data_to_bounds_zero_division():
    data = np.array([[1, 2], [1, 2]], dtype=np.float32)
    bounds = np.array([[1, 1], [2, 2]], dtype=np.float32)
    with pytest.raises(ZeroDivisionError):
        scale_data_to_bounds(data, bounds)

def test_scale_data_to_bounds_dtype():
    data = np.array([[1, 2], [3, 4]], dtype=np.float32)
    bounds = np.array([[1, 3], [2, 4]], dtype=np.float32)
    scaled = scale_data_to_bounds(data, bounds, dtype=np.float64)
    assert scaled.dtype == np.float64

# --- Tests for generate_numeric_combinations ---
def test_generate_numeric_combinations_basic():
    arr = generate_numeric_combinations(4, 2)
    expected = np.array([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]], dtype=np.uint8)
    np.testing.assert_array_equal(arr, expected)

def test_generate_numeric_combinations_k_eq_n():
    arr = generate_numeric_combinations(3, 3)
    expected = np.array([[0,1,2]], dtype=np.uint8)
    np.testing.assert_array_equal(arr, expected)

def test_generate_numeric_combinations_k_gt_n_warn():
    with warnings.catch_warnings(record=True) as w:
        arr = generate_numeric_combinations(2, 3)
        assert arr.shape[0] == 0
        assert any("No combinations possible" in str(warn.message) for warn in w)

# --- Tests for generate_bounds_combinations ---
def test_generate_bounds_combinations_dict(bounds_dict):
    nonzero_constraints = [(['a', 'b'], 1)]
    result = generate_bounds_combinations(bounds_dict, nonzero_constraints)
    expected = np.array([
        [[0,1],[0,0],[0,3]],
        [[0,0],[0,2],[0,3]]
    ], dtype=np.float32)
    np.testing.assert_allclose(result, expected)

def test_generate_bounds_combinations_array(bounds_array, feature_names):
    nonzero_constraints = [(['a', 'b'], 1)]
    result = generate_bounds_combinations(bounds_array, nonzero_constraints, feature_names)
    expected = np.array([
        [[0,1],[0,0],[0,3]],
        [[0,0],[0,2],[0,3]]
    ], dtype=np.float32)
    np.testing.assert_allclose(result, expected)

def test_generate_bounds_combinations_multiple_constraints(bounds_dict):
    nonzero_constraints = [(['a', 'b'], 1), (['c'], 1)]
    result = generate_bounds_combinations(bounds_dict, nonzero_constraints)
    # 2 (from first constraint) * 1 (from second) = 2
    assert result.shape == (2, 3, 2)
    # All c's must be nonzero
    assert np.all(result[:,:,1][:,2] != 0)

def test_generate_bounds_combinations_feature_mismatch(bounds_dict):
    nonzero_constraints = [(['a', 'd'], 1)]
    with pytest.raises(FeatureMismatchError):
        generate_bounds_combinations(bounds_dict, nonzero_constraints)

def test_generate_bounds_combinations_no_constraints(bounds_dict):
    result = generate_bounds_combinations(bounds_dict, [])
    expected = np.array([[0,1],[0,2],[0,3]], dtype=np.float32)[None]
    np.testing.assert_allclose(result, expected)

def test_generate_bounds_combinations_array_missing_feature_names(bounds_array):
    with pytest.raises(TypeError):
        generate_bounds_combinations(bounds_array, [(['a'], 1)])

# --- Tests for get_pairwise_distance_metric ---
def test_get_pairwise_distance_metric_nan(data):
    assert get_pairwise_distance_metric(data) == 'nan_euclidean'

def test_get_pairwise_distance_metric_no_nan():
    arr = np.ones((3,3))
    assert get_pairwise_distance_metric(arr) == 'euclidean'

# --- Tests for get_element_positions ---
def test_get_element_positions_basic():
    seq = np.array(['a', 'b', 'c', 'd'])
    elems = np.array(['b', 'd'])
    pos = get_element_positions(seq, elems)
    np.testing.assert_array_equal(pos, [1,3])

def test_get_element_positions_int():
    seq = np.array([10, 20, 30, 40])
    elems = np.array([30, 10])
    pos = get_element_positions(seq, elems)
    np.testing.assert_array_equal(pos, [2,0])

def test_get_element_positions_unsorted():
    seq = np.array([5, 2, 8, 1])
    elems = np.array([2, 8])
    pos = get_element_positions(seq, elems)
    np.testing.assert_array_equal(pos, [1,2])

def test_get_element_positions_with_sorter():
    seq = np.array([5, 2, 8, 1])
    elems = np.array([2, 8])
    sorter = np.argsort(seq)
    pos = get_element_positions(seq, elems, sorter)
    np.testing.assert_array_equal(pos, [1,2])

def test_get_element_positions_missing_element():
    seq = np.array([1,2,3])
    elems = np.array([4])
    # No error, but result may be out of bounds or incorrect
    with pytest.raises(ElementsNotFoundError):
        pos = get_element_positions(seq, elems, verify_presence=True)