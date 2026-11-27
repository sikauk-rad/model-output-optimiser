from typing import Literal
from unittest.mock import create_autospec

import numpy as np
import pytest
from scipy import optimize

from model_output_optimiser.optimiser import ConstrainedEstimatorOptimiser
from model_output_optimiser.datatypes import (
    DifferentialEvolutionStrategy, 
    EstimatorProtocol,
    FeatureCalculator,
    NumpyNumber,
)
from model_output_optimiser.exceptions import (
    DuplicateFeatureError,
    FeatureMismatchError,
    NoFeatureNamesError,
    ShapeError,
)

# --- Fixtures ---
@pytest.fixture
def mock_estimator() -> EstimatorProtocol:
    estimator = create_autospec(EstimatorProtocol, spec_set=True)
    estimator.feature_names_in_ = np.array(
        ['feature1', 'feature2', 'feature3'], 
        dtype=np.str_,
    )
    return estimator

@pytest.fixture
def training_data() -> np.ndarray[tuple[Literal[3], Literal[4]], np.dtype[np.float32]]:
    return np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]], dtype=np.float32)

@pytest.fixture
def feature_calculators() -> dict[str, FeatureCalculator]:
    return {
        'feature4': lambda x: x[:, 0] + 1,
    }

@pytest.fixture
def user_defined_features() -> dict[str, NumpyNumber]:
    return {'feature1': 10}

@pytest.fixture
def variable_bounds() -> dict[str, tuple[NumpyNumber, NumpyNumber]]:
    return {
        'feature2': (0, 20),
        'feature3': (10,20),
    }

@pytest.fixture
def variable_prices() -> dict[str, NumpyNumber]:
    return {
        'feature2': 2.0,
        'feature3': 3.0,
    }

# --- Tests for ConstrainedEstimatorOptimiser ---
def test_initialisation():
    optimiser = ConstrainedEstimatorOptimiser()
    assert optimiser is not None

def test_verify_and_register_feature_names_valid(mock_estimator, training_data):
    optimiser = ConstrainedEstimatorOptimiser()
    optimiser._verify_and_register_feature_names(
        model=mock_estimator,
        training_data=training_data,
        variables_keys=variable_bounds().keys(),
        user_defined_features_keys=user_defined_features().keys(),
        feature_calculators_keys=feature_calculators().keys(),
    )
    assert np.array_equal(optimiser.feature_names, mock_estimator.feature_names_in_)
    assert optimiser.n_features == 3

def test_verify_and_register_feature_names_no_feature_names(
    mock_estimator, 
    training_data,
):
    mock_estimator.feature_names_in_ = None
    optimiser = ConstrainedEstimatorOptimiser()
    with pytest.raises(NoFeatureNamesError):
        optimiser._verify_and_register_feature_names(
            model=mock_estimator,
            training_data=training_data,
            variables_keys=variable_bounds().keys(),
            user_defined_features_keys=user_defined_features().keys(),
            feature_calculators_keys=feature_calculators().keys(),
        )

def test_verify_and_register_feature_names_feature_mismatch(mock_estimator, training_data):
    optimiser = ConstrainedEstimatorOptimiser()
    with pytest.raises(FeatureMismatchError):
        optimiser._verify_and_register_feature_names(
            model=mock_estimator,
            training_data=training_data,
            variables_keys=dict.fromkeys(('feature2', 'feature4')).keys(),  # feature4 does not exist
            user_defined_features_keys=user_defined_features().keys(),
            feature_calculators_keys=feature_calculators().keys(),
        )

def test_register_problem_bounds(mock_estimator, training_data):
    optimiser = ConstrainedEstimatorOptimiser()
    optimiser._verify_and_register_feature_names(
        model=mock_estimator,
        training_data=training_data,
        variables_keys=variable_bounds().keys(),
        user_defined_features_keys=user_defined_features().keys(),
        feature_calculators_keys=feature_calculators().keys(),
    )
    training_data_bounds = np.array([[0, 10], [0, 20], [0, 30], [0, 40]], dtype=np.float32)
    bounds_array = optimiser._register_problem_bounds(
        variable_bounds(), 
        training_data_bounds,
    )
    expected_bounds = np.array([[0, 10], [0, 20], [10, 20], [0, 40]], dtype=np.float32)
    np.testing.assert_array_equal(bounds_array, expected_bounds)

def test_create_price_array(mock_estimator):
    optimiser = ConstrainedEstimatorOptimiser()
    optimiser.variable_names_array = np.array(['feature2', 'feature3'], dtype=np.str_)
    price_array = optimiser._create_price_array(variable_prices)
    expected_price_array = np.array(object=[2.0, 3.0], dtype=np.float32)
    np.testing.assert_array_equal(price_array, expected_price_array)

def test_create_base_row(mock_estimator):
    optimiser = ConstrainedEstimatorOptimiser()
    optimiser.feature_names_array = np.array(['feature1', 'feature2', 'feature3'], dtype=np.str_)
    user_defined_features = {'feature1': 10}
    base_row = optimiser._create_base_row(user_defined_features)
    expected_base_row = np.array([10, 20, 0], dtype=np.float32)  # feature3 is not defined
    np.testing.assert_array_equal(base_row, expected_base_row)

def test_reshape_optimiser_variables_input_1d():
    optimiser = ConstrainedEstimatorOptimiser()
    reshaped = optimiser._reshape_optimiser_variables_input(np.array([1]))
    expected_shape = (1, 3)
    assert reshaped.shape == expected_shape

def test_reshape_optimiser_variables_input_2d():
    optimiser = ConstrainedEstimatorOptimiser()
    reshaped = optimiser._reshape_optimiser_variables_input(np.array([[1, 2], [3, 4]]))
    expected_shape = (2, 2)
    assert reshaped.shape == expected_shape

def test_reshape_optimiser_variables_input_shape_error():
    optimiser = ConstrainedEstimatorOptimiser()
    with pytest.raises(ShapeError):
        optimiser._reshape_optimiser_variables_input(np.array([[[1, 2], [3, 4]]]))

def test_loss_function(mock_estimator):
    optimiser = ConstrainedEstimatorOptimiser()
    optimiser.model = mock_estimator
    optimiser.base_row = np.array([1, 2, 3], dtype=np.float32)
    optimiser.minimise_output = True
    mock_estimator.predict.return_value = np.array([5], dtype=np.float32)
    loss = optimiser.loss_function(np.array([[1, 2]]))
    np.testing.assert_array_equal(loss, np.array([5]))

def test_distance_function(mock_estimator):
    optimiser = ConstrainedEstimatorOptimiser()
    optimiser.base_row = np.array([1, 2, 3], dtype=np.float32)
    optimiser._training_data_scaled = np.array([[1, 2, 3]], dtype=np.float32)
    optimiser._bounds_array = np.array([[0, 10], [0, 20], [0, 30]], dtype=np.float32)
    optimiser._distance_metric = 'euclidean'
    distances = optimiser.distance_function(np.array([[1, 2]]))
    assert distances.shape == (1,)

def test_generate_linear_constraint():
    optimiser = ConstrainedEstimatorOptimiser()
    optimiser.variable_names_array = np.array(['feature1', 'feature2'], dtype=np.str_)
    optimiser._variables_set = {'feature1', 'feature2'}
    sum_constraints = [(['feature1', 'feature2'], 0, 10)]
    price_constraint = 5
    linear_constraint = optimiser._generate_linear_constraint(sum_constraints, price_constraint)
    assert linear_constraint is not None

def test_generate_linear_constraint_feature_mismatch():
    optimiser = ConstrainedEstimatorOptimiser()
    optimiser.variable_names_array = np.array(['feature1'], dtype=np.str_)
    optimiser._variables_set = {'feature1'}
    sum_constraints = [(['feature1', 'feature2'], 0, 10)]  # feature2 does not exist
    with pytest.raises(FeatureMismatchError):
        optimiser._generate_linear_constraint(sum_constraints, None)

def test_generate_linear_constraint_duplicate_feature():
    optimiser = ConstrainedEstimatorOptimiser()
    optimiser.variable_names_array = np.array(['feature1'], dtype=np.str_)
    optimiser._variables_set = {'feature1'}
    sum_constraints = [(['feature1', 'feature1'], 0, 10)]  # duplicate feature
    with pytest.raises(DuplicateFeatureError):
        optimiser._generate_linear_constraint(sum_constraints, None)

def test_set_up_optimisation(mock_estimator, training_data, feature_calculators, user_defined_features, variable_bounds, variable_prices):
    optimiser = ConstrainedEstimatorOptimiser()
    optimiser.set_up_optimisation(
        model=mock_estimator,
        training_data=training_data,
        feature_calculators=feature_calculators,
        user_defined_features=user_defined_features,
        variable_bounds=variable_bounds,
        variable_prices=variable_prices,
        minimise_output=True,
    )
    assert optimiser.model == mock_estimator
    assert optimiser.training_data.shape == training_data.shape
    assert optimiser.variable_bounds == variable_bounds

def test_set_up_optimisation_feature_mismatch(mock_estimator, training_data, variable_bounds, variable_prices):
    optimiser = ConstrainedEstimatorOptimiser()
    with pytest.raises(FeatureMismatchError):
        optimiser.set_up_optimisation(
            model=mock_estimator,
            training_data=training_data,
            feature_calculators={},
            user_defined_features={},
            variable_bounds=variable_bounds,
            variable_prices={},
            minimise_output=True,
        )

def test_perform_optimisation(mock_estimator, training_data, feature_calculators, user_defined_features, variable_bounds, variable_prices):
    optimiser = ConstrainedEstimatorOptimiser()
    optimiser.set_up_optimisation(
        model=mock_estimator,
        training_data=training_data,
        feature_calculators=feature_calculators,
        user_defined_features=user_defined_features,
        variable_bounds=variable_bounds,
        variable_prices=variable_prices,
        minimise_output=True,
    )
    mock_estimator.predict.return_value = np.array([5], dtype=np.float32)
    result = optimiser.perform_optimisation(iterations=1, return_all_results=False)
    assert isinstance(result, optimize.OptimizeResult)

def test_perform_optimisation_return_all_results(mock_estimator, training_data, feature_calculators, user_defined_features, variable_bounds, variable_prices):
    optimiser = ConstrainedEstimatorOptimiser()
    optimiser.set_up_optimisation(
        model=mock_estimator,
        training_data=training_data,
        feature_calculators=feature_calculators,
        user_defined_features=user_defined_features,
        variable_bounds=variable_bounds,
        variable_prices=variable_prices,
        minimise_output=True,
    )
    mock_estimator.predict.return_value = np.array([5], dtype=np.float32)
    results = optimiser.perform_optimisation(iterations=1, return_all_results=True)
    assert isinstance(results, list)
    assert all(isinstance(res, optimize.OptimizeResult) for res in results)