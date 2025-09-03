import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path)


@pytest.fixture
def sample_image():
    """Create a sample numpy array representing an image."""
    return np.random.rand(100, 100, 3).astype(np.float32)


@pytest.fixture
def sample_grayscale_image():
    """Create a sample grayscale numpy array."""
    return np.random.rand(100, 100).astype(np.float32)


@pytest.fixture
def mock_config():
    """Provide a mock configuration object."""
    config = MagicMock()
    config.batch_size = 32
    config.learning_rate = 0.001
    config.epochs = 10
    config.model_name = "test_model"
    return config


@pytest.fixture
def mock_device():
    """Mock torch device."""
    with patch('torch.cuda.is_available', return_value=False):
        yield "cpu"


@pytest.fixture
def sample_data_path(temp_dir):
    """Create sample data files for testing."""
    data_dir = temp_dir / "data"
    data_dir.mkdir(exist_ok=True)
    
    # Create some dummy files
    (data_dir / "sample.txt").write_text("sample data")
    (data_dir / "config.json").write_text('{"test": true}')
    
    return data_dir


@pytest.fixture
def mock_logger():
    """Provide a mock logger."""
    logger = MagicMock()
    logger.info = MagicMock()
    logger.warning = MagicMock()
    logger.error = MagicMock()
    logger.debug = MagicMock()
    return logger


@pytest.fixture(autouse=True)
def reset_environment():
    """Reset environment before each test."""
    yield
    # Clean up any global state if needed


@pytest.fixture
def mock_model():
    """Create a mock model for testing."""
    model = MagicMock()
    model.train = MagicMock()
    model.eval = MagicMock()
    model.parameters = MagicMock(return_value=[])
    model.state_dict = MagicMock(return_value={})
    model.load_state_dict = MagicMock()
    return model


@pytest.fixture
def sample_batch():
    """Create a sample batch of data."""
    return {
        'images': np.random.rand(4, 3, 224, 224).astype(np.float32),
        'labels': np.array([0, 1, 2, 3]),
        'metadata': {'batch_size': 4}
    }


@pytest.fixture
def mock_file_system(monkeypatch):
    """Mock file system operations."""
    mock_exists = MagicMock(return_value=True)
    mock_open = MagicMock()
    
    monkeypatch.setattr("os.path.exists", mock_exists)
    monkeypatch.setattr("builtins.open", mock_open)
    
    return {
        'exists': mock_exists,
        'open': mock_open
    }