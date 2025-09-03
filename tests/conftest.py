"""
Shared pytest fixtures and configuration.
"""

import tempfile
import shutil
from pathlib import Path
from typing import Any, Dict, Generator
import pytest
import torch


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for test files."""
    temp_path = Path(tempfile.mkdtemp())
    try:
        yield temp_path
    finally:
        shutil.rmtree(temp_path)


@pytest.fixture
def sample_image_tensor() -> torch.Tensor:
    """Create a sample image tensor for testing."""
    return torch.randn(3, 224, 224)


@pytest.fixture
def sample_batch_tensor() -> torch.Tensor:
    """Create a sample batch tensor for testing."""
    return torch.randn(4, 3, 224, 224)


@pytest.fixture
def mock_config() -> Dict[str, Any]:
    """Mock configuration dictionary for testing."""
    return {
        'model_name': 'test_model',
        'num_classes': 10,
        'image_size': 224,
        'batch_size': 4,
        'learning_rate': 0.001,
        'epochs': 10,
        'device': 'cpu',
    }


@pytest.fixture
def sample_labels() -> torch.Tensor:
    """Create sample labels for testing."""
    return torch.randint(0, 10, (4,))


@pytest.fixture
def mock_dataset_path(temp_dir: Path) -> Path:
    """Create a mock dataset directory structure."""
    dataset_path = temp_dir / "dataset"
    dataset_path.mkdir(parents=True)
    
    # Create some mock subdirectories
    (dataset_path / "train").mkdir()
    (dataset_path / "val").mkdir()
    (dataset_path / "test").mkdir()
    
    return dataset_path


@pytest.fixture
def mock_model_weights(temp_dir: Path) -> Path:
    """Create a mock model weights file."""
    weights_path = temp_dir / "model_weights.pth"
    torch.save({'state_dict': {'layer.weight': torch.randn(10, 5)}}, weights_path)
    return weights_path


@pytest.fixture(autouse=True)
def set_random_seed():
    """Set random seeds for reproducible tests."""
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.manual_seed_all(42)


@pytest.fixture
def device() -> str:
    """Get the appropriate device for testing."""
    return 'cuda' if torch.cuda.is_available() else 'cpu'


@pytest.fixture
def mock_class_names() -> list:
    """Mock class names for testing."""
    return [f"class_{i}" for i in range(10)]


@pytest.fixture(scope="session")
def test_data_dir() -> Path:
    """Path to test data directory."""
    return Path(__file__).parent / "data"


@pytest.fixture
def mock_json_config(temp_dir: Path) -> Path:
    """Create a mock JSON configuration file."""
    import json
    
    config = {
        "model": {
            "architecture": "caformer",
            "num_classes": 100,
            "input_size": 224
        },
        "training": {
            "batch_size": 32,
            "epochs": 50,
            "lr": 0.001
        }
    }
    
    config_path = temp_dir / "config.json"
    with open(config_path, 'w') as f:
        json.dump(config, f)
    
    return config_path