"""
Validation tests to ensure the testing infrastructure is working correctly.
"""

import pytest
import torch
from pathlib import Path


class TestSetupValidation:
    """Test suite to validate the testing infrastructure setup."""
    
    def test_basic_functionality(self):
        """Test basic pytest functionality."""
        assert 1 + 1 == 2
    
    def test_torch_import(self):
        """Test that PyTorch is properly installed and accessible."""
        tensor = torch.tensor([1, 2, 3])
        assert tensor.shape == (3,)
        assert tensor.dtype == torch.long
    
    def test_fixtures_available(self, temp_dir, mock_config, sample_image_tensor):
        """Test that common fixtures from conftest.py are available."""
        # Test temp_dir fixture
        assert temp_dir.exists()
        assert temp_dir.is_dir()
        
        # Test mock_config fixture
        assert isinstance(mock_config, dict)
        assert 'model_name' in mock_config
        assert 'num_classes' in mock_config
        
        # Test sample_image_tensor fixture
        assert isinstance(sample_image_tensor, torch.Tensor)
        assert sample_image_tensor.shape == (3, 224, 224)
    
    @pytest.mark.unit
    def test_unit_marker(self):
        """Test that custom markers are working."""
        assert True
    
    @pytest.mark.integration
    def test_integration_marker(self):
        """Test integration marker."""
        assert True
    
    @pytest.mark.slow
    def test_slow_marker(self):
        """Test slow marker."""
        import time
        time.sleep(0.001)  # Minimal delay for testing
        assert True
    
    def test_project_structure(self):
        """Test that project structure is as expected."""
        project_root = Path(__file__).parent.parent
        
        # Check key directories exist
        assert (project_root / "src_files").exists()
        assert (project_root / "tests").exists()
        assert (project_root / "tests" / "unit").exists()
        assert (project_root / "tests" / "integration").exists()
        
        # Check key files exist
        assert (project_root / "pyproject.toml").exists()
        assert (project_root / "tests" / "conftest.py").exists()
    
    def test_mock_functionality(self, mocker):
        """Test that pytest-mock is working correctly."""
        # Create a mock function
        mock_func = mocker.Mock(return_value=42)
        
        # Test the mock
        result = mock_func()
        assert result == 42
        mock_func.assert_called_once()
    
    def test_torch_device_selection(self, device):
        """Test device selection fixture."""
        assert device in ['cpu', 'cuda']
        tensor = torch.tensor([1.0]).to(device)
        assert tensor.device.type == device.split(':')[0]