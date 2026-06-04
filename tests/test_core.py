"""Unit tests for the ORKA public package."""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from orka import FeatureExtractor, find_optimal_depth, suggest_depths_for_task
from orka.core.extractor import get_available_layers, map_depth_to_layer


class SimpleModel(nn.Module):
    """Simple CNN used for basic probing tests."""

    def __init__(self):
        super().__init__()
        self.layer1 = nn.Conv2d(3, 16, 3, padding=1)
        self.layer2 = nn.Conv2d(16, 32, 3, padding=1)
        self.layer3 = nn.Conv2d(32, 64, 3, padding=1)
        self.layer4 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(128, 10)

    def forward(self, x):
        x = torch.relu(self.layer1(x))
        x = torch.relu(self.layer2(x))
        x = torch.relu(self.layer3(x))
        x = torch.relu(self.layer4(x))
        x = self.pool(x).flatten(1)
        return self.fc(x)


class StageModel(nn.Module):
    """Model with indexed stages to test dotted numeric paths."""

    def __init__(self):
        super().__init__()
        self.stages = nn.ModuleList(
            [
                nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU()),
                nn.Sequential(nn.Conv2d(8, 16, 3, padding=1), nn.ReLU()),
                nn.Sequential(nn.Conv2d(16, 32, 3, padding=1), nn.ReLU()),
            ]
        )
        self.head = nn.Conv2d(32, 4, 1)

    def forward(self, x):
        for stage in self.stages:
            x = stage(x)
        return self.head(x)


@pytest.fixture
def simple_model():
    return SimpleModel()


@pytest.fixture
def dummy_data():
    images = torch.randn(96, 3, 32, 32)
    labels = torch.randint(0, 10, (96,))
    return DataLoader(TensorDataset(images, labels), batch_size=16, shuffle=False)


def test_feature_extractor_default_pooling(simple_model, dummy_data):
    extractor = FeatureExtractor(simple_model, "layer2")
    images, _labels = next(iter(dummy_data))
    features = extractor(images)
    assert features.dim() == 2
    assert features.shape[0] == images.shape[0]
    assert features.shape[1] == 32


def test_feature_extractor_raw_activations(simple_model, dummy_data):
    extractor = FeatureExtractor(simple_model, "layer2", pooling=None)
    images, _labels = next(iter(dummy_data))
    features = extractor(images)
    assert features.dim() == 4
    assert features.shape[1] == 32


def test_feature_extractor_numeric_module_path():
    model = StageModel()
    extractor = FeatureExtractor(model, "stages.1")
    images = torch.randn(4, 3, 32, 32)
    features = extractor(images)
    assert features.dim() == 2
    assert features.shape[1] == 16


def test_suggest_depths_for_supported_tasks():
    assert 50 in suggest_depths_for_task("classification")
    assert 27 in suggest_depths_for_task("pose")
    assert len(suggest_depths_for_task("detection")) > 0


def test_suggest_depths_invalid_task():
    with pytest.raises(ValueError):
        suggest_depths_for_task("invalid_task")


def test_find_optimal_depth_basic(simple_model, dummy_data):
    result = find_optimal_depth(
        model=simple_model,
        val_loader=dummy_data,
        task_type="classification",
        depths=[1, 2],
        device="cpu",
        num_epochs=2,
        verbose=False,
    )

    assert result.best_depth in [1, 2]
    assert result.best_layer is not None
    assert len(result.all_scores) == 2
    assert result.search_time >= 0


def test_find_optimal_depth_with_batch_limit(simple_model, dummy_data):
    result = find_optimal_depth(
        model=simple_model,
        val_loader=dummy_data,
        task_type="classification",
        depths=[1, 2],
        device="cpu",
        num_epochs=1,
        max_val_batches=2,
        verbose=False,
    )
    assert result.best_depth in [1, 2]


def test_find_optimal_depth_rejects_invalid_task(simple_model, dummy_data):
    with pytest.raises(ValueError):
        find_optimal_depth(
            model=simple_model,
            val_loader=dummy_data,
            task_type="invalid_task",
            device="cpu",
        )


def test_find_optimal_depth_rejects_empty_depths(simple_model, dummy_data):
    with pytest.raises(ValueError):
        find_optimal_depth(
            model=simple_model,
            val_loader=dummy_data,
            task_type="classification",
            depths=[],
            device="cpu",
        )


def test_find_optimal_depth_rejects_bad_batch_limit(simple_model, dummy_data):
    with pytest.raises(ValueError):
        find_optimal_depth(
            model=simple_model,
            val_loader=dummy_data,
            task_type="classification",
            depths=[1],
            device="cpu",
            max_val_batches=0,
        )


def test_map_depth_to_layer_resnet_like(simple_model):
    assert map_depth_to_layer(simple_model, 10) == "layer1"
    assert map_depth_to_layer(simple_model, 50) == "layer4"


def test_map_depth_to_layer_stage_model():
    model = StageModel()
    assert map_depth_to_layer(model, 10) == "stages.0"
    assert map_depth_to_layer(model, 50) == "stages.2"


def test_get_available_layers(simple_model):
    layers = get_available_layers(simple_model)
    assert layers == ["layer1", "layer2", "layer3", "layer4"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_find_optimal_depth_cuda(simple_model, dummy_data):
    result = find_optimal_depth(
        model=simple_model.cuda(),
        val_loader=dummy_data,
        task_type="classification",
        depths=[1, 2],
        device="cuda",
        num_epochs=1,
        verbose=False,
    )
    assert result.best_depth in [1, 2]
