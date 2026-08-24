import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cervical_benchmark.engine import train_one_epoch


class CountingSgd(torch.optim.SGD):
    def __init__(self, parameters) -> None:
        super().__init__(parameters, lr=0.01)
        self.step_count = 0

    def step(self, closure=None):
        self.step_count += 1
        return super().step(closure)


def test_gradient_accumulation_reduces_optimizer_updates() -> None:
    model = nn.Linear(2, 2)
    loader = DataLoader(
        TensorDataset(torch.randn(5, 2), torch.tensor([0, 1, 0, 1, 0])),
        batch_size=1,
    )
    optimizer = CountingSgd(model.parameters())
    train_one_epoch(
        model,
        loader,
        nn.CrossEntropyLoss(),
        optimizer,
        torch.device("cpu"),
        amp_dtype=None,
        scaler=None,
        grad_clip=0.0,
        gradient_accumulation_steps=2,
    )
    assert optimizer.step_count == 3
