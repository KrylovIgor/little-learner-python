import torch
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

@dataclass
class velocity_iterator:
    theta: list[torch.Tensor]
    _velocities: list[torch.Tensor] = field(init=False)
    mu: float = 0.0
    #alpha: float = 0.01

    def __post_init__(self) -> None:
        if not isinstance(self.theta, list):
            raise TypeError(f"theta must be a list, got {type(self.theta).__name__}")
        #if not isinstance(self.alpha, (float)):
        #    raise TypeError(f"learning coefficient alpha must be float, got {type(self.alpha).__name__}")
        if not isinstance(self.mu, (int, float)):
            raise TypeError(f"velocity mu must be float, got {type(self.mu).__name__}")
        if (self.mu < 0) or (self.mu > 1):
            raise ValueError(f"velocity mu must be between 0 and 1, got {self.mu}")
        for i in range(len(self.theta)):
            if not isinstance(self.theta[i], torch.Tensor):
                raise TypeError(f"every member of theta must be a tensor, at theta[{i}] is {type(self.theta[i]).__name__}")
        self.theta = [p.detach().clone().requires_grad_(True) for p in self.theta]
        self._velocities = [torch.zeros_like(p) for p in self.theta]

    def step(self, alpha: float, grads: tuple[torch.Tensor, ...]) -> None:
        length = len(self.theta)
        if length != len(grads):
            raise ValueError(f"the lengths of grads and theta must coincide: {len(grads)} != {length}")
        with torch.no_grad():
            for i in range(length):
                if grads[i].shape != self.theta[i].shape:
                    raise ValueError(f"the shapes of grads and theta must coincide. At index {i} got: {grads[i].shape} != {self.theta[i].shape}")
                self._velocities[i] *= self.mu
                self._velocities[i] -= alpha * grads[i]
                self.theta[i] += self._velocities[i]


def l2_loss (target: Callable[[torch.Tensor], Callable[[list[torch.Tensor]], torch.Tensor]]) -> Callable[[torch.Tensor, torch.Tensor],torch.Tensor]:
    return lambda xs, ys: lambda theta: torch.sum(torch.square(ys - target(xs)(theta)))

def gradient_descent (obj: Callable[[list[torch.Tensor]], torch.Tensor], alpha: float, revs: int, big_theta: velocity_iterator, debug: bool = False) -> list[torch.Tensor]:
    for i in range(revs):
        loss = obj(big_theta.theta)
        grads = torch.autograd.grad(loss, big_theta.theta)
        if debug:
            print(big_theta)
        big_theta.step(alpha, grads)
    final_theta = big_theta.theta
    return final_theta

def plane (x: torch.Tensor) -> Callable[[list[torch.Tensor]], torch.Tensor]:
    def y_coordinate(theta: list[torch.Tensor]) -> torch.Tensor:
        y = x @ theta[0] + theta[1]
        return y
    return y_coordinate

plane_xs = torch.tensor([[1.0, 2.05],
                         [1.0, 3.0],
                         [2.0, 2.0],
                         [2.0, 3.91],
                         [3.0, 6.13],
                         [4.0, 8.09]])
plane_ys = torch.tensor([13.99, 15.99, 18.0, 22.4, 30.2, 37.94])

theta = [torch.tensor([0.0, 0.0], requires_grad=True), torch.tensor(0.0, requires_grad=True)]

batch_size = 3
batch_indices = torch.randperm(len(plane_ys))[:batch_size]
print(plane_ys[batch_indices])

def sampling_obj (expectant: Callable[[torch.Tensor, torch.Tensor], Callable[[list[torch.Tensor]],torch.Tensor]], xs: torch.Tensor, ys: torch.Tensor) -> Callable[[list[torch.Tensor]],torch.Tensor]:
    if (len(xs) != len(ys)):
        raise ValueError(f"Length of {xs} and {ys} must coincide for sampling to succeed!")
    n = len(ys)
    if not (1 <= batch_size <= n):
        raise ValueError(f"batch_size ({batch_size}) must be between 1 and {n}")
    
    def sample_and_apply (theta: list[torch.Tensor]) -> torch.Tensor:
        batch_indices = torch.randperm(n)[:batch_size]
        return expectant(xs[batch_indices], ys[batch_indices])(theta)
    return sample_and_apply

big_theta = velocity_iterator(theta = theta, mu = 0.9)
sampled_plane_loss = sampling_obj(l2_loss(plane), plane_xs, plane_ys)

print("stochastic velocity gradient descent on a plane:")
print(gradient_descent(sampled_plane_loss, 0.001, 10000, big_theta))


