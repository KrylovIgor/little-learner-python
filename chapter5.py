import torch
from collections.abc import Callable

line_xs = torch.tensor([2.0, 1.0, 4.0, 3.0])
line_ys = torch.tensor([1.8, 1.2, 4.2, 3.3])

def line(x: torch.Tensor) -> Callable[[list[torch.Tensor]], torch.Tensor]:
    def y_coordinate(theta: list[torch.Tensor]) -> torch.Tensor:
        y = theta[0] * x + theta[1]
        return y
    return y_coordinate

theta = [torch.tensor(0.0, requires_grad=True), torch.tensor(0.0, requires_grad=True)]

print(line(line_xs)(theta))

def l2_loss (target: Callable[[torch.Tensor], Callable[[list[torch.Tensor]], torch.Tensor]]) -> Callable[[torch.Tensor, torch.Tensor],torch.Tensor]:
    return lambda xs, ys: lambda theta: torch.sum(torch.square(ys - target(xs)(theta)))

loss = l2_loss(line)(line_xs, line_ys)(theta)
print (loss)

grads = torch.autograd.grad(loss, theta)
print (grads)

def gradient_descent (target: Callable[[list[torch.Tensor]], torch.Tensor], alpha: float, revs: int, theta: list[float], debug: bool = False) -> list[float]:
    big_theta = [p.detach().clone().requires_grad_(True) for p in theta]
    for i in range(revs):
        loss = target(big_theta)
        grads = torch.autograd.grad(loss, big_theta)
        with torch.no_grad():
            for j in range(len(big_theta)):
                big_theta[j] -= grads[j] * alpha
        if debug:
            print(big_theta)
    return big_theta

loss_function = l2_loss(line)(line_xs, line_ys)
print("Gradient Descent for a line:")
print (gradient_descent(loss_function, 0.01, 1000, theta))

quad_xs = torch.Tensor([-1.0, 0, 1.0, 2.0, 3.0])
quad_ys = torch.Tensor([2.55, 2.1, 4.35, 10.2, 18.25])

def quad (x: torch.Tensor) -> Callable[[list[torch.Tensor]], torch.Tensor]:
    def y_coordinate(theta: list[torch.Tensor]) -> torch.Tensor:
        y = theta[0] * x * x + theta[1] * x + theta[2]
        return y
    return y_coordinate

theta = [torch.tensor(0.0, requires_grad=True), ] * 3

quad_loss_function = l2_loss(quad)(quad_xs, quad_ys)
print("Gradient Descent for a quadratic function:")
print(gradient_descent(quad_loss_function, 0.001, 1000, theta))

def plane (x: torch.Tensor) -> Callable[[list[torch.Tensor]], torch.Tensor]:
    def y_coordinate(theta: list[torch.Tensor]) -> torch.Tensor:
        y = x @ theta[0] + theta[1]
        return y
    return y_coordinate

plane_xs = torch.Tensor([[1.0, 2.05],
                         [1.0, 3.0],
                         [2.0, 2.0],
                         [2.0, 3.91],
                         [3.0, 6.13],
                         [4.0, 8.09]])
plane_ys = torch.Tensor([13.99, 15.99, 18.0, 22.4, 30.2, 37.94])

theta = [torch.tensor([0.0, 0.0], requires_grad=True), torch.tensor(0.0, requires_grad=True)]
theta_test1 = [torch.tensor([1.0, 1.0], requires_grad=True), torch.tensor(2.0, requires_grad=True)]
theta_test2 = [torch.tensor([1.0, 0.0], requires_grad=True), torch.tensor(0.0, requires_grad=True)]
theta_test3 = [torch.tensor([0.0, 1.0], requires_grad=True), torch.tensor(5.0, requires_grad=True)]

print (plane(plane_xs)(theta_test1))
print (plane(plane_xs)(theta_test2))
print (plane(plane_xs)(theta_test3))

plane_loss_function = l2_loss(plane)(plane_xs, plane_ys)
print("Gradient Descent for a plane:")
print(gradient_descent(plane_loss_function, 0.001, 1000, theta))