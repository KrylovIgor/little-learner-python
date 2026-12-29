import torch
from collections.abc import Callable

alpha = 0.01

a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0, 6.0])

print (a + b)
print (a * b)
print (2*a)
print (a+3)

m = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])  # shape (2, 3)

# Tensor + Python scalar (both orders work)
plus_2 = m + 2.0
plus_2_left = 2.0 + m

# Tensor + 0D scalar tensor
s = torch.tensor(2.0)               # shape ()
print(m * s)                      # shape (2, 3)

t = torch.tensor([-3.0, 0.0, 4.0, 9.0])

sq = torch.square(t)   # tensor([ 9.,  0., 16., 81.])
neg = torch.neg(t)     # tensor([ 3., -0., -4., -9.])
rt = torch.sqrt(t)     # tensor([nan, 0., 2., 3.]) for real float tensor
ab = torch.abs(t)      # tensor([ 3.,  0.,  4.,  9.])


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

def gradient_descent (target: Callable[[list[torch.Tensor]], torch.Tensor], revs: int, theta: list[float], debug: bool = False) -> list[float]:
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
print (gradient_descent(loss_function, 1000, theta))