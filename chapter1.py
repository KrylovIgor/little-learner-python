from collections.abc import Callable


def line(x: float) -> Callable[[list[float], bool], float]:
    def y_coordinate(theta: list[float], debug: bool = False) -> float:
        y: float = theta[0] * x + theta[1]
        if debug:
            print(f"x={x} theta_0={theta[0]} theta_1={theta[1]} -> y={y}")
        return y

    return y_coordinate

x = 5
test_line = line(x)
print(test_line([2,1],True))

line_xs: list[float] = [2.0, 1.0, 4.0, 3.0]
line_ys: list[float] = [1.8, 1.2, 4.2, 3.3]