from dataclasses import dataclass
from math import prod
from collections.abc import Callable
from typing import Final, ParamSpec, TypeVar, overload
from operator import add, mul, sub

alpha: Final[float] = 0.01

@dataclass(frozen=True)
class Tensor:
    data: tuple[float, ...]
    shape: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.data, tuple):
            raise TypeError(f"data must be a tuple, got {type(self.data).__name__}")
        if not isinstance(self.shape, tuple):
            raise TypeError(f"shape must be a tuple, got {type(self.shape).__name__}")
        for dim in self.shape:
            if dim < 0:
                raise ValueError(f"Dimensions must be non-negative, got {self.shape}")
        expected_size: int = prod(self.shape)  # prod(()) == 1 for rank-0 scalars
        if len(self.data) != expected_size:
            raise ValueError(
                f"Data length {len(self.data)} does not match shape {self.shape} (expected {expected_size})"
            )
    def __add__(self, other: object) -> "Tensor":
        if isinstance(other, (int, float)):
            other = scalar(float(other))
        if not isinstance(other, Tensor):
            return NotImplemented
        return t_add(self, other)

    def __radd__(self, other: object) -> "Tensor":
        return self.__add__(other)

    def __mul__(self, other: object) -> "Tensor":
        if isinstance(other, (int, float)):
            other = scalar(float(other))
        if not isinstance(other, Tensor):
            return NotImplemented
        return t_mul(self, other)
    
    def __rmul__(self, other: object) -> "Tensor":
        return self.__mul__(other)

    def __rsub__(self, other: object) -> "Tensor":
        return self.__sub__(other)

    def __sub__(self, other: object) -> "Tensor":
        if isinstance(other, (int, float)):
            other = scalar(float(other))
        if not isinstance(other, Tensor):
            return NotImplemented
        return t_sub(self, other)

    
def rank(t: Tensor) -> int:
    return len(t.shape)

def tlen(t: Tensor) -> int:
    # Outputs dimension for the outermost axis (0 for rank-0 scalars)
    if t.shape == ():
        return 0
    return t.shape[0]

def tsize(t: Tensor) -> int:
    return (len(t.data))

def tref(t: Tensor, i: int, debug: bool = False) -> Tensor:
    if t.shape == ():
        raise ValueError(f"Expected tensor of positive rank, got a scalar {t}")
    if not (0 <= i < t.shape[0]):
        raise IndexError(f"Index {i} out of bounds for shape {t.shape}")

    sub_shape: tuple[int, ...] = t.shape[1:]
    tstep: int = prod(sub_shape)
    start: int = tstep * i
    ti = Tensor(data=t.data[start : start + tstep], shape=sub_shape)
    if debug:
        print(f"tref(i={i}) slice=[{start}:{start + tstep}] -> {ti}")
    return ti

def scalar(value: float, debug: bool = False) -> Tensor:
    t = Tensor(data=(float(value),), shape=())
    if debug:
        print(f"Created scalar: {t}")
    return t

def tensor_1d(values: list[float], debug: bool = False) -> Tensor:
    t = Tensor(data=tuple(float(x) for x in values), shape=(len(values),))
    if debug:
        print(f"Created 1D tensor: {t}")
    return t

def make_t_binary(binary_op: Callable[[float, float], float]) -> Callable[..., Tensor]:
    def t_binary(*tensors: Tensor) -> Tensor:
        if len(tensors) == 0:
            raise ValueError("t_add requires at least one Tensor")

        if (len(tensors)==1):
            return tensors[0]

    #At this point there are at least 2 inputs

        Same_Shape: bool = True
        for k in range(1,len(tensors)):
            if (tensors[0].shape!=tensors[k].shape):
                Same_Shape = False
                if (len(tensors)>2):
                    raise ValueError(f"The shape at index {k} does not coincide with shape of the first tensor {tensors[0].shape}")
                break

    #At this point we have a value for Same_Shape and if it is false, then there are 2 inputs

        if (Same_Shape):
            op_data = []
            for i in range(tsize(tensors[0])):
                tensor_element: float = tensors[0].data[i]
                for k in range(1,len(tensors)):
                    tensor_element = binary_op(tensor_element, tensors[k].data[i])
                op_data.append(tensor_element)
            return Tensor(tuple(op_data), tensors[0].shape)

    #At this point there are exactly 2 inputs and they have different shape

        if rank(tensors[0]) <= rank(tensors[1]): short = 0
        if rank(tensors[0]) > rank(tensors[1]): short = 1
        long = 1 - short
        short_rank = rank(tensors[short])
        long_rank = rank(tensors[long])

        if (tensors[long].shape[long_rank-short_rank:]==tensors[short].shape):
            op_data = []
            short_size = tsize(tensors[short])
            for i in range(tsize(tensors[long])):
                op_data.append(binary_op(tensors[long].data[i], tensors[short].data[i % short_size]))
            return Tensor(tuple(op_data), tensors[long].shape)
        else: raise ValueError(f"Cannot handle shapes {tensors[0].shape} and {tensors[1].shape} in t_add")
    return t_binary

FunctionParameters = ParamSpec("FunctionParameters")
OutputType = TypeVar("OutputType", float, Tensor)

@overload
def make_t_unary(op: Callable[[float], OutputType]) -> Callable[[Tensor], Tensor]: ...

@overload
def make_t_unary(
    op: Callable[[float], Callable[FunctionParameters, OutputType]],
) -> Callable[[Tensor], Callable[FunctionParameters, Tensor]]: ...

def make_t_unary(op):
    def t_unary(t: Tensor):
        if len(t.data) == 0:
            raise ValueError("Cannot extend over an empty tensor")

        results = tuple(op(element) for element in t.data)
        first = results[0]

        # Case 1: op(element) returned a function (e.g., line(x) -> y_coordinate)
        if callable(first):
            def t_inner(*args: FunctionParameters.args, **kwargs: FunctionParameters.kwargs) -> Tensor:
                evals = tuple(fn(*args, **kwargs) for fn in results)
                return Tensor(evals, t.shape)
            return t_inner

        # Case 2: op(element) returned a float (or Tensor)
        return Tensor(results, t.shape)
    return t_unary

t_mul = make_t_binary(mul)
t_add = make_t_binary(add)
t_sub = make_t_binary(sub)
sqr = make_t_unary(lambda x: x*x)

def line(x):
    def y_coordinate(theta: list[float], debug: bool = False):
        y = theta[0] * x + theta[1]
        return y
    return y_coordinate

def sum(t: Tensor) -> Tensor:
    if (t.shape==()):
        raise ValueError(f"Cannot sum scalar {t}")
    return t_add(*(tref(t,i) for i in range(t.shape[0])))

line_xs = tensor_1d([2, 1, 4, 3])
line_ys = tensor_1d([1.8, 1.2, 4.2, 3.3])

print(sum(sqr(t_sub(line_ys, line(line_xs)([0,0])))))

print(line(line_xs)([0.0099,0]))

def l2_loss (target: Callable) -> Callable:
    return lambda xs, ys: lambda theta: sum(sqr(t_sub(ys, target(xs)(theta))))

print(l2_loss(line)(line_xs, line_ys)([0.0099,0]))



#def loss ()
