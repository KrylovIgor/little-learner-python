from collections.abc import Callable
from dataclasses import dataclass
from math import prod

@dataclass(frozen=True)
class Tensor1:
    data: tuple[float, ...]
    size: int

    def __post_init__(self) -> None:
        if self.size < 0:
            raise ValueError(f"Dimensions must be non-negative, got ({self.size})")
        if len(self.data) != self.size:
            raise ValueError(f"Data length {len(self.data)} does not match ({self.size})")

def make_tensor1(values: list[float], debug: bool = False) -> Tensor1:
    size = len(values)
    t = Tensor1(data = tuple(values), size = size)
    if debug:
        print(f"Created Tensor1: {t}")
    return t
            
def get_tensor1(t: Tensor1, position: int) -> float:
    if not (0 <= position < t.size):
        raise IndexError(f"Index ({position}) out of bounds for ({t.size})")
    return t.data[position]


from dataclasses import dataclass


@dataclass(frozen=True)
class Tensor2:
    data: tuple[float, ...]
    rows: int
    cols: int

    def __post_init__(self) -> None:
        if self.rows < 0 or self.cols < 0:
            raise ValueError(f"Dimensions must be non-negative, got ({self.rows}, {self.cols})")
        expected_size: int = self.rows * self.cols
        if len(self.data) != expected_size:
            raise ValueError(
                f"Data length {len(self.data)} does not match shape ({self.rows}, {self.cols})"
            )


def make_tensor2(grid: list[list[float]], debug: bool = False) -> Tensor2:
    rows: int = len(grid)
    cols: int = len(grid[0]) if rows > 0 else 0
    flat: list[float] = []

    for r in range(rows):
        if len(grid[r]) != cols:
            raise ValueError(f"Ragged row at index {r}: expected {cols}, got {len(grid[r])}")
        for c in range(cols):
            flat.append(grid[r][c])

    t = Tensor2(data=tuple(flat), rows=rows, cols=cols)
    if debug:
        print(f"Created Tensor2: {t}")
    return t


def get_tensor2(t: Tensor2, row: int, col: int) -> float:
    if not (0 <= row < t.rows and 0 <= col < t.cols):
        raise IndexError(f"Index ({row}, {col}) out of bounds for ({t.rows}, {t.cols})")
    return t.data[row * t.cols + col]




@dataclass(frozen=True)
class Tensor:
    data: tuple[float, ...]
    shape: tuple[int, ...]
    def __post_init__(self) -> None:
        # Enforce the invariant at construction time: buffer length == product of dimensions
        expected_size: int = prod(self.shape) if self.shape else 1
        if len(self.data) != expected_size:
            raise ValueError(
                f"Data length {len(self.data)} does not match shape {self.shape} (expected {expected_size})"
            )

def tensor_from_2d(rows: list[list[float]], debug: bool = False) -> Tensor:
    num_rows: int = len(rows)
    num_cols: int = len(rows[0]) if num_rows > 0 else 0
    flat: list[float] = []
    for r in range(num_rows):
        if len(rows[r]) != num_cols:
            raise ValueError(f"Ragged row at index {r}: expected {num_cols}, got {len(rows[r])}")
        for c in range(num_cols):
            flat.append(rows[r][c])
    t = Tensor(data=tuple(flat), shape=(num_rows, num_cols))
    if debug:
        print(f"Created Tensor: {t}")
    return t


def get_2d(t: Tensor, row: int, col: int) -> float:
    if len(t.shape) != 2:
        raise ValueError(f"Expected rank-2 tensor, got shape {t.shape}")
    num_rows, num_cols = t.shape
    if not (0 <= row < num_rows and 0 <= col < num_cols):
        raise IndexError(f"Index ({row}, {col}) out of bounds for shape {t.shape}")
    # Classic C row-major offset: row * num_cols + col
    return t.data[row * num_cols + col]

def rank (t: Tensor) -> int:
    return len(t.shape)

def ttotalsize(t: Tensor) -> int:
    return (prod(t.shape))

def tlen(t: Tensor) -> int: #outputs dimension for the most outwards structure
    if t.shape == (): 
        return 0
    else:
        return t.shape[0]

def tref(t: Tensor, i: int) -> Tensor:
    if t.shape == ():
        raise ValueError(f"Expected tensor of positive rank, got a scalar {t}")
    if not (0<= i < t.shape[0]):
        raise IndexError(f"Index {i} out of bounds for shape {t.shape}")
    tstep = prod(t.shape[1:])
    tstart = tstep*i
    ti = Tensor(t.data[tstart:tstart + tstep], t.shape[1:])
    return ti


test0 = Tensor(data = (5,), shape = (1,))
print(test0)
test2 = Tensor(data = (1, 2, 3, 4), shape = (2,2))
print(test2)
testnumber = get_2d(test2, 1, 1)
print(testnumber)
print(rank(test0))
print(rank(test2))

test1 = Tensor(data = (5.0,), shape = ())
print(test1)
print(rank(test1))


print(tlen(test0))
print(tlen(test1))
print(tlen(test2))

print(tref(test0, 0))
print(tref(test2, 0))
print(tref(test1, 0))