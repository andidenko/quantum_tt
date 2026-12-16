import pytest

from solution import ALGORITHMS

CASES = {
    "example_1": ([[0, 1, 0], [0, 0, 0], [0, 1, 1]], 2),
    "example_2": ([[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], 3),
    "example_3": ([[0, 0, 0, 1], [0, 0, 1, 1], [0, 1, 0, 1]], 2),
    "empty_grid": ([], 0),
    "single_water": ([[0]], 0),
    "single_land": ([[1]], 1),
    "all_water": ([[0] * 4 for _ in range(3)], 0),
    "all_land": ([[1] * 4 for _ in range(3)], 1),
    "single_row": ([[1, 0, 1, 1, 0, 1]], 3),
    "single_column": ([[1], [0], [1], [1], [0], [1]], 3),
    "checkerboard": ([[(r + c) % 2 for c in range(4)] for r in range(4)], 8),
    "diagonal_not_connected": ([[1, 0], [0, 1]], 2),
    "ring_with_lake": ([[1, 1, 1], [1, 0, 1], [1, 1, 1]], 1),
    "island_inside_lake": ([[1, 1, 1], [1, 0, 1], [1, 1, 1]], 1),
    "nested_islands": (
        [[1, 1, 1, 1, 1], [1, 0, 0, 0, 1], [1, 0, 1, 0, 1], [1, 0, 0, 0, 1], [1, 1, 1, 1, 1]],
        2,
    ),
    "u_shape_merge": ([[1, 0, 1], [1, 0, 1], [1, 1, 1]], 1),
    "late_merge": ([[1, 0, 1, 0, 1], [1, 1, 1, 1, 1]], 1),
    "spiral": (
        [[1, 1, 1, 1, 1], [0, 0, 0, 0, 1], [1, 1, 1, 0, 1], [1, 0, 0, 0, 1], [1, 1, 1, 1, 1]],
        1,
    ),
    "stripes": ([[1, 1, 1], [0, 0, 0], [1, 1, 1], [0, 0, 0], [1, 1, 1]], 3),
}


@pytest.fixture(params=ALGORITHMS.values(), ids=ALGORITHMS.keys())
def algorithm(request):
    return request.param


@pytest.mark.parametrize("grid, expected", CASES.values(), ids=CASES.keys())
def test_cases(algorithm, grid, expected):
    assert algorithm(grid) == expected


def test_input_not_modified(algorithm):
    grid = [[0, 1, 0], [1, 1, 0], [0, 0, 1]]
    snapshot = [row[:] for row in grid]
    algorithm(grid)
    assert grid == snapshot


def test_large_snake_deep_recursion(algorithm):
    n = 300
    grid = [[1] * n if r % 2 == 0 else [1 if c == (n - 1 if r % 4 == 1 else 0) else 0 for c in range(n)] for r in range(n)]
    assert algorithm(grid) == 1


def test_algorithms_agree_on_random_grids():
    import random

    rng = random.Random(0)
    for _ in range(50):
        rows, cols = rng.randint(1, 15), rng.randint(1, 15)
        grid = [[int(rng.random() < 0.5) for _ in range(cols)] for _ in range(rows)]
        results = {name: func(grid) for name, func in ALGORITHMS.items()}
        assert len(set(results.values())) == 1, results
