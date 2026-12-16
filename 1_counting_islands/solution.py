import sys
import threading
from collections import deque

Grid = list[list[int]]


def count_islands_recursive_dfs(grid: Grid) -> int:
    rows, cols = len(grid), len(grid[0]) if grid else 0
    visited = [bytearray(cols) for _ in range(rows)]

    def visit(r, c):
        visited[r][c] = 1
        if r > 0 and grid[r - 1][c] and not visited[r - 1][c]:
            visit(r - 1, c)
        if r + 1 < rows and grid[r + 1][c] and not visited[r + 1][c]:
            visit(r + 1, c)
        if c > 0 and grid[r][c - 1] and not visited[r][c - 1]:
            visit(r, c - 1)
        if c + 1 < cols and grid[r][c + 1] and not visited[r][c + 1]:
            visit(r, c + 1)

    def run():
        for r in range(rows):
            for c in range(cols):
                if grid[r][c] and not visited[r][c]:
                    result[0] += 1
                    visit(r, c)

    result = [0]
    old_limit = sys.getrecursionlimit()
    old_stack = threading.stack_size()
    sys.setrecursionlimit(rows * cols + 1000)
    threading.stack_size(200 * 1024 * 1024)
    try:
        worker = threading.Thread(target=run)
        worker.start()
        worker.join()
    finally:
        sys.setrecursionlimit(old_limit)
        threading.stack_size(old_stack)
    return result[0]


def count_islands_iterative_dfs(grid: Grid) -> int:
    rows, cols = len(grid), len(grid[0]) if grid else 0
    visited = [bytearray(cols) for _ in range(rows)]
    count = 0
    for r0 in range(rows):
        for c0 in range(cols):
            if not grid[r0][c0] or visited[r0][c0]:
                continue
            count += 1
            visited[r0][c0] = 1
            stack = [(r0, c0)]
            while stack:
                r, c = stack.pop()
                for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] and not visited[nr][nc]:
                        visited[nr][nc] = 1
                        stack.append((nr, nc))
    return count


def count_islands_bfs(grid: Grid) -> int:
    rows, cols = len(grid), len(grid[0]) if grid else 0
    visited = [bytearray(cols) for _ in range(rows)]
    count = 0
    for r0 in range(rows):
        for c0 in range(cols):
            if not grid[r0][c0] or visited[r0][c0]:
                continue
            count += 1
            visited[r0][c0] = 1
            queue = deque([(r0, c0)])
            while queue:
                r, c = queue.popleft()
                for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] and not visited[nr][nc]:
                        visited[nr][nc] = 1
                        queue.append((nr, nc))
    return count


def _find(parent: list[int], x: int) -> int:
    root = x
    while parent[root] != root:
        root = parent[root]
    while parent[x] != root:
        parent[x], x = root, parent[x]
    return root


def count_islands_union_find(grid: Grid) -> int:
    rows, cols = len(grid), len(grid[0]) if grid else 0
    parent = list(range(rows * cols))
    size = [1] * (rows * cols)
    count = 0
    for r in range(rows):
        for c in range(cols):
            if not grid[r][c]:
                continue
            count += 1
            idx = r * cols + c
            for nr, nc in ((r - 1, c), (r, c - 1)):
                if nr < 0 or nc < 0 or not grid[nr][nc]:
                    continue
                a, b = _find(parent, idx), _find(parent, nr * cols + nc)
                if a == b:
                    continue
                if size[a] < size[b]:
                    a, b = b, a
                parent[b] = a
                size[a] += size[b]
                count -= 1
    return count


def count_islands_ccl(grid: Grid) -> int:
    rows, cols = len(grid), len(grid[0]) if grid else 0
    labels = [[0] * cols for _ in range(rows)]
    parent = [0]
    for r in range(rows):
        for c in range(cols):
            if not grid[r][c]:
                continue
            up = labels[r - 1][c] if r else 0
            left = labels[r][c - 1] if c else 0
            if not up and not left:
                labels[r][c] = len(parent)
                parent.append(len(parent))
            elif up and left:
                a, b = _find(parent, up), _find(parent, left)
                labels[r][c] = min(a, b)
                parent[max(a, b)] = min(a, b)
            else:
                labels[r][c] = up or left
    return sum(1 for label in range(1, len(parent)) if parent[label] == label)


ALGORITHMS = {
    "recursive_dfs": count_islands_recursive_dfs,
    "iterative_dfs": count_islands_iterative_dfs,
    "bfs": count_islands_bfs,
    "union_find": count_islands_union_find,
    "ccl": count_islands_ccl,
}


def main() -> None:
    """Read "M N" and an M x N matrix from stdin, print the number of islands."""
    tokens = sys.stdin.read().split()
    rows, cols = int(tokens[0]), int(tokens[1])
    values = [int(t) for t in tokens[2:2 + rows * cols]]
    if len(values) != rows * cols:
        raise SystemExit(f"Expected {rows * cols} matrix values, got {len(values)}")
    grid = [values[r * cols:(r + 1) * cols] for r in range(rows)]
    print(count_islands_ccl(grid))


if __name__ == "__main__":
    main()
