"""Álgebra linear básica, implementada do zero.

Convenções:
- matrizes são listas de listas (linhas);
- vetores são listas simples;
- erros de dimensão levantam ``ValueError``.
"""

from __future__ import annotations

Matrix = list[list[float]]
Vector = list[float]

_EPS = 1e-12


def _as_matrix(a: Matrix) -> Matrix:
    """Copia ``a`` validando que é retangular e não vazia."""
    if not isinstance(a, list) or not a or not all(isinstance(row, list) for row in a):
        raise ValueError("esperava uma matriz não vazia (lista de listas)")
    n_cols = len(a[0])
    if n_cols == 0 or any(len(row) != n_cols for row in a):
        raise ValueError("matriz deve ser retangular e ter ao menos uma coluna")
    return [list(row) for row in a]


def transpose(a: Matrix) -> Matrix:
    """Retorna a transposta de ``a`` (n×m a partir de m×n)."""
    m = _as_matrix(a)
    return [[m[i][j] for i in range(len(m))] for j in range(len(m[0]))]


def matmul(a: Matrix, b: Matrix) -> Matrix:
    """Multiplica as matrizes ``a`` (m×n) e ``b`` (n×p), devolvendo m×p."""
    m, bt = _as_matrix(a), _as_matrix(b)
    if len(m[0]) != len(bt):
        raise ValueError(
            f"dimensões incompatíveis: {len(m)}x{len(m[0])} @ {len(bt)}x{len(bt[0])}"
        )
    b_cols = transpose(bt)
    return [[sum(x * y for x, y in zip(row, col)) for col in b_cols] for row in m]


def _lu(a: Matrix) -> tuple[Matrix, list[int]]:
    """Decomposição LU com pivoteamento parcial.

    Devolve ``(lu, piv)``: ``lu`` guarda L (diagonal unitária) e U juntos,
    e ``piv`` registra a ordem das linhas após as trocas.
    """
    n = len(a)
    lu = [row[:] for row in a]
    piv = list(range(n))

    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(lu[i][k]))
        if abs(lu[p][k]) < _EPS:
            raise ValueError("matriz singular: não é possível resolver o sistema")
        if p != k:
            lu[k], lu[p] = lu[p], lu[k]
            piv[k], piv[p] = piv[p], piv[k]
        for i in range(k + 1, n):
            lu[i][k] /= lu[k][k]
            for j in range(k + 1, n):
                lu[i][j] -= lu[i][k] * lu[k][j]
    return lu, piv


def solve(a: Matrix, b: Vector | Matrix) -> Vector | Matrix:
    """Resolve ``a @ x = b`` via LU com pivoteamento parcial.

    ``b`` pode ser um vetor (n) ou uma matriz (n×k) com múltiplos lados direitos.
    """
    m = _as_matrix(a)
    n = len(m)
    if n != len(m[0]):
        raise ValueError(f"matriz deve ser quadrada, recebi {n}x{len(m[0])}")

    if not isinstance(b, list) or not b:
        raise ValueError("esperava um vetor ou matriz não vazia em b")

    vector_rhs = not isinstance(b[0], list)
    if vector_rhs:
        if len(b) != n:
            raise ValueError(f"b tem {len(b)} linhas, esperava {n}")
        rhs: Matrix = [[float(v)] for v in b]  # type: ignore[union-attr]
    else:
        rhs = _as_matrix(b)  # type: ignore[arg-type]
        if len(rhs) != n:
            raise ValueError(f"b tem {len(rhs)} linhas, esperava {n}")

    lu, piv = _lu(m)
    # Aplica a permutação de linhas ao lado direito.
    rhs = [rhs[p] for p in piv]
    k = len(rhs[0])

    # Substituição direta: L y = P b (L tem diagonal unitária).
    y = [[0.0] * k for _ in range(n)]
    for i in range(n):
        for c in range(k):
            y[i][c] = rhs[i][c] - sum(lu[i][j] * y[j][c] for j in range(i))

    # Substituição regressiva: U x = y.
    x = [[0.0] * k for _ in range(n)]
    for i in range(n - 1, -1, -1):
        for c in range(k):
            acc = y[i][c] - sum(lu[i][j] * x[j][c] for j in range(i + 1, n))
            x[i][c] = acc / lu[i][i]

    return [row[0] for row in x] if vector_rhs else x
