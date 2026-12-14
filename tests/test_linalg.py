import pytest

from mmll_lab.linalg import matmul, solve, transpose


class TestMatmul:
    def test_identidade(self):
        a = [[1.0, 2.0], [3.0, 4.0]]
        assert matmul(a, [[1.0, 0.0], [0.0, 1.0]]) == a

    def test_retangular(self):
        a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]  # 2x3
        b = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]  # 3x2
        assert matmul(a, b) == [[4.0, 5.0], [10.0, 11.0]]

    def test_dimensao_incompativel(self):
        with pytest.raises(ValueError, match="incompatíveis"):
            matmul([[1.0, 2.0]], [[1.0, 2.0]])

    def test_nao_altera_entradas(self):
        a, b = [[1.0, 2.0]], [[3.0], [4.0]]
        matmul(a, b)
        assert a == [[1.0, 2.0]] and b == [[3.0], [4.0]]


class TestTranspose:
    def test_quadrada(self):
        assert transpose([[1.0, 2.0], [3.0, 4.0]]) == [[1.0, 3.0], [2.0, 4.0]]

    def test_retangular(self):
        assert transpose([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]) == [
            [1.0, 4.0],
            [2.0, 5.0],
            [3.0, 6.0],
        ]

    def test_involucao(self):
        a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        assert transpose(transpose(a)) == a

    def test_vazia(self):
        with pytest.raises(ValueError):
            transpose([])


class TestSolve:
    def test_sistema_simples(self):
        a = [[2.0, 1.0], [1.0, 3.0]]
        b = [5.0, 10.0]
        assert solve(a, b) == pytest.approx([1.0, 3.0])

    def test_precisa_pivotear(self):
        # A[0][0] == 0 força troca de linhas.
        a = [[0.0, 1.0], [1.0, 0.0]]
        b = [2.0, 3.0]
        assert solve(a, b) == pytest.approx([3.0, 2.0])

    def test_multiplos_lados_direitos(self):
        a = [[2.0, 1.0], [1.0, 3.0]]
        b = [[5.0, 1.0], [10.0, 2.0]]
        x = solve(a, b)
        assert x[0] == pytest.approx([1.0, 0.2])
        assert x[1] == pytest.approx([3.0, 0.6])

    def test_confere_com_matmul(self):
        a = [[4.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 4.0]]
        x_esperado = [1.0, 2.0, 3.0]
        b = matmul(a, [[v] for v in x_esperado])
        assert solve(a, [row[0] for row in b]) == pytest.approx(x_esperado)

    def test_singular(self):
        with pytest.raises(ValueError, match="singular"):
            solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])

    def test_nao_quadrada(self):
        with pytest.raises(ValueError, match="quadrada"):
            solve([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [1.0, 2.0])

    def test_b_dimensao_errada(self):
        with pytest.raises(ValueError, match="linhas"):
            solve([[1.0, 0.0], [0.0, 1.0]], [1.0, 2.0, 3.0])
