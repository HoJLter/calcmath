"""Численное дифференцирование методом неопределённых коэффициентов."""

from math import factorial, fsum

from numerical import finite, solve


def differentiate(xs, ys, x, order):
    if len(xs) != len(ys) or len(xs) < 2 or len(set(xs)) != len(xs):
        raise ValueError("Нужны различные узлы и значения во всех узлах.")
    if not isinstance(order, int) or not 1 <= order < len(xs):
        raise ValueError("Порядок производной должен быть от 1 до числа узлов минус один.")
    if not min(xs) <= finite(x) <= max(xs):
        raise ValueError("Точка дифференцирования должна лежать в пределах узлов.")

    offsets = [finite(node - x) for node in xs]
    scale = max(map(abs, offsets))
    normalized = [offset / scale for offset in offsets]
    matrix = [[t ** k for t in normalized] for k in range(len(xs))]
    rhs = [0.0] * len(xs)
    rhs[order] = factorial(order)
    weights = [finite(weight / scale ** order) for weight in solve(matrix, rhs)]
    return finite(fsum(weight * finite(y) for weight, y in zip(weights, ys))), weights
