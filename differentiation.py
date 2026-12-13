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

    matrix, rhs, scale = weight_system(xs, x, order)
    weights = [finite(weight / scale ** order) for weight in solve(matrix, rhs)]
    return finite(fsum(weight * finite(y) for weight, y in zip(weights, ys))), weights


def weight_system(xs, x, order):
    """Условия точности на степенях относительно первого узла."""
    origin = xs[0]
    offsets = [finite(node - origin) for node in xs]
    scale = max(map(abs, offsets))
    nodes = [value / scale for value in offsets]
    target = (x - origin) / scale
    matrix = [[t ** k for t in nodes] for k in range(len(xs))]
    rhs = [0.0] * order
    rhs.extend(factorial(k) / factorial(k-order) * target ** (k-order)
               for k in range(order, len(xs)))
    return matrix, rhs, scale
