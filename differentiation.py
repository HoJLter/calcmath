"""Численное дифференцирование методом неопределённых коэффициентов."""

from math import factorial, fsum

from numerical import finite, solve


def differentiate(xs, ys, x, order, *, trace=None):
    if len(xs) != len(ys):
        raise ValueError("В каждом узле должно быть задано значение функции.")
    matrix, rhs = coefficient_system(xs, x, order)
    coefficients = solve(matrix, rhs, trace=trace)
    return finite(fsum(c * finite(y) for c, y in zip(coefficients, ys))), coefficients


def coefficient_system(xs, x, order):
    """Строка k соответствует U(x) = (x - x0)^k."""
    if len(xs) < 2 or len(set(xs)) != len(xs):
        raise ValueError("Нужно не менее двух различных узлов.")
    if not isinstance(order, int) or not 1 <= order < len(xs):
        raise ValueError("Порядок производной должен быть от 1 до числа узлов минус один.")
    if not min(xs) <= finite(x) <= max(xs):
        raise ValueError("Точка дифференцирования должна лежать в пределах узлов.")

    offsets = [finite(node - xs[0]) for node in xs]
    target = x - xs[0]
    matrix = [[t ** k for t in offsets] for k in range(len(xs))]
    rhs = [0.0] * order
    rhs.extend(factorial(k) / factorial(k - order) * target ** (k - order)
               for k in range(order, len(xs)))
    return matrix, rhs
