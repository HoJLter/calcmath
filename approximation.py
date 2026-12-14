"""Интерполяция и полиномиальное приближение."""

from bisect import bisect_right
from math import fsum

from numerical import finite, solve


def ordered_points(xs, ys):
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("Нужны хотя бы два узла и значения во всех узлах.")
    xs, ys = map(list, zip(*sorted((finite(x), finite(y)) for x, y in zip(xs, ys))))
    if any(a == b for a, b in zip(xs, xs[1:])):
        raise ValueError("Координаты узлов должны различаться.")
    return xs, ys


def newton_polynomial(xs, ys, *, trace=None):
    xs, coefficients = ordered_points(xs, ys)
    for order in range(1, len(xs)):
        for i in reversed(range(order, len(xs))):
            coefficients[i] = finite((coefficients[i] - coefficients[i - 1]) / (xs[i] - xs[i - order]))
        if trace is not None:
            trace(order, coefficients[order:])

    def evaluate(x):
        value = coefficients[-1]
        for node, coefficient in reversed(list(zip(xs, coefficients[:-1]))):
            value = value * (x - node) + coefficient
        return finite(value)

    return evaluate, coefficients


def piecewise(xs, coefficients, origin):
    def evaluate(x):
        if not xs[0] <= finite(x) <= xs[-1]:
            raise ValueError("Точка должна лежать в пределах узлов.")
        i = min(bisect_right(xs, x) - 1, len(coefficients) - 1)
        t = x - xs[i + origin]
        value = 0.0
        for coefficient in reversed(coefficients[i]):
            value = value * t + coefficient
        return finite(value)

    return evaluate


def linear_interpolation(xs, ys):
    xs, ys = ordered_points(xs, ys)
    coefficients = [(ys[i], (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]))
                    for i in range(len(xs) - 1)]
    return piecewise(xs, coefficients, 0), coefficients


def cubic_spline(xs, ys, *, trace=None):
    """Натуральный сплайн в форме Тейлора относительно правого узла."""
    xs, ys = ordered_points(xs, ys)
    h = [b - a for a, b in zip(xs, xs[1:])]
    slopes = [(b - a) / width for a, b, width in zip(ys, ys[1:], h)]
    # Прогонка для вторых производных c_i, с c_0 = c_n = 0.
    c = [0.0] * len(xs)
    upper = [0.0] * len(xs)
    for i in range(1, len(xs) - 1):
        left, right = h[i - 1], h[i]
        diagonal = 2 * (left + right)
        rhs = 6 * (slopes[i] - slopes[i - 1])
        if trace is not None:
            trace(i, left, diagonal, right, rhs)
        diagonal -= left * upper[i - 1]
        upper[i] = right / diagonal
        c[i] = (rhs - left * c[i - 1]) / diagonal
    for i in reversed(range(1, len(xs) - 1)):
        c[i] -= upper[i] * c[i + 1]

    coefficients = []
    for i, width in enumerate(h):
        b = slopes[i] + width * (c[i] + 2 * c[i + 1]) / 6
        d = (c[i + 1] - c[i]) / width
        coefficients.append((ys[i + 1], b, c[i + 1] / 2, d / 6))
    return piecewise(xs, coefficients, 1), coefficients


def least_squares_basis(xs, ys, functions, *, trace=None):
    """Минимизирует сумму квадратов для a0*phi0(x) + ... + am*phim(x)."""
    xs, ys = ordered_points(xs, ys)
    if not 1 <= len(functions) <= len(xs):
        raise ValueError("Число функций phi должно быть от 1 до числа узлов.")
    values = [[finite(phi(x)) for x in xs] for phi in functions]
    if trace is not None:
        trace(values)
    matrix = [[fsum(a * b for a, b in zip(row, column)) for column in values] for row in values]
    rhs = [fsum(y * v for y, v in zip(ys, row)) for row in values]
    coefficients = solve(matrix, rhs)

    def evaluate(x):
        return finite(fsum(a * phi(x) for a, phi in zip(coefficients, functions)))

    return evaluate, coefficients, matrix, rhs


def least_squares(xs, ys, degree):
    """МНК для phi_j(x) = x^j."""
    if not isinstance(degree, int) or not 0 <= degree < len(xs):
        raise ValueError("Степень должна быть от 0 до числа узлов минус один.")
    functions = [lambda x, j=j: x ** j for j in range(degree + 1)]
    model, coefficients, _, _ = least_squares_basis(xs, ys, functions)
    # Сохраняем формат результата для вызывающего кода: t = (x - 0) / 1.
    return model, coefficients, 0.0, 1.0
