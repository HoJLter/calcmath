"""Квадратурные формулы и локальные оценки Рунге."""

from dataclasses import dataclass
from math import fsum

from numerical import finite


def midpoint(f, a, b):
    return (b - a) * f(a + (b - a) / 2)


def trapezoid(f, a, b):
    return (b - a) * (f(a) + f(b)) / 2


def simpson(f, a, b):
    return (b - a) * (f(a) + 4 * f(a + (b - a) / 2) + f(b)) / 6


RULES = {"Прямоугольники (средние)": (midpoint, 3), "Трапеции": (trapezoid, 3), "Симпсон": (simpson, 5)}


@dataclass(frozen=True)
class Panel:
    left: float
    right: float
    coarse: float
    fine: float
    error: float


def integrate(f, a, b, n, rule):
    """На частичных отрезках считает I_h,i, I_h/2,i и оценку из конспекта."""
    width = finite(finite(b) - finite(a))
    if width <= 0 or not isinstance(n, int) or n < 1:
        raise ValueError("Нужны a < b и положительное целое число отрезков.")
    quadrature, order = RULES[rule]
    panels = []
    left = a
    for i in range(1, n + 1):
        right = b if i == n else a + width * (i / n)
        middle = left + (right - left) / 2
        if not left < middle < right:
            raise ValueError("Шаг слишком мал для заданного интервала.")
        coarse = finite(quadrature(f, left, right))
        fine = finite(quadrature(f, left, middle) + quadrature(f, middle, right))
        error = abs(fine - coarse) / (2 ** order - 1)
        panels.append(Panel(left, right, coarse, fine, error))
        left = right
    return fsum(panel.fine for panel in panels), fsum(panel.error for panel in panels), panels


def integrate_to_tolerance(f, a, b, eps, rule, max_intervals=10000):
    """Выбирает h по условию (18) из лекции, равномерно деля отрезок."""
    if finite(eps) <= 0:
        raise ValueError("Допуск для оценки Рунге должен быть положительным.")
    n = 1
    while n <= max_intervals:
        result = integrate(f, a, b, n, rule)
        if all(panel.error <= eps * ((panel.right - panel.left) / (b - a)) for panel in result[2]):
            return result
        if n == max_intervals:
            break
        n = min(2 * n, max_intervals)
    raise ValueError("При заданном пределе разбиения условие (18) не выполнено.")
