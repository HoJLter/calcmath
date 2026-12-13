"""Консольный ввод, демонстрационные задачи и графики."""

from bisect import bisect_right
from functools import partial
from math import fsum, sqrt

import visualization as visual

from approximation import cubic_spline, least_squares, linear_interpolation, newton_polynomial, ordered_points
from differentiation import differentiate, weight_system
from integration import RULES, integrate
from linear import print_matrix
from nonlinear import bisect, newton_root, newton_system, refine_root
from numerical import expression, finite


def number(text):
    return finite(float(text.replace(",", ".")))


def vector(text, count=None):
    values = [number(part) for part in text.split()]
    if not values or (count is not None and len(values) != count):
        raise ValueError(f"Введите {count} чисел через пробел." if count else "Введите числа через пробел.")
    return values


def settings(custom):
    if custom:
        return number(input("Допуск ε [1e-10]: ") or "1e-10"), int(input("Предел итераций [100]: ") or "100")
    return 1e-10, 100


def points(custom, default_x, default_y):
    if custom:
        return ordered_points(vector(input("Узлы x через пробел: ")), vector(input("Значения y через пробел: ")))
    return default_x, default_y


def system(custom, plots=True):
    if custom:
        n = int(input("Число уравнений: "))
        if n < 1:
            raise ValueError("Нужно хотя бы одно уравнение.")
        variables = tuple(f"x{i + 1}" for i in range(n))
        print("Переменные:", ", ".join(variables))
        functions = [expression(input(f"F{i + 1} = "), variables) for i in range(n)]
        jacobian = [[expression(input(f"∂F{i + 1}/∂{name} = "), variables) for name in variables]
                    for i in range(n)]
        start = vector(input("Начальное приближение: "), n)
    else:
        print("F1 = x1^2 + x2^2 - 5, F2 = x1 - x2 - 1, x0 = (1.5, 0.5)")
        variables = ("x1", "x2")
        functions = [expression("x1^2+x2^2-5", variables), expression("x1-x2-1", variables)]
        jacobian = [[expression(term, variables) for term in row] for row in (("2*x1", "2*x2"), ("1", "-1"))]
        start = [1.5, 0.5]
    eps, steps = settings(custom)
    print(f"Остановка: max(abs(dx_i)) <= {eps:g}. Предел шагов: {steps}.")
    print("На каждом шаге решаем J(x) * dx = -F(x), затем x_next = x + dx.")

    shown = []

    def trace(step, x, matrix, values, delta, updated):
        if plots and len(shown) < visual.LIMIT:
            shown.append((step, x, matrix, updated))
        print(f"\nШаг {step}. x = ({formatted(x)})")
        print("Система [J(x) | -F(x)]:")
        rows = [[f"{value:.9g}" for value in (*row, -rhs)] for row, rhs in zip(matrix, values)]
        print_matrix(rows, bars=(len(x),))
        print(f"dx = ({formatted(delta)}); x_next = ({formatted(updated)})")
        print(f"max(abs(dx_i)) = {max(map(abs, delta)):.9g}")

    answer, history = newton_system(functions, jacobian, start, eps, steps, trace=trace)
    if not history:
        print("Начальное приближение уже удовлетворяет системе.")
    print("Решение:", ", ".join(f"{name} = {value:.12g}" for name, value in zip(variables, answer)))
    print(f"Итераций: {len(history)}. Макс. изменение координат: {history[-1] if history else 0:.3g}")

    if plots:
        visual.system_newton(functions, start, shown, answer, len(history))


def scalar(custom, plots=True, default_mode=""):
    formula = input("f(x) = ") if custom else "x^3-x-2"
    f = expression(formula)
    a, b = vector(input("Границы a b: "), 2) if custom else (1.0, 2.0)
    eps, steps = settings(custom)
    bisect_eps = number(input("Допуск половинного деления [0.001]: ") or "0.001") if custom else 0.001
    print(f"f(x) = {formula}, f(a) = {f(a):.9g}, f(b) = {f(b):.9g}")
    print(f"Делим отрезок пополам до abs(c_next - c) <= {bisect_eps:g} или точного нуля в узле.")

    divisions = []

    def trace(step, left, right, mid, f_left, f_mid):
        if f_mid == 0:
            side = "найден точный корень"
        else:
            side = "берём правую половину" if (f_left < 0) == (f_mid < 0) else "берём левую половину"
        divisions.append((step, left, right, mid, f_left, f_mid))
        print(f"{step}: [{left:.9g}; {right:.9g}], m = (a + b) / 2 = {mid:.9g}, f(m) = {f_mid:.9g}, {side}")

    lo, hi = bisect(f, a, b, bisect_eps, steps, trace=trace)
    print(f"После половинного деления: [{lo:.12g}; {hi:.12g}]")
    if plots:
        visual.bisection(f, a, b, divisions, (lo, hi))
    mode = input("Уточнение [Enter — вариант по умолчанию, 1 — простая итерация, 2 — Ньютон]: ").strip() if custom else ""
    mode = mode or default_mode
    start = lo / 2 + hi / 2
    derivative = update = None
    if mode in ("", "2"):
        print("Ньютон: x_next = x - f(x) / f'(x).")
        derivative = expression(input("f′(x) = ") if custom else "3*x^2-1")
        second_formula = input("f''(x) для выбора конца по лекции [Enter — середина]: ").strip() if custom else "6*x"
        if second_formula and lo != hi:
            second = expression(second_formula)
            start = next((end for end in (lo, hi) if f(end) * second(end) > 0), start)
        root, history = newton_root(f, derivative, start, eps, steps)
    elif mode == "1":
        update = expression(input("phi(x) для x_next = phi(x): ") if custom else "(x+2)^(1/3)")
        print("Простая итерация: x_next = phi(x).")
        root, history = refine_root(f, update, start, eps, steps)
    else:
        raise ValueError("Нажмите Enter или введите 1 или 2.")
    print(f"Старт уточнения: x0 = {start:.12g}. Остановка: abs(x_next - x) <= {eps:g}.")
    for step, (old, new) in enumerate(zip(history, history[1:]), 1):
        print(f"{step}: x = {old:.12g}, x_next = {new:.12g}, abs(x_next - x) = {abs(new - old):.9g}")
    print(f"Корень: {root:.12g}. Проверка подстановкой: f(x) = {f(root):.9g}.")
    change = abs(history[-1] - history[-2]) if len(history) > 1 else 0
    print(f"Итераций уточнения: {len(history) - 1}. Последнее изменение: {change:.3g}")

    if plots:
        visual.refinement(f, history, derivative=derivative, update=update)


def approximate(custom, plots=True):
    xs, ys = points(custom, [0, 0.7, 1.5, 2.6, 4], [0, 0.8, 1, 0.4, -0.7])
    x = number(input("Точка вычисления x: ")) if custom else 1.2
    if not xs[0] <= x <= xs[-1]:
        raise ValueError("Точка вычисления должна лежать в пределах узлов.")
    degree = int(input("Степень многочлена МНК: ")) if custom else 2
    newton, divided = newton_polynomial(xs, ys)
    linear, lines = linear_interpolation(xs, ys)
    spline, pieces = cubic_spline(xs, ys)
    fit, coefficients, center, scale = least_squares(xs, ys, degree)
    models = {"Ньютон": newton, "Линейная": linear, "Сплайн": spline, "МНК": fit}
    print("Узлы:", list(zip(xs, ys)))
    print("Ньютон: a[k] = f[x0,...,xk]; P(x) = a[0] + a[1]*(x-x0) + a[2]*(x-x0)*(x-x1) + ...")
    print("Коэффициенты a:", formatted(divided))
    print(f"Первая разность: ({ys[1]:g} - ({ys[0]:g})) / ({xs[1]:g} - ({xs[0]:g})) = {divided[1]:.9g}")
    i = min(bisect_right(xs, x) - 1, len(xs) - 2)
    print(f"Для x = {x:g} используем участок [{xs[i]:g}; {xs[i+1]:g}].")
    print(f"Линейная: L(x) = a + b*t, t = x - ({xs[i]:g}); a, b = {formatted(lines[i])}")
    print(f"Сплайн: S(x) = a + b*t + c*t^2/2 + d*t^3/6, t = x - ({xs[i+1]:g}).")
    a, b, c_half, d_sixth = pieces[i]
    print(f"a, b, c, d = {formatted((a, b, 2*c_half, 6*d_sixth))}")
    print("Сначала прогонкой находим S'' в узлах. На концах S'' = 0.")
    print(f"МНК: решаем нормальные уравнения для степеней t = (x - ({center:.8g})) / {scale:.8g}.")
    print("Коэффициенты по возрастанию степени:", formatted(coefficients))
    print(f"СКО МНК: {sqrt(fsum((fit(node) - y)**2 for node, y in zip(xs, ys)) / len(xs)):.8g}")
    for name, model in models.items():
        print(f"{name:10s} при x = {x:g}: {model(x):.10g}")

    if plots:
        visual.interpolation(xs, ys, x, i, models, divided, pieces)


def quadratures(custom, plots=True):
    formula = input("f(x) = ") if custom else "exp(x)"
    f = expression(formula)
    a, b = vector(input("Границы a b: "), 2) if custom else (0.0, 1.0)
    n = int(input("Число частичных отрезков: ")) if custom else 4
    if not 1 <= n <= 10000:
        raise ValueError("Введите от 1 до 10000 частичных отрезков.")

    print(f"f(x) = {formula}, [{a:g}; {b:g}], n = {n}")
    print(f"Шаг h = (b - a) / n = {(b-a)/n:.9g}. Для Q(h/2) складываем две половины.")
    formulas = ("h * f(m)", "h * (f(a) + f(b)) / 2", "h * (f(a) + 4*f(m) + f(b)) / 6")
    for method, rule_formula in zip(RULES, formulas):
        value, error, panels = integrate(f, a, b, n, method)
        coarse = fsum(panel.coarse for panel in panels)
        _, order = RULES[method]
        print(f"\n{method}. На каждом участке Q(h) = {rule_formula}, m = (a + b) / 2.")
        print(f"R = abs(Q(h/2) - Q(h)) / (2^{order} - 1).")
        print(f"I(h) = {coarse:.11g}, I(h/2) = {value:.11g}, сумма R = {error:.4g}")
        print("  Отрезок                   Q(h)         Q(h/2)       R")
        for panel in panels:
            interval = f"[{panel.left:.6g}; {panel.right:.6g}]"
            print(f"  {interval:23s} {panel.coarse:12.6g} {panel.fine:12.6g} {panel.error:11.4g}")
        if plots:
            visual.quadrature(f, method, panels)


def formatted(values):
    return ", ".join(f"{value:.9g}" for value in values)


def derivative(custom, plots=True):
    function = exact = None
    if custom:
        formula = input("f(x) [Enter — табличные значения]: ").strip()
        if formula:
            function = expression(formula)
            xs = sorted(vector(input("Узлы x через пробел: ")))
            ys = [function(node) for node in xs]
            slope = input("f'(x) для сравнения [Enter — пропустить]: ").strip()
            exact = expression(slope) if slope else None
        else:
            xs, ys = points(True, [], [])
    else:
        xs = [-1, 0, 0.6, 1.5]
        function, exact = expression("x^3"), expression("3*x^2")
        ys = [function(node) for node in xs]
    x = number(input("Точка дифференцирования: ")) if custom else 0.6
    order = int(input("Порядок производной: ")) if custom else 1
    value, weights = differentiate(xs, ys, x, order)
    print("Таблица:", list(zip(xs, ys)))
    matrix, rhs, scale = weight_system(xs, x, order)
    print(f"Ищем производную порядка {order} в x = {x:g}.")
    print(f"Берём степени от первого узла: t_i = (x_i - x0) / s, s = {scale:.9g}.")
    print("Справа производные степеней в точке t = (x - x0) / s.")
    print("Система для нормированных весов v_i [коэффициенты | правая часть]:")
    rows = [[f"{v:.9g}" for v in (*row, target)] for row, target in zip(matrix, rhs)]
    print_matrix(rows, bars=(len(xs),))
    print(f"Весовые коэффициенты w_i = v_i / s^{order}:", formatted(weights))
    print("Подстановка: " + " + ".join(f"({w:.9g}) * ({y:.9g})" for w, y in zip(weights, ys)))
    print(f"Производная порядка {order} при x = {x:g}: {value:.12g}")

    if plots:
        interpolant = None
        if function is None:
            interpolant, _ = newton_polynomial(xs, ys)
        visual.differentiation(xs, ys, x, order, weights, value, interpolant, function=function, exact=exact)


TOPICS = {
    "6": ("Ньютон для системы нелинейных уравнений", system),
    "7": ("Половинное деление и уточнение корня", scalar),
    "8": ("Интерполяция и метод наименьших квадратов", approximate),
    "9": ("Интегрирование и оценки Рунге", quadratures),
    "10": ("Дифференцирование методом неопределённых коэффициентов", derivative),
    "11": ("Половинное деление и простая итерация", partial(scalar, default_mode="1")),
}
