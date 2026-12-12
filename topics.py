"""Консольный ввод, демонстрационные задачи и графики."""

from math import fsum, sqrt
from pathlib import Path

from approximation import cubic_spline, least_squares, linear_interpolation, newton_polynomial, ordered_points
from differentiation import differentiate
from integration import RULES, integrate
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


def grid(a, b, count=301):
    return [a + (b - a) * (i / (count - 1)) for i in range(count - 1)] + [b]


def points(custom, default_x, default_y):
    if custom:
        return ordered_points(vector(input("Узлы x через пробел: ")), vector(input("Значения y через пробел: ")))
    return default_x, default_y


def save_plot(filename, title, xlabel, ylabel, draw):
    try:
        from matplotlib.figure import Figure
    except ImportError:
        print("Для графиков установите Matplotlib: python -m pip install -r requirements.txt")
        return

    figure = Figure(figsize=(8, 4.3), layout="constrained")
    ax = figure.subplots()
    draw(ax)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=0.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend()
    path = Path("plots") / filename
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path, dpi=135)
    print(f"График сохранён: {path}")


def system(custom):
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
        print("F₁ = x1² + x2² − 5, F₂ = x1 − x2 − 1, x⁰ = (1.5, 0.5)")
        variables = ("x1", "x2")
        functions = [expression("x1^2+x2^2-5", variables), expression("x1-x2-1", variables)]
        jacobian = [[expression(term, variables) for term in row] for row in (("2*x1", "2*x2"), ("1", "-1"))]
        start = [1.5, 0.5]
    eps, steps = settings(custom)
    answer, history = newton_system(functions, jacobian, start, eps, steps)
    print("Решение:", ", ".join(f"{name} = {value:.12g}" for name, value in zip(variables, answer)))
    print(f"Итераций: {len(history)}. Макс. изменение координат: {history[-1] if history else 0:.3g}")

    def draw(ax):
        ax.plot(range(1, len(history) + 1), history, "o-", label="Размер шага")
        ax.set_yscale("symlog", linthresh=eps)
        ax.axhline(eps, linestyle="--", color="tab:orange", label="Допуск")

    save_plot("system.png", "Метод Ньютона для системы", "Итерация", "max |Δxᵢ|", draw)


def scalar(custom):
    formula = input("f(x) = ") if custom else "x^3-x-2"
    f = expression(formula)
    a, b = vector(input("Границы a b: "), 2) if custom else (1.0, 2.0)
    eps, steps = settings(custom)
    width = number(input("Ширина после деления [0.001]: ") or "0.001") if custom else 0.001
    lo, hi = bisect(f, a, b, width, steps)
    print(f"После половинного деления: [{lo:.12g}; {hi:.12g}]")
    mode = input("Уточнение: Enter — Ньютон, 1 — простая итерация: ").strip() if custom else ""
    start = lo / 2 + hi / 2
    if mode == "":
        derivative = expression(input("f′(x) = ") if custom else "3*x^2-1")
        root, history = newton_root(f, derivative, start, eps, steps)
    elif mode == "1":
        update = expression(input("φ(x) для x_next = φ(x): "))
        root, history = refine_root(f, update, start, eps, steps)
    else:
        raise ValueError("Нажмите Enter или введите 1.")
    print(f"f(x) = {formula}. Корень: {root:.12g}.")
    change = abs(history[-1] - history[-2]) if len(history) > 1 else 0
    print(f"Итераций уточнения: {len(history) - 1}. Последнее изменение: {change:.3g}")

    def draw(ax):
        xs = grid(a, b)
        ax.axhline(0, color="0.5", linewidth=1)
        ax.plot(xs, [f(x) for x in xs], label="f(x)")
        ax.axvspan(lo, hi, color="tab:orange", alpha=0.25, label="Отрезок после деления")
        ax.scatter([root], [f(root)], color="tab:red", label="Корень", zorder=3)

    save_plot("root.png", "Отделение и уточнение корня", "x", "f(x)", draw)


def approximate(custom):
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
    print("Разделённые разности:", formatted(divided))
    print(f"МНК в степенях t = (x − {center:.8g}) / {scale:.8g}:", formatted(coefficients))
    print(f"СКО МНК: {sqrt(fsum((fit(node) - y)**2 for node, y in zip(xs, ys)) / len(xs)):.8g}")
    for name, model in models.items():
        print(f"{name:10s} при x = {x:g}: {model(x):.10g}")
    if custom:
        for i, (line, piece) in enumerate(zip(lines, pieces)):
            print(f"[{xs[i]:g}; {xs[i + 1]:g}] линейная от левого узла: {formatted(line)}")
            print(f"               сплайн от правого узла: {formatted(piece)}")

    def draw(ax):
        samples = grid(xs[0], xs[-1])
        for name, model in models.items():
            ax.plot(samples, [model(t) for t in samples], label=name)
        ax.scatter(xs, ys, color="black", label="Узлы", zorder=3)
        ax.axvline(x, color="0.65", linestyle=":")

    save_plot("approximation.png", "Интерполяция и аппроксимация", "x", "y", draw)


def quadratures(custom):
    formula = input("f(x) = ") if custom else "exp(x)"
    f = expression(formula)
    a, b = vector(input("Границы a b: "), 2) if custom else (0.0, 1.0)
    n = int(input("Число частичных отрезков: ")) if custom else 4
    if not 1 <= n <= 10000:
        raise ValueError("Введите от 1 до 10000 частичных отрезков.")

    print(f"f(x) = {formula}, [{a:g}; {b:g}], n = {n}")
    local_errors = {}
    for method in RULES:
        value, error, panels = integrate(f, a, b, n, method)
        coarse = fsum(panel.coarse for panel in panels)
        print(f"\n{method}: I(h) = {coarse:.11g}, I(h/2) = {value:.11g}, ΣRᵢ = {error:.4g}")
        print("  Отрезок                   Q(h)         Q(h/2)       Rᵢ")
        for panel in panels:
            interval = f"[{panel.left:.6g}; {panel.right:.6g}]"
            print(f"  {interval:23s} {panel.coarse:12.6g} {panel.fine:12.6g} {panel.error:11.4g}")
        local_errors[method] = [panel.error for panel in panels]

    def draw(ax):
        for method, errors in local_errors.items():
            ax.plot(range(1, n + 1), errors, ".-", label=method)

    save_plot("integration.png", "Оценки Рунге на частичных отрезках", "Номер отрезка", "Оценка Rᵢ", draw)


def formatted(values):
    return ", ".join(f"{value:.9g}" for value in values)


def derivative(custom):
    xs, ys = points(custom, [-1, 0, 0.6, 1.5], [-1, 0, 0.216, 3.375])
    x = number(input("Точка дифференцирования: ")) if custom else 0.6
    order = int(input("Порядок производной: ")) if custom else 1
    value, weights = differentiate(xs, ys, x, order)
    print("Таблица:", list(zip(xs, ys)))
    print("Весовые коэффициенты:", formatted(weights))
    print(f"Производная порядка {order} при x = {x:g}: {value:.12g}")

    if order == 1:
        interpolant, _ = newton_polynomial(xs, ys)
        y = interpolant(x)

        def draw(ax):
            samples = grid(xs[0], xs[-1])
            ax.plot(samples, [interpolant(t) for t in samples], label="Интерполянт Ньютона")
            ax.plot(samples, [y + value * (t - x) for t in samples], "--", label="Касательная")
            ax.scatter(xs, ys, color="black", label="Узлы", zorder=3)
            ax.scatter([x], [y], color="tab:red", zorder=4)

        save_plot("derivative.png", "Численная производная", "x", "y", draw)


TOPICS = {
    "6": ("Ньютон для системы нелинейных уравнений", system),
    "7": ("Половинное деление и уточнение корня", scalar),
    "8": ("Интерполяция и метод наименьших квадратов", approximate),
    "9": ("Интегрирование и оценки Рунге", quadratures),
    "10": ("Дифференцирование методом неопределённых коэффициентов", derivative),
}
