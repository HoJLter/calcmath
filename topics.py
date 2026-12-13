"""Консольный ввод, демонстрационные задачи и графики."""

from bisect import bisect_right
from math import factorial, fsum, sqrt

from approximation import cubic_spline, least_squares, linear_interpolation, newton_polynomial, ordered_points
from differentiation import differentiate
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


def grid(a, b, count=301):
    return [a + (b - a) * (i / (count - 1)) for i in range(count - 1)] + [b]


def points(custom, default_x, default_y):
    if custom:
        return ordered_points(vector(input("Узлы x через пробел: ")), vector(input("Значения y через пробел: ")))
    return default_x, default_y


def show_plots(title, panels, columns=1):
    try:
        from matplotlib import pyplot as plt
    except ImportError:
        print("Для графиков установите Matplotlib: python -m pip install -r requirements.txt")
        return

    rows = (len(panels) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, squeeze=False,
                                figsize=(max(7, columns * 4.8), min(9, rows * 3.8)), layout="constrained")
    try:
        figure.suptitle(title)
        for ax, (subtitle, xlabel, ylabel, draw) in zip(axes.flat, panels):
            draw(ax)
            ax.set(title=subtitle, xlabel=xlabel, ylabel=ylabel)
            ax.grid(alpha=0.25)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize="small")
        for ax in list(axes.flat)[len(panels):]:
            ax.set_visible(False)
        plt.show(block=True)
    finally:
        plt.close(figure)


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
        print("F1 = x1^2 + x2^2 - 5, F2 = x1 - x2 - 1, x0 = (1.5, 0.5)")
        variables = ("x1", "x2")
        functions = [expression("x1^2+x2^2-5", variables), expression("x1-x2-1", variables)]
        jacobian = [[expression(term, variables) for term in row] for row in (("2*x1", "2*x2"), ("1", "-1"))]
        start = [1.5, 0.5]
    eps, steps = settings(custom)
    print(f"Остановка: max(abs(dx_i)) <= {eps:g}. Предел шагов: {steps}.")
    print("На каждом шаге решаем J(x) * dx = -F(x), затем x_next = x + dx.")

    iterates = [start]
    first_matrix = []

    def trace(step, x, matrix, values, delta, updated):
        iterates.append(updated)
        if step == 1:
            first_matrix.extend(matrix)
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

    def draw_coordinates(ax):
        for name, values in zip(variables, zip(*iterates)):
            ax.plot(range(len(iterates)), values, "o-", label=name)

    def draw_linearization(ax):
        initial, next_point = iterates[:2]
        for row, (a, b) in enumerate(first_matrix, 1):
            # Линейное уравнение проходит через вычисленное x_next.
            style = {"color": f"C{row}", "linestyle": "--", "label": f"Линеаризация F{row} = 0"}
            if b == 0:
                ax.axvline(next_point[0], **style)
            else:
                ax.axline(next_point, slope=-a / b, **style)
        ax.plot(*zip(*iterates), "o:", color="0.45", label="Все приближения")
        ax.annotate("", xy=next_point, xytext=initial,
                    arrowprops={"arrowstyle": "->", "color": "C0", "lw": 2})
        for label, point in (("x0", initial), ("x1", next_point)):
            ax.annotate(label, point, xytext=(6, 8), textcoords="offset points")

    panels = [("Как меняются координаты", "Номер шага", "Значение", draw_coordinates)]
    if len(start) == 2 and first_matrix:
        panels.append(("Первый шаг: J(x0)*dx = -F(x0)", "Координата x1", "Координата x2", draw_linearization))
    show_plots("Ньютон для системы", panels, columns=len(panels))


def scalar(custom):
    formula = input("f(x) = ") if custom else "x^3-x-2"
    f = expression(formula)
    a, b = vector(input("Границы a b: "), 2) if custom else (1.0, 2.0)
    eps, steps = settings(custom)
    width = number(input("Ширина после деления [0.001]: ") or "0.001") if custom else 0.001
    print(f"f(x) = {formula}, f(a) = {f(a):.9g}, f(b) = {f(b):.9g}")
    print(f"Делим отрезок пополам до b - a <= {width:g} или точного нуля в узле.")

    brackets = []

    def trace(step, left, right, mid, f_left, f_mid):
        if f_mid == 0:
            side = "найден точный корень"
        else:
            side = "берём правую половину" if (f_left < 0) == (f_mid < 0) else "берём левую половину"
        if f_mid == 0:
            kept = (mid, mid)
        elif (f_left < 0) == (f_mid < 0):
            kept = (mid, right)
        else:
            kept = (left, mid)
        brackets.append((left, right, mid, kept))
        print(f"{step}: [{left:.9g}; {right:.9g}], m = (a + b) / 2 = {mid:.9g}, f(m) = {f_mid:.9g}, {side}")

    lo, hi = bisect(f, a, b, width, steps, trace=trace)
    print(f"После половинного деления: [{lo:.12g}; {hi:.12g}]")
    mode = input("Уточнение: Enter — Ньютон, 1 — простая итерация: ").strip() if custom else ""
    start = lo / 2 + hi / 2
    print(f"Старт уточнения: x0 = {start:.12g}. Остановка: abs(x_next - x) <= {eps:g}.")
    if mode == "":
        print("Ньютон: x_next = x - f(x) / f'(x).")
        derivative = expression(input("f′(x) = ") if custom else "3*x^2-1")
        root, history = newton_root(f, derivative, start, eps, steps)
    elif mode == "1":
        update = expression(input("phi(x) для x_next = phi(x): "))
        print("Простая итерация: x_next = phi(x).")
        root, history = refine_root(f, update, start, eps, steps)
    else:
        raise ValueError("Нажмите Enter или введите 1.")
    for step, (old, new) in enumerate(zip(history, history[1:]), 1):
        print(f"{step}: x = {old:.12g}, x_next = {new:.12g}, abs(x_next - x) = {abs(new - old):.9g}")
    print(f"Корень: {root:.12g}. Проверка подстановкой: f(x) = {f(root):.9g}.")
    change = abs(history[-1] - history[-2]) if len(history) > 1 else 0
    print(f"Итераций уточнения: {len(history) - 1}. Последнее изменение: {change:.3g}")

    def draw_bisection(ax):
        xs = grid(a, b)
        ax.plot(xs, [f(x) for x in xs], label="f(x)")
        ax.axhline(0, color="0.5", linewidth=1)
        if brackets:
            left, right, mid, (keep_a, keep_b) = brackets[0]
            ax.axvspan(keep_a, keep_b, color="C2", alpha=0.18, label="Оставляем после 1-го шага")
            ax.axvline(mid, color="C3", linestyle=":", label="m = (a + b) / 2")
            ax.scatter([left, mid, right], [f(left), f(mid), f(right)], zorder=3)
        ax.scatter([root], [0], marker="x", color="black", label="Итоговый корень")

    def draw_newton(ax):
        old, new = history[:2]
        separation = abs(new - old)
        padding = max(separation * 0.45, abs(old) * 1e-14, 1e-15)
        left, right = min(old, new) - padding, max(old, new) + padding
        xs = grid(max(a, left), min(b, right))
        value, slope = f(old), derivative(old)
        ax.plot(xs, [f(x) for x in xs], label="f(x)")
        ax.plot([left, right], [value + slope * (x - old) for x in (left, right)],
                "--", color="C1", label="Касательная")
        ax.axhline(0, color="0.5", linewidth=1)
        ax.vlines(old, min(0, value), max(0, value), color="0.45", linestyle=":")
        ax.scatter([old, new], [value, 0], color="C3", zorder=4)
        ax.annotate("f(x0)", (old, value), xytext=(4, 7), textcoords="offset points")
        ax.annotate("x1", (new, 0), xytext=(4, 7), textcoords="offset points")

    def draw_fixed_point(ax):
        shown = history[:5]
        span = max(shown) - min(shown)
        pad = max(span * 0.25, abs(start) * 1e-14, 1e-15)
        xs = grid(min(shown) - pad, max(shown) + pad)
        ax.plot(xs, xs, "--", label="y = x")
        ax.plot(xs, [update(x) for x in xs], label="y = phi(x)")
        for step, (old, new) in enumerate(zip(shown, shown[1:])):
            ax.plot([old, old, new], [old, new, new], color="C3", marker=".",
                    label="Вверх к phi(x), затем к y = x" if step == 0 else None)

    panels = [("Половинное деление: первый шаг", "x", "f(x)", draw_bisection)]
    if len(history) > 1:
        if mode == "":
            panels.append(("Ньютон: касательная пересекает y = 0", "x", "y", draw_newton))
        else:
            panels.append(("Простая итерация: x_next = phi(x)", "x", "y", draw_fixed_point))
    show_plots("Отделение и уточнение корня", panels, columns=len(panels))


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

    def draw_model(ax, model, label):
        samples = grid(xs[0], xs[-1])
        ax.plot(samples, [model(t) for t in samples], label=label)
        ax.scatter(xs, ys, color="black", label="Узлы", zorder=3)
        ax.scatter([x], [model(x)], color="C3", label="Значение при заданном x", zorder=4)

    def draw_newton(ax):
        draw_model(ax, newton, "Полный многочлен")
        for count in range(2, min(len(xs), 4)):
            partial, _ = newton_polynomial(xs[:count], ys[:count])
            samples = grid(xs[0], xs[count - 1])
            ax.plot(samples, [partial(t) for t in samples], "--", label=f"Узлов: {count}")

    def draw_linear(ax):
        draw_model(ax, linear, "Соседние узлы соединены отрезками")
        ax.axvspan(xs[i], xs[i + 1], alpha=0.15, color="C1", label="Выбранный участок")

    def draw_spline(ax):
        draw_model(ax, spline, "Гладкая склейка кубиков")
        for node in xs[1:-1]:
            ax.axvline(node, color="0.65", linestyle=":", linewidth=0.8)
        ax.axvspan(xs[i], xs[i + 1], alpha=0.15, color="C1", label="Один кубик")

    def draw_fit(ax):
        draw_model(ax, fit, "Многочлен МНК")
        ax.vlines(xs, ys, [fit(node) for node in xs], color="C1",
                  linestyles="dashed", label="Отклонения в узлах")

    show_plots("Построение приближения по узлам", [
        ("Ньютон: добавляем узлы", "x", "y", draw_newton),
        ("Кусочно-линейная интерполяция", "x", "y", draw_linear),
        ("Натуральный сплайн: стыки в узлах", "x", "y", draw_spline),
        ("МНК: минимизируем сумму квадратов", "x", "y", draw_fit),
    ], columns=2)


def quadratures(custom):
    formula = input("f(x) = ") if custom else "exp(x)"
    f = expression(formula)
    a, b = vector(input("Границы a b: "), 2) if custom else (0.0, 1.0)
    n = int(input("Число частичных отрезков: ")) if custom else 4
    if not 1 <= n <= 10000:
        raise ValueError("Введите от 1 до 10000 частичных отрезков.")

    print(f"f(x) = {formula}, [{a:g}; {b:g}], n = {n}")
    print(f"Шаг h = (b - a) / n = {(b-a)/n:.9g}. Для Q(h/2) складываем две половины.")
    formulas = ("h * f(m)", "h * (f(a) + f(b)) / 2", "h * (f(a) + 4*f(m) + f(b)) / 6")
    plot_panels = []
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
        panel = panels[0]
        plot_panels.append((f"{method}: Q(h) = {panel.coarse:.5g}", "x", "y",
                            quadrature_area(f, method, panel, split=False)))
        plot_panels.append((f"Две половины: Q(h/2) = {panel.fine:.5g}, R = {panel.error:.3g}", "x", "y",
                            quadrature_area(f, method, panel, split=True)))

    show_plots("Рунге на первом частичном отрезке: сравниваем площади", plot_panels, columns=2)


def quadrature_area(f, method, panel, *, split):
    def draw(ax):
        left, right = panel.left, panel.right
        middle = left + (right - left) / 2
        samples = grid(left, right)
        ax.plot(samples, [f(x) for x in samples], color="black", label="f(x)", zorder=3)
        cuts = (left, middle, right) if split else (left, right)
        for index, (a, b) in enumerate(zip(cuts, cuts[1:])):
            m = a + (b - a) / 2
            if method == "Прямоугольники (средние)":
                xs, ys = [a, b], [f(m)] * 2
                nodes = [m]
            elif method == "Трапеции":
                xs, ys = [a, b], [f(a), f(b)]
                nodes = [a, b]
            else:
                xs = grid(a, b)
                fa, fm, fb = f(a), f(m), f(b)
                ts = [(x - a) / (b - a) for x in xs]
                ys = [fa * (1 - t) * (1 - 2*t) + 4*fm*t*(1 - t) + fb*t*(2*t - 1) for t in ts]
                nodes = [a, m, b]
            ax.fill_between(xs, ys, 0, color=f"C{index}", alpha=0.25)
            ax.plot(xs, ys, color=f"C{index}", linestyle="--",
                    label="Модель для площади" if index == 0 else None)
            ax.scatter(nodes, [f(x) for x in nodes], color=f"C{index}", zorder=4,
                       label="Узлы формулы" if index == 0 else None)
            for edge in (a, b):
                ax.axvline(edge, color="0.6", linestyle=":", linewidth=0.8)
        ax.axhline(0, color="0.5", linewidth=0.8)

    return draw


def formatted(values):
    return ", ".join(f"{value:.9g}" for value in values)


def derivative(custom):
    xs, ys = points(custom, [-1, 0, 0.6, 1.5], [-1, 0, 0.216, 3.375])
    x = number(input("Точка дифференцирования: ")) if custom else 0.6
    order = int(input("Порядок производной: ")) if custom else 1
    value, weights = differentiate(xs, ys, x, order)
    print("Таблица:", list(zip(xs, ys)))
    scale = max(abs(node - x) for node in xs)
    nodes = [(node - x) / scale for node in xs]
    print(f"Ищем производную порядка {order} в x = {x:g}.")
    print(f"Нормируем узлы: t_i = (x_i - x) / s, s = {scale:.9g}.")
    print(f"Требуем точности на степенях k от 0 до {len(xs) - 1}.")
    print(f"sum(v_i*t_i^k) равна {order}! = {factorial(order)} при k = {order}, иначе 0.")
    print("Система для нормированных весов v_i [коэффициенты | правая часть]:")
    rows = [[f"{node**k:.9g}" for node in nodes] + [str(factorial(order) if k == order else 0)]
            for k in range(len(xs))]
    print_matrix(rows, bars=(len(xs),))
    print(f"Весовые коэффициенты w_i = v_i / s^{order}:", formatted(weights))
    print("Подстановка: " + " + ".join(f"({w:.9g}) * ({y:.9g})" for w, y in zip(weights, ys)))
    print(f"Производная порядка {order} при x = {x:g}: {value:.12g}")

    def draw_terms(ax):
        terms = [w * y for w, y in zip(weights, ys)]
        indices = range(len(xs))
        ax.bar(indices, terms, color=["C0" if term >= 0 else "C1" for term in terms])
        ax.set_xticks(list(indices), [f"{node:.5g}" for node in xs], rotation=30)
        ax.axhline(0, color="0.5", linewidth=0.8)

    panels = [(f"Сумма вкладов = {value:.6g}", "Узел x_i", "Вклад w_i * y_i", draw_terms)]
    if order == 1:
        interpolant, _ = newton_polynomial(xs, ys)
        y = interpolant(x)

        def draw(ax):
            samples = grid(xs[0], xs[-1])
            ax.plot(samples, [interpolant(t) for t in samples], label="Интерполянт Ньютона")
            ax.plot(samples, [y + value * (t - x) for t in samples], "--", label="Касательная")
            ax.scatter(xs, ys, color="black", label="Узлы", zorder=3)
            ax.scatter([x], [y], color="tab:red", zorder=4)

        panels.append((f"Наклон касательной = {value:.6g}", "x", "y", draw))
    show_plots("Производная через взвешенную сумму", panels, columns=len(panels))


TOPICS = {
    "6": ("Ньютон для системы нелинейных уравнений", system),
    "7": ("Половинное деление и уточнение корня", scalar),
    "8": ("Интерполяция и метод наименьших квадратов", approximate),
    "9": ("Интегрирование и оценки Рунге", quadratures),
    "10": ("Дифференцирование методом неопределённых коэффициентов", derivative),
}
