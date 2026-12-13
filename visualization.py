"""Последовательные иллюстрации по данным вычислительных методов."""

from contextlib import contextmanager
from math import fsum, nan

LIMIT = 4
BLUE, GREEN, RED, GRAY = "tab:blue", "tab:green", "tab:red", "0.5"


def grid(a, b, count=201):
    return [a + (b - a) * (i / (count - 1)) for i in range(count - 1)] + [b]


def sample(f, *args):
    try:
        return f(*args)
    except (ArithmeticError, ValueError):
        return nan


@contextmanager
def frame(title, xlabel="x", ylabel="y"):
    from matplotlib import pyplot as plt

    figure, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    try:
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=0.18)
        yield ax
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="best")
        plt.show(block=True)
    finally:
        plt.close(figure)


def curve(ax, f, a, b, **style):
    xs = grid(a, b)
    ax.plot(xs, [sample(f, x) for x in xs], **style)


def limits(values):
    a, b = min(values), max(values)
    pad = max((b - a) * 0.15, max(abs(a), abs(b)) * 1e-14)
    return (a - pad, b + pad) if pad else (-1, 1)


def mark(ax, x, y, label, color=BLUE):
    ax.scatter([x], [y], color=color, zorder=5)
    ax.annotate(label, (x, y), xytext=(5, 7), textcoords="offset points")


def bisection(f, a, b, trace, result):
    def base(ax, left, right):
        curve(ax, f, left, right, color=BLUE, label="f(x)")
        ax.axhline(0, color=GRAY)
        for x, name in ((left, "a"), (right, "b")):
            value = f(x)
            ax.axvline(x, color=GRAY, linestyle=":")
            mark(ax, x, value, f"f({name}) = {value:.5g}")

    signs = "Противоположные знаки" if f(a) and f(b) else "Корень на границе"
    with frame(f"Шаг 0. Исходный отрезок — {signs}") as ax:
        base(ax, a, b)

    for step, left, right, mid, fa, fm in trace[:LIMIT]:
        if fm == 0:
            action = "В середине точный корень"
        elif (fa < 0) == (fm < 0):
            action = "f(a) и f(c) одного знака — оставляем правую половину"
        else:
            action = "f(a) и f(c) разных знаков — оставляем левую половину"
        with frame(f"Шаг {step}. Делим отрезок пополам") as ax:
            base(ax, left, right)
            if fm != 0:
                keep_left = (fa < 0) != (fm < 0)
                for index, (l, r) in enumerate(((left, mid), (mid, right))):
                    keep = (index == 0) == keep_left
                    ax.axvspan(l, r, color=GREEN if keep else RED, alpha=0.18,
                               label="Оставляем" if keep else "Отбрасываем")
            ax.axvline(mid, color=GRAY, linestyle="--")
            mark(ax, mid, fm, f"f(c) = {fm:.5g}", GREEN)
            ax.set_xlabel(f"c = (a + b) / 2 = {mid:.8g}\n{action}")

    lo, hi = result
    root = lo / 2 + hi / 2
    with frame(f"Итог после {len(trace)} делений. Ошибка по x не больше {(hi-lo)/2:.3g}") as ax:
        left, right = (lo, hi) if lo != hi else (a, b)
        curve(ax, f, left, right, color=BLUE)
        ax.axhline(0, color=GRAY)
        ax.axvspan(lo, hi, color=GREEN, alpha=0.18)
        mark(ax, root, f(root), f"x = {root:.9g}", GREEN)


def refinement(f, history, *, derivative=None, update=None):
    method = "Ньютон" if derivative is not None else "Простая итерация"
    span = limits(history[:LIMIT + 1])
    for step, (old, new) in enumerate(zip(history[:LIMIT], history[1:LIMIT + 1]), 1):
        action = "строим касательную" if derivative is not None else "переходим к новому приближению"
        with frame(f"{method}. Шаг {step} — {action}") as ax:
            if derivative is not None:
                left, right = limits((old, new))
                fx = f(old)
                curve(ax, f, left, right, color=BLUE, label="f(x)")
                ax.axhline(0, color=GRAY)
                ax.vlines(old, 0, fx, color=GRAY, linestyle=":")
                ax.axline((old, fx), slope=derivative(old), color=RED, linestyle="--", label="Касательная")
                ax.set_xlim(left, right)
                mark(ax, old, fx, f"f(x{step-1})")
                mark(ax, new, 0, f"x{step}", GREEN)
            else:
                left, right = span
                ax.plot([left, right], [left, right], "--", color=GRAY, label="y = x")
                curve(ax, update, left, right, color=BLUE, label="y = phi(x)")
                for index, (a, b) in enumerate(zip(history[:step], history[1:step + 1]), 1):
                    ax.plot([a, a, b], [a, b, b], color=RED, alpha=1 if index == step else 0.32)
                mark(ax, history[0], history[0], "x0")
                mark(ax, new, new, f"x{step}", GREEN)

    last = history[-1]
    left, right = limits(history[-2:] if len(history) > 1 else [last])
    change = abs(history[-1] - history[-2]) if len(history) > 1 else 0
    with frame(f"{method}. Итог после {len(history)-1} шагов. Изменение x: {change:.3g}") as ax:
        if update is not None:
            ax.plot([left, right], [left, right], "--", color=GRAY, label="y = x")
            curve(ax, update, left, right, color=BLUE, label="y = phi(x)")
            mark(ax, last, last, f"x = {last:.10g}", GREEN)
        else:
            ax.axhline(0, color=GRAY)
            curve(ax, f, left, right, color=BLUE)
            mark(ax, last, f(last), f"x = {last:.10g}", GREEN)


def arrow(ax, old, new, color=GREEN):
    ax.annotate("", xy=new, xytext=old, arrowprops={"arrowstyle": "->", "color": color, "lw": 2})


def system_newton(functions, start, steps, answer, count):
    if len(start) != 2:
        return

    def levels(ax, points):
        left, right = limits([p[0] for p in points])
        bottom, top = limits([p[1] for p in points])
        xs, ys = grid(left, right, 101), grid(bottom, top, 101)
        for i, f in enumerate(functions, 1):
            color = f"C{i-1}"
            ax.contour(xs, ys, [[sample(f, x, y) for x in xs] for y in ys], levels=[0], colors=[color])
            ax.plot([], [], color=color, label=f"f{i}(x, y) = 0")
        ax.set(xlim=(left, right), ylim=(bottom, top))

    for number, old, jacobian, new in steps:
        with frame(f"Ньютон для системы. Шаг {number} — пересекаем прямые") as ax:
            levels(ax, [old, new, answer])
            for i, (a, b) in enumerate(jacobian, 1):
                style = {"color": f"C{i-1}", "linestyle": "--", "label": f"Прямая по частным производным f{i}"}
                if b == 0:
                    ax.axvline(new[0], **style)
                else:
                    ax.axline(new, slope=-a/b, **style)
            mark(ax, *old, f"Приближение {number-1}")
            mark(ax, *new, f"Приближение {number}", GREEN)
            arrow(ax, old, new)

    with frame(f"Ньютон для системы. Решение после {count} шагов") as ax:
        levels(ax, [start, answer])
        mark(ax, *answer, f"({answer[0]:.8g}; {answer[1]:.8g})", GREEN)


def linear_iterations(a, b, start, steps, answer, count, seidel):
    method = "Зейдель" if seidel else "Якоби"
    a = [[float(v) for v in row] for row in a]
    b = list(map(float, b))

    def lines(ax, points):
        left, right = limits([p[0] for p in points])
        bottom, top = limits([p[1] for p in points])
        for i, ((u, v), w) in enumerate(zip(a, b), 1):
            style = {"color": f"C{i-1}", "label": f"Уравнение {i}"}
            if v:
                ax.axline((0, w/v), slope=-u/v, **style)
            else:
                ax.axvline(w/u, **style)
        ax.set(xlim=(left, right), ylim=(bottom, top))

    for number, old, new in steps:
        first = (new[0], old[1])
        second = (new[0] if seidel else old[0], new[1])
        action = "используем новый x" if seidel else "используем старые x и y"
        with frame(f"{method}. Шаг {number} — {action}") as ax:
            lines(ax, [old, new, first, second])
            mark(ax, *old, "Старое приближение")
            arrow(ax, old, first, BLUE)
            arrow(ax, first if seidel else old, second, RED)
            if not seidel:
                ax.plot([first[0], new[0], second[0]], [first[1], new[1], second[1]],
                        ":", color=GRAY, label="Собираем новое приближение")
            mark(ax, *new, "Новое приближение", GREEN)

    with frame(f"{method}. Итог после {count} шагов") as ax:
        lines(ax, [start, answer])
        mark(ax, *answer, f"({answer[0]:.6g}; {answer[1]:.6g})", GREEN)


def interpolation(xs, ys, x, selected, models, divided, pieces):
    def nodes(ax):
        ax.scatter(xs, ys, color=GRAY, label="Исходные узлы", zorder=4)

    def prefix(t, count):
        value = divided[count - 1]
        for i in reversed(range(count - 1)):
            value = divided[i] + (t - xs[i]) * value
        return value

    def result(ax, model):
        value = model(x)
        ax.axvline(x, linestyle=":", color=GRAY)
        ax.axhline(value, linestyle=":", color=GRAY)
        mark(ax, x, value, f"({x:.5g}; {value:.6g})", GREEN)

    with frame("Шаг 0. Исходные узлы интерполяции") as ax:
        nodes(ax)
    for count in range(2, len(xs) + 1):
        with frame(f"Ньютон. Шаг {count-1} — добавляем узел {count}") as ax:
            nodes(ax)
            curve(ax, lambda t: prefix(t, count - 1), xs[0], xs[count - 2],
                  color=GRAY, linestyle="--", label="Предыдущий многочлен")
            curve(ax, lambda t: prefix(t, count), xs[0], xs[count - 1], color=BLUE, label="Новый многочлен")
            mark(ax, xs[count - 1], ys[count - 1], "Новый узел", GREEN)
            if count == len(xs):
                result(ax, models["Ньютон"])

    with frame("Линейная интерполяция. Шаг 0 — исходные узлы") as ax:
        nodes(ax)
    for i in range(len(xs) - 1):
        with frame(f"Линейная интерполяция. Шаг {i+1} — соединяем соседние узлы") as ax:
            nodes(ax)
            if i:
                ax.plot(xs[:i+1], ys[:i+1], color=BLUE)
            ax.plot(xs[i:i+2], ys[i:i+2], color=GREEN, linewidth=3)
    with frame("Линейная интерполяция. Значение на выбранном отрезке") as ax:
        nodes(ax)
        ax.plot(xs, ys, color=BLUE)
        ax.axvspan(xs[selected], xs[selected+1], color=GREEN, alpha=0.16)
        result(ax, models["Линейная"])

    with frame("Кубический сплайн. Шаг 0 — исходные узлы") as ax:
        nodes(ax)
    for i in range(len(pieces)):
        with frame(f"Кубический сплайн. Шаг {i+1} — строим участок и стыкуем") as ax:
            nodes(ax)
            for k in range(i + 1):
                curve(ax, models["Сплайн"], xs[k], xs[k+1], color=GREEN if k == i else BLUE)
            if i:
                tangent_length = 0.4 * min(xs[i] - xs[i-1], xs[i+1] - xs[i])
                slope = pieces[i-1][1]  # первая производная предыдущего кубика в его правом узле
                ends = [xs[i] - tangent_length, xs[i] + tangent_length]
                ax.plot(ends, [ys[i] + slope*(t-xs[i]) for t in ends],
                        "--", color=RED, label="Общая касательная")
                mark(ax, xs[i], ys[i], "Стык", RED)
    with frame("Кубический сплайн. Итоговая кривая") as ax:
        nodes(ax)
        curve(ax, models["Сплайн"], xs[0], xs[-1], color=BLUE)
        result(ax, models["Сплайн"])

    with frame("Метод наименьших квадратов. Исходные точки") as ax:
        nodes(ax)
    model = models["МНК"]
    fitted = [model(t) for t in xs]
    with frame(f"Метод наименьших квадратов. Сумма квадратов = {fsum((a-b)**2 for a,b in zip(ys,fitted)):.6g}") as ax:
        nodes(ax)
        curve(ax, model, xs[0], xs[-1], color=BLUE, label="Аппроксимация")
        ax.vlines(xs, ys, fitted, color=RED, linestyle="--", label="Отклонения")


def quadrature(f, rule, panels):
    shown = panels[:8]
    left, right = shown[0].left, shown[-1].right
    edges = [panel.left for panel in shown] + [right]
    zoom = " (начало отрезка)" if len(shown) < len(panels) else ""

    def base(ax):
        curve(ax, f, left, right, color=GRAY, label="f(x)")
        ax.axhline(0, color=GRAY)
        for edge in edges:
            ax.axvline(edge, color=GRAY, alpha=0.25, linestyle=":")

    def area(ax, a, b, color):
        m = a + (b - a) / 2
        fa, fm, fb = f(a), f(m), f(b)
        if rule == "Прямоугольники (средние)":
            xs, ys, nodes, heights = [a, b], [fm, fm], [m], [fm]
        elif rule == "Трапеции":
            xs, ys, nodes, heights = [a, b], [fa, fb], [a, b], [fa, fb]
        else:
            xs = grid(a, b, 41)
            ts = [(x-a)/(b-a) for x in xs]
            ys = [fa*(1-t)*(1-2*t) + 4*fm*t*(1-t) + fb*t*(2*t-1) for t in ts]
            nodes, heights = [a, m, b], [fa, fm, fb]
        ax.fill_between(xs, 0, ys, color=color, alpha=0.22)
        ax.plot(xs, ys, color=color, linewidth=1.4)
        ax.scatter(nodes, heights, color=color, s=16)

    with frame(f"{rule}. Шаг 0 — разбиваем область интегрирования{zoom}") as ax:
        base(ax)
    for i in range(min(len(panels), LIMIT)):
        with frame(f"{rule}. Шаг {i+1} — добавляем площадь участка") as ax:
            base(ax)
            for k, panel in enumerate(panels[:i+1]):
                area(ax, panel.left, panel.right, GREEN if k == i else BLUE)

    for split in (False, True):
        values = [panel.fine if split else panel.coarse for panel in panels]
        label = "h/2" if split else "h"
        with frame(f"{rule}. Шаг {label}, интеграл = {fsum(values):.8g}{zoom}") as ax:
            base(ax)
            for panel in shown:
                if split:
                    mid = panel.left + (panel.right - panel.left) / 2
                    area(ax, panel.left, mid, BLUE)
                    area(ax, mid, panel.right, GREEN)
                else:
                    area(ax, panel.left, panel.right, BLUE)
    with frame(f"{rule}. Сумма оценок Рунге = {fsum(panel.error for panel in panels):.6g}",
               "Частичный отрезок", "Оценка погрешности") as ax:
        ax.bar(range(1, len(panels)+1), [panel.error for panel in panels], color=BLUE)


def differentiation(xs, ys, x, order, coefficients, value, model, *, function=None, exact=None):
    left, right = xs[0], xs[-1]

    def nodes(ax):
        curve(ax, function or model, left, right, color=BLUE,
              label="Исходная функция" if function else "Интерполянт табличных данных")
        ax.scatter(xs, ys, color=BLUE, zorder=4, label="Узлы")
        ax.axvline(x, linestyle=":", color=GRAY, label=f"Точка x = {x:g}")

    with frame("Дифференцирование. Шаг 1 — выбираем узлы и точку") as ax:
        nodes(ax)
        for a, b in zip(xs, xs[1:]):
            ax.text(a/2 + b/2, 0.03, f"{b-a:.4g}", transform=ax.get_xaxis_transform(), ha="center")
        ax.set_xlabel("x  (подписаны расстояния между узлами)")

    with frame("Дифференцирование. Шаг 2 — коэффициенты при U(x_i)") as ax:
        nodes(ax)
        for i, (t, y, weight) in enumerate(zip(xs, ys, coefficients)):
            ax.annotate(f"C{i} = {weight:.5g}", (t, y), xytext=(0, 10 + (i % 2)*12),
                        textcoords="offset points", ha="center")

    with frame(f"Дифференцирование. Итог порядка {order}: {value:.8g}",
               "x" if order == 1 else "Номер узла", "y" if order == 1 else "C_i * U(x_i)") as ax:
        if order == 1:
            nodes(ax)
            y = (function or model)(x)
            ax.axline((x, y), slope=value, color=GREEN, linestyle="--", label="Приближённая касательная")
            if exact is not None:
                ax.axline((x, y), slope=exact(x), color=RED, linestyle=":", label="Точная касательная")
            mark(ax, x, y, "Точка дифференцирования", GREEN)
        else:
            ax.bar(range(len(xs)), [w*y for w, y in zip(coefficients, ys)], color=BLUE)
