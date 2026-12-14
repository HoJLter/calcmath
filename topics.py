"""Консольный ввод и демонстрационные задачи."""

import re
from bisect import bisect_right
from functools import partial
from math import fsum, perm, prod

from approximation import cubic_spline, least_squares_basis, linear_interpolation, newton_polynomial, ordered_points
from differentiation import coefficient_system, differentiate
from integration import RULES, integrate, integrate_to_tolerance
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


def system(custom):
    if custom:
        n = int(input("Число уравнений: "))
        if n < 1:
            raise ValueError("Нужно хотя бы одно уравнение.")
        variables = tuple(f"x{i + 1}" for i in range(n))
        print("Переменные:", ", ".join(variables))
        formulas = [input(f"F{i + 1} = ").strip() for i in range(n)]
        partials = [[input(f"dF{i + 1}/d{name} = ").strip() for name in variables] for i in range(n)]
        start = vector(input("Начальное приближение: "), n)
    else:
        variables = ("x1", "x2")
        formulas = ["x1^2 + x2^2 - 5", "x1 - x2 - 1"]
        partials = [["2*x1", "2*x2"], ["1", "-1"]]
        start = [1.5, 0.5]
    functions = [expression(formula, variables) for formula in formulas]
    jacobian = [[expression(term, variables) for term in row] for row in partials]
    eps, steps = settings(custom)

    print("Исходная система")
    for i, formula in enumerate(formulas, 1):
        print(f"  F{i} = {formula} = 0")
    print(f"Начальное приближение: ({formatted(start)}).")
    print(f"Допуск: {eps:g}. Останавливаемся, когда наибольшая поправка по модулю <= допуску.")

    print("\nЧастные производные (строки F_i, столбцы по переменным)")
    print_matrix(partials, headers=[f"d/d{name}" for name in variables])
    print("На каждом шаге подставляем текущую точку. В уравнении для поправок")
    print("сумма произведений частных производных на Delta_x_j плюс F_i равна 0.")
    print("Переносим F_i вправо: правая часть системы равна -F_i.")

    summary = []
    variable_pattern = re.compile(r"\b(?:" + "|".join(variables) + r")\b")

    def trace(step, x, matrix, values, delta, updated):
        correction = max(map(abs, delta))
        summary.append([str(step), *(f"{v:.13g}" for v in updated), f"{correction:.9g}"])
        if step > 2:
            return

        coordinates = dict(zip(variables, x))

        def substitute(formula):
            return variable_pattern.sub(lambda match: f"({coordinates[match[0]]:.9g})", formula)

        print(f"\nШаг {step}. Текущая точка: ({formatted(x)}).")
        print("1. Считаем значения функций в этой точке.")
        for i, (formula, value) in enumerate(zip(formulas, values), 1):
            print(f"   F{i} = {substitute(formula)} = {value:.9g}")

        print("2. Считаем частные производные и записываем правую часть.")
        for i, (formulas_row, row, value) in enumerate(zip(partials, matrix, values), 1):
            derivatives = ", ".join(f"{substitute(term)} = {v:.9g}" for term, v in zip(formulas_row, row))
            rhs = 0.0 if value == 0 else -value
            print(f"   Строка {i}: {derivatives}; справа -F{i} = -({value:.9g}) = {rhs:.9g}.")
        rows = [[f"{(v or 0):.9g}" for v in (*row, -f_value)] for row, f_value in zip(matrix, values)]
        print_matrix(rows, headers=[f"Delta_{name}" for name in variables] + ["-F_i"], bars=(len(x),))

        print(f"3. Решаем систему для поправок. Delta_x = ({formatted(delta)}).")
        print("4. Прибавляем поправку к каждой координате.")
        for name, old, change, new in zip(variables, x, delta, updated):
            print(f"   {name}: {old:.12g} + ({change:.12g}) = {new:.12g}")
        comparison = "<=" if correction <= eps else ">"
        print(f"5. Проверяем допуск: max(abs(Delta_x_j)) = {correction:.9g} {comparison} {eps:g}.")

    try:
        answer, history = newton_system(functions, jacobian, start, eps, steps, trace=trace)
    finally:
        if summary:
            print("\nИтерации. В таблице приближения после шага, числа округлены для вывода.")
            print_matrix(summary, headers=["Шаг", *variables, "Макс. |поправка|"], bars=(len(variables) + 1,))

    if history and history[-1] <= eps:
        print(f"Остановка на шаге {len(history)}: {history[-1]:.9g} <= {eps:g}.")
    elif history:
        print(f"Остановка после шага {len(history)}: все F_i равны нулю.")
    else:
        print("Начальное приближение уже удовлетворяет системе.")
    print("Ответ:", ", ".join(f"{name} = {v:.13g}" for name, v in zip(variables, answer)))
    print("Проверка подстановкой: F = (" + formatted(f(*answer) for f in functions) + ").")


def scalar(custom, *, use_newton=False):
    formula = input("f(x) = ") if custom else "x^3-x-2"
    f = expression(formula)
    a, b = vector(input("Границы a b: "), 2) if custom else (1.0, 2.0)
    eps, steps = settings(custom)
    bisect_eps = number(input("Допуск половинного деления [0.001]: ") or "0.001") if custom else 0.001
    print(f"Условие: f(x) = {formula}, исходный отрезок [{a:g}; {b:g}].")
    print(f"1. Половинное деление. f(a) = {f(a):.9g}, f(b) = {f(b):.9g}.")
    print("Вычисляем середину c. Если f(c) = 0, корень найден. Иначе оставляем половину со сменой знака.")
    print(f"Делим отрезок пополам до abs(c_next - c) <= {bisect_eps:g} или точного нуля в узле.")

    def trace(step, left, right, mid, f_left, f_mid):
        if f_mid == 0:
            side = "найден точный корень"
        else:
            side = "берём правую половину" if (f_left < 0) == (f_mid < 0) else "берём левую половину"
        print(f"{step:2}. [{left:.9g}; {right:.9g}]  c = {mid:.9g}  f(c) = {f_mid:.9g}  -> {side}")

    lo, hi = bisect(f, a, b, bisect_eps, steps, trace=trace)
    print(f"После половинного деления: [{lo:.12g}; {hi:.12g}]")
    if lo == hi:
        print(f"Корень: {lo:.12g}. Половинное деление нашло точный ноль функции.")
        return

    start = lo / 2 + hi / 2
    if use_newton:
        print("\n2. Уточнение методом Ньютона")
        derivative_formula = input("f'(x) = ") if custom else "3*x^2 - 1"
        second_formula = input("f''(x) для выбора конца [Enter — середина отрезка]: ").strip() if custom else "6*x"
        derivative = expression(derivative_formula)
        print(f"   f'(x) = {derivative_formula}; x_next = x - f(x) / f'(x).")
        if second_formula:
            second = expression(second_formula)
            print(f"   Проверяем f(x) * f''(x) > 0 на концах; f''(x) = {second_formula}.")
            for end in (lo, hi):
                value = f(end) * second(end)
                print(f"   x = {end:.12g}, произведение = {value:.9g}.")
                if value > 0:
                    start = end
                    print(f"   Берём этот конец как x0 = {start:.12g}.")
                    break
            else:
                print("   На концах условие не выполнено. Начинаем с середины.")
        root, history = newton_root(f, derivative, start, eps, steps)
    else:
        print("\n2. Уточнение методом простой итерации")
        if custom:
            update_formula = input("Введи phi(x) из эквивалентного уравнения x = phi(x): ")
        else:
            update_formula = "(x + 2)^(1/3)"
            print("   Исходное уравнение: x^3 - x - 2 = 0.")
            print("   Прибавляем x + 2 к обеим частям: x^3 = x + 2.")
            print(f"   Берём кубический корень из обеих частей: x = {update_formula}.")
        update = expression(update_formula)
        print(f"   Считаем x_next = phi(x), где phi(x) = {update_formula}.")
        root, history = refine_root(f, update, start, eps, steps)
    print(f"Старт уточнения: x0 = {start:.12g}. Остановка: abs(x_next - x) <= {eps:g}.")
    for step, (old, new) in enumerate(zip(history, history[1:]), 1):
        if use_newton and f(old) == 0:
            substitution = f"{old:.12g} (f(x) = 0)"
        elif use_newton:
            substitution = f"{old:.12g} - ({f(old):.9g}) / ({derivative(old):.9g})"
        else:
            substitution = f"phi({old:.12g})"
        print(f"{step:2}. x_next = {substitution} = {new:.12g}; изменение = {abs(new - old):.9g}")
    print(f"Корень: {root:.12g}. Проверка подстановкой: f(x) = {f(root):.9g}.")
    change = abs(history[-1] - history[-2]) if len(history) > 1 else 0
    print(f"Итераций уточнения: {len(history) - 1}. Последнее изменение: {change:.3g}")


def approximate(custom, *, method=None):
    if custom:
        xs = vector(input("Узлы x через пробел: "))
        ys = vector(input("Значения y через пробел: "), len(xs))
        xs, ys = ordered_points(xs, ys)
    else:
        xs, ys = [0, 0.7, 1.5, 2.6, 4], [0, 0.8, 1, 0.4, -0.7]
    x = number(input("Точка вычисления x: ")) if custom else 1.2
    if not xs[0] <= x <= xs[-1]:
        raise ValueError("Точка вычисления должна лежать в пределах узлов.")
    print("Условие: вычислить значения в точке x =", f"{x:g}")
    print_matrix([[f"{i}", f"{node:.9g}", f"{value:.9g}"] for i, (node, value) in enumerate(zip(xs, ys))],
                 headers=["i", "x_i", "y_i"])
    if method is None:
        show_newton_polynomial(xs, ys, x)
        show_linear_interpolation(xs, ys, x)
        show_cubic_spline(xs, ys, x)
        show_least_squares(xs, ys, x, custom=custom)
    elif method is show_least_squares:
        method(xs, ys, x, custom=custom)
    else:
        method(xs, ys, x)


def show_newton_polynomial(xs, ys, x):
    differences = []
    newton, divided = newton_polynomial(xs, ys, trace=lambda k, row: differences.append((k, row)))
    print("\nИнтерполяционный многочлен Ньютона для неравноотстоящих узлов")
    print("f[x_i,...,x_j] = (f[x_(i+1),...,x_j] - f[x_i,...,x_(j-1)]) / (x_j - x_i).")
    print(f"Первая разность: ({ys[1]:g} - ({ys[0]:g})) / ({xs[1]:g} - ({xs[0]:g})) = {divided[1]:.9g}")
    columns = [ys, *(row for _, row in differences)]
    print("Таблица разделённых разностей. Коэффициенты многочлена — в первой строке.")
    print_matrix([[str(i), f"{node:.9g}", *(f"{col[i]:.9g}" if i < len(col) else "" for col in columns)]
                  for i, node in enumerate(xs)],
                 headers=["i", "x_i", "f[x_i]", *(f"Порядок {k}" for k, _ in differences)])
    if len(xs) > 2:
        first = columns[1]
        print(f"Разность 2-го порядка: ({first[1]:.9g} - ({first[0]:.9g})) / "
              f"({xs[2]:g} - ({xs[0]:g})) = {divided[2]:.9g}.")
    terms = [f"({c:.9g})" + "".join(f" * (x - ({node:g}))" for node in xs[:k])
             for k, c in enumerate(divided)]
    print("P(x) = " + "\n     + ".join(terms))
    products = [c * prod(x - node for node in xs[:k]) for k, c in enumerate(divided)]
    print(f"P({x:g}) = " + " + ".join(f"({v:.9g})" for v in products) + f" = {newton(x):.10g}")


def show_linear_interpolation(xs, ys, x):
    linear, lines = linear_interpolation(xs, ys)
    i = min(bisect_right(xs, x) - 1, len(xs) - 2)
    left, right = xs[i:i+2]
    y_left, y_right = ys[i:i+2]
    k = lines[i][1]
    b = y_left - k * left

    print("\n1. Выбираем два соседних узла")
    print(f"   {left:g} <= {x:g} <= {right:g}, поэтому берём [{left:g}; {right:g}].")
    print(f"   Левый узел: ({left:g}; {y_left:g}). Правый узел: ({right:g}; {y_right:g}).")

    print("\n2. Составляем уравнение прямой S(x) = k * x + b")
    print("   Наклон — изменение y, делённое на изменение x.")
    print(f"   k = ({y_right:g} - ({y_left:g})) / ({right:g} - ({left:g})) = {k:.9g}.")
    print(f"   Из условия S({left:g}) = {y_left:g} получаем b = {y_left:g} - ({k:.9g}) * ({left:g}) = {b:.9g}.")
    print(f"   На выбранном отрезке S(x) = ({k:.9g}) * x + ({b:.9g}).")

    print(f"\n3. Подставляем x = {x:g}")
    print(f"   S({x:g}) = ({k:.9g}) * ({x:g}) + ({b:.9g}) = {linear(x):.10g}.")


def show_cubic_spline(xs, ys, x):
    spline_rows = []
    spline, pieces = cubic_spline(xs, ys, trace=lambda *row: spline_rows.append(row))
    n = len(xs) - 1
    i = min(bisect_right(xs, x) - 1, n - 1)
    left, right = xs[i:i+2]
    c_values = [0, *(2 * piece[2] for piece in pieces)]

    print("\n1. Находим вторые производные в узлах")
    print(f"   На концах c_0 = c_{n} = 0 (натуральный сплайн).")
    if spline_rows:
        h1, h2 = xs[1] - xs[0], xs[2] - xs[1]
        print(f"   Первые два шага: h_1 = {h1:.8g}, h_2 = {h2:.8g}.")
        print(f"   Правая часть первой строки: 6 * (({ys[2]:g} - ({ys[1]:g})) / {h2:.8g}"
              f" - ({ys[1]:g} - ({ys[0]:g})) / {h1:.8g}) = {spline_rows[0][-1]:.8g}.")
        print("   Система (25) обеспечивает гладкий стык соседних кубиков.")
        rows = []
        for j, low, main, high, rhs in spline_rows:
            terms = {j - 1: low, j: main, j + 1: high}
            if n <= 9:
                rows.append([*(f"{terms.get(k, 0):.8g}" for k in range(1, n)), f"{rhs:.8g}"])
            else:
                lhs = " + ".join(f"{v:.8g}*c_{k}" for k, v in terms.items() if 0 < k < n)
                print(f"   {lhs} = {rhs:.8g}")
        if rows:
            print_matrix(rows, headers=[*(f"c_{j}" for j in range(1, n)), "Правая часть"], bars=(n - 1,))
        print("   После решения:", ", ".join(f"c_{j} = {v:.8g}" for j, v in enumerate(c_values[1:-1], 1)))
    else:
        print("   Внутренних узлов нет, поэтому остаются только два нулевых значения c.")

    print("\n2. Строим свой кубик на каждом отрезке")
    print("   S_i(x) = a_i + b_i*t + c_i*t^2/2 + d_i*t^3/6, где t = x - правый узел.")
    print("   a_i берём из таблицы y, c_i — из системы. d_i — разность соседних c, делённая на длину отрезка.")
    print("   b_i находим из условия, что кубик проходит через левый узел.")
    print_matrix([[f"[{xs[j]:g}; {xs[j+1]:g}]", *(f"{v:.8g}" for v in (a, b, 2*c, 6*d))]
                  for j, (a, b, c, d) in enumerate(pieces)],
                 headers=["Отрезок", "a_i", "b_i", "c_i", "d_i"], bars=(1,))

    print(f"\n3. Подставляем x = {x:g}")
    a, b, c_half, d_sixth = pieces[i]
    t = x - right
    print(f"   {x:g} лежит на [{left:g}; {right:g}]. Берём строку этого отрезка.")
    print(f"   t = {x:g} - ({right:g}) = {t:.8g}.")
    print(f"   S({x:g}) = {a:.8g} + ({b:.8g})*({t:.8g})")
    print(f"          + ({2*c_half:.8g})*({t:.8g})^2/2 + ({6*d_sixth:.8g})*({t:.8g})^3/6.")
    print(f"   Ответ: S({x:g}) = {spline(x):.10g}.")


def show_least_squares(xs, ys, x, *, custom):
    basis = input("Функции phi для МНК через ; [Enter — 1; x; x^2]: ").strip() if custom else ""
    formulas = [part.strip() for part in (basis or "1; x; x^2").split(";")]
    if not basis and len(xs) == 2:
        formulas = formulas[:2]
    functions = [expression(formula) for formula in formulas]
    basis_values = []
    fit, coefficients, matrix, rhs = least_squares_basis(xs, ys, functions, trace=basis_values.extend)
    print("\n1. Выбираем вид приближающей функции")
    symbols = ["" if formula == "1" else f"*({formula})" for formula in formulas]
    print("   phi(x) = " + " + ".join(f"a_{j}{symbol}" for j, symbol in enumerate(symbols)))
    print("   В каждом узле отклонение r_i = phi(x_i) - y_i.")
    print("   Подбираем коэффициенты так, чтобы сумма квадратов S = sum(r_i^2) была минимальной.")

    print("\n2. Выписываем условия минимума")
    print("   Для каждого a_j приравниваем производную S по a_j к нулю.")
    print("   Производная r_i^2 по a_j равна 2 * r_i * phi_j(x_i). Делим уравнение на 2:")
    for j, formula in enumerate(formulas):
        at_node = re.sub(r"\bx\b", "x_i", formula)
        term = "r_i" if formula == "1" else f"r_i * ({at_node})"
        print(f"   Для a_{j}: sum_i({term}) = 0.")

    print("\n3. Подставляем данные и решаем систему")
    print("   В каждое условие подставляем r_i = phi(x_i) - y_i.")
    print("   При a_k собираем сумму произведений phi_j(x_i) * phi_k(x_i), вправо переносим сумму y_i * phi_j(x_i).")
    print_matrix([[f"{node:.8g}", f"{y:.8g}", *(f"{v:.8g}" for v in row)]
                  for node, y, row in zip(xs, ys, zip(*basis_values))],
                 headers=["x_i", "y_i", *formulas], bars=(2,))
    print("   Например, для первого уравнения:")

    def example_sum(values):
        pieces = [f"({v:.8g})" for v in values[:6]]
        if len(values) > 6:
            pieces.append("...")
        return " + ".join(pieces)

    first_basis = basis_values[0]
    for k, column in enumerate(basis_values[:3]):
        products = [a * b for a, b in zip(first_basis, column)]
        print(f"   При a_{k}: {example_sum(products)} = {matrix[0][k]:.8g}.")
    print(f"   Правая часть: {example_sum([y * v for y, v in zip(ys, first_basis)])} = {rhs[0]:.8g}.")
    first_equation = " + ".join(f"({v:.8g}) * a_{k}" for k, v in enumerate(matrix[0]))
    print(f"   Первое уравнение: {first_equation} = {rhs[0]:.8g}.")
    print("   Для остальных строк повторяем расчёт с phi_1, phi_2 и так далее.")
    print("   Расширенная матрица:")
    print_matrix([[f"{v:.9g}" for v in (*row, target)] for row, target in zip(matrix, rhs)],
                 headers=[*(f"a_{j}" for j in range(len(functions))), "b"], bars=(len(functions),))
    print("   Решение:", ", ".join(f"a_{j} = {a:.9g}" for j, a in enumerate(coefficients)))

    print(f"\n4. Считаем значение в точке x = {x:g}")
    terms = [f"({a:.9g}){symbol}" for a, symbol in zip(coefficients, symbols)]
    print("   Полученная функция: phi(x) = " + " + ".join(terms))
    values_at_x = [f"({a:.9g}) * ({phi(x):.9g})" for a, phi in zip(coefficients, functions)]
    print(f"   phi({x:g}) = " + " + ".join(values_at_x) + f" = {fit(x):.10g}.")

    print("\n5. Проверяем, насколько кривая близка к исходным точкам")
    fitted = [fit(node) for node in xs]
    errors = [p - y for p, y in zip(fitted, ys)]
    print_matrix([[f"{node:.8g}", f"{y:.8g}", f"{p:.8g}", f"{r:.8g}", f"{r**2:.8g}"]
                  for node, y, p, r in zip(xs, ys, fitted, errors)],
                 headers=["x_i", "y_i", "phi(x_i)", "Отклонение r_i", "Квадрат r_i^2"], bars=(3,))
    print(f"   Сумма квадратов S = {fsum(v**2 for v in errors):.9g}.")


def quadratures(custom, *, method=None):
    formula = input("f(x) = ") if custom else "exp(x)"
    f = expression(formula)
    a, b = vector(input("Границы a b: "), 2) if custom else (0.0, 1.0)
    partition = input("Число частичных отрезков или eps=0.001: ").strip() if custom else "4"
    eps = number(partition.split("=", 1)[1]) if partition.startswith("eps=") else None
    n = int(partition) if eps is None else None
    if n is not None and not 1 <= n <= 10000:
        raise ValueError("Введите от 1 до 10000 частичных отрезков.")
    print(f"f(x) = {formula}, [{a:g}; {b:g}]")
    if eps is not None:
        print(f"Выбираем h по условию (18): оценка на [x_(i-1); x_i] <= {eps:g} * h_i / (b - a).")
    midpoint_rule, trapezoid_rule, _ = RULES
    formulas = dict(zip(RULES, ("h * f(c)",
                                "h * (f(левый край) + f(правый край)) / 2",
                                "h * (f(левый край) + 4 * f(c) + f(правый край)) / 6")))

    def show_interval(rule, label, left, right):
        h = right - left
        center = left + h / 2
        if rule == midpoint_rule:
            nodes = (center,)
        elif rule == trapezoid_rule:
            nodes = (left, right)
        else:
            nodes = (left, center, right)

        samples = {x: f(x) for x in nodes}
        print(f"   {label} [{left:.9g}; {right:.9g}], ширина = {h:.9g}")
        print("   " + ", ".join(f"f({x:.9g}) = {samples[x]:.9g}" for x in nodes))
        if rule == midpoint_rule:
            formula = f"{h:.9g} * ({samples[center]:.9g})"
        elif rule == trapezoid_rule:
            formula = f"{h:.9g} * ({samples[left]:.9g} + {samples[right]:.9g}) / 2"
        else:
            formula = f"{h:.9g} * ({samples[left]:.9g} + 4 * ({samples[center]:.9g}) + {samples[right]:.9g}) / 6"
        quadrature, _ = RULES[rule]
        result = quadrature(samples.__getitem__, left, right)
        print(f"   {formula} = {result:.9g}")
        return result

    for rule in RULES if method is None else (method,):
        if eps is None:
            value, error, panels = integrate(f, a, b, n, rule)
        else:
            value, error, panels = integrate_to_tolerance(f, a, b, eps, rule)
        if method is None:
            print(f"\n{rule}")
        print(f"Отрезок [{a:g}; {b:g}]. Число частей: {len(panels)}. Шаг h = {(b - a) / len(panels):.9g}.")
        print(f"Формула на одном отрезке: {formulas[rule]}.")
        if rule != trapezoid_rule:
            print("c — середина отрезка.")
        coarse = fsum(panel.coarse for panel in panels)
        _, order = RULES[rule]
        first = panels[0]
        center = first.left + (first.right - first.left) / 2

        print("\n1. Считаем на первом отрезке целиком (шаг h)")
        show_interval(rule, "Весь отрезок", first.left, first.right)

        print(f"\n2. Делим его в точке {center:.9g} (шаг h/2)")
        left_result = show_interval(rule, "Левая половина", first.left, center)
        right_result = show_interval(rule, "Правая половина", center, first.right)
        print(f"   Складываем: {left_result:.9g} + {right_result:.9g} = {first.fine:.9g}.")

        print("\n3. Оцениваем погрешность на первом отрезке по формуле Рунге")
        print(f"   Разность по модулю = abs({first.fine:.9g} - ({first.coarse:.9g})) = {abs(first.fine - first.coarse):.9g}.")
        print(f"   По лекции m = {order}, делим на 2^{order} - 1 = {2**order - 1}.")
        print(f"   Оценка Рунге = {first.error:.9g}.")

        print("\n4. Повторяем расчёт для каждого отрезка")
        rows = []
        for i, panel in enumerate(panels):
            if 8 <= i < len(panels) - 1:
                if i == 8:
                    rows.append([f"... ещё {len(panels) - 9} ...", "", "", ""])
                continue
            interval = f"[{panel.left:.6g}; {panel.right:.6g}]"
            rows.append([interval, f"{panel.coarse:.9g}", f"{panel.fine:.9g}", f"{panel.error:.6g}"])
        print_matrix(rows, headers=["Отрезок", "При шаге h", "При шаге h/2", "Оценка Рунге"], bars=(1, 2, 3))

        print("\nИтог по всем отрезкам")
        print(f"   Интеграл при h   ≈ {coarse:.11g}")
        print(f"   Интеграл при h/2 ≈ {value:.11g}")
        print(f"   Сумма оценок Рунге = {error:.6g}")


def formatted(values):
    return ", ".join(f"{value:.9g}" for value in values)


def derivative(custom):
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
            xs = vector(input("Узлы x через пробел: "))
            ys = vector(input("Значения y через пробел: "), len(xs))
            xs, ys = map(list, zip(*sorted(zip(xs, ys))))
    else:
        xs = [-1, 0, 0.6, 1.5]
        function, exact = expression("x^3"), expression("3*x^2")
        ys = [function(node) for node in xs]
    x = number(input("Точка дифференцирования: ")) if custom else 0.6
    order = int(input("Порядок производной: ")) if custom else 1
    matrix, rhs = coefficient_system(xs, x, order)
    print("x_i:   ", formatted(xs))
    print("U(x_i):", formatted(ys))
    print(f"Ищем U^({order})(x*) при x* = {x:g}.")
    print(f"\n1. Записываем формулу: U^({order})(x*) ≈ C0 * U(x0) + ... + C{len(xs)-1} * U(x{len(xs)-1}).")
    print("\n2. Производные пробных функций")
    print(f"В последнем столбце подставляем x* = {x:g}. Первый узел x0 = {xs[0]:g}.")

    def power(k):
        if k == 0:
            return "1"
        if k == 1:
            return "x - x0"
        return f"(x - x0)^{k}"

    derivative_rows = []
    for k, target in enumerate(rhs):
        if k < order:
            derivative_formula = "0"
        else:
            multiplier = perm(k, order)
            exponent = k - order
            if exponent == 0:
                derivative_formula = str(multiplier)
            else:
                factor = "(x - x0)" if exponent == 1 else power(exponent)
                derivative_formula = f"{multiplier} * {factor}"
        derivative_rows.append([power(k), derivative_formula, f"{target:.9g}"])
    print_matrix(derivative_rows, headers=["U(x)", f"U^({order})(x)", f"U^({order})(x*)"], bars=(1, 2))

    print("\n3. Собираем расширенную матрицу [A | b]")
    print("Под C_i ставим значение пробной функции в узле x_i, в b — её производную в x*.")
    k = min(order + 1, len(xs) - 1)
    example = derivative_rows[k]
    substituted = example[1].replace("x - x0", f"{x:g} - ({xs[0]:g})")
    target = example[2]
    if k > order:
        target = f"{substituted} = {target}"
    print(f"Например, для U(x) = {example[0]}: строка A = [{formatted(matrix[k])}], b = {target}.")
    headers = [f"C{i}" for i in range(len(xs))] + ["b"]
    rows = [[f"{v:.9g}" for v in (*row, target)] for row, target in zip(matrix, rhs)]
    print_matrix(rows, headers=headers, bars=(len(xs),))

    value, coefficients = differentiate(xs, ys, x, order)
    print("\nКоэффициенты C_i:", formatted(coefficients))
    print("\n4. Подставляем исходные значения U(x_i): " +
          " + ".join(f"({c:.9g}) * ({y:.9g})" for c, y in zip(coefficients, ys)))
    print(f"Ответ: U^({order})({x:g}) ≈ {value:.12g}")
    if order == 1 and exact is not None:
        print(f"Проверка по аналитической производной: U'({x:g}) = {exact(x):.12g}.")


TOPICS = {
    "6": ("Ньютон для системы нелинейных уравнений", system),
    "11": ("Половинное деление с уточнением простой итерацией", scalar),
    "7": ("Половинное деление с уточнением методом Ньютона", partial(scalar, use_newton=True)),
    "8": ("Интерполяция и метод наименьших квадратов", approximate),
    "3.1": ("Многочлен Ньютона для неравноотстоящих узлов", partial(approximate, method=show_newton_polynomial)),
    "3.2": ("Кусочно-линейная интерполяция", partial(approximate, method=show_linear_interpolation)),
    "3.3": ("Кубический сплайн", partial(approximate, method=show_cubic_spline)),
    "3.4": ("Метод наименьших квадратов", partial(approximate, method=show_least_squares)),
    "9": ("Интегрирование и оценки Рунге", quadratures),
    **{f"4.{i}": (f"{rule}. Оценка Рунге", partial(quadratures, method=rule))
       for i, rule in enumerate(RULES, 1)},
    "10": ("Дифференцирование методом неопределённых коэффициентов", derivative),
}
