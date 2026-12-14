"""Консольный ввод и демонстрационные задачи."""

import re
from math import perm

from differentiation import coefficient_system, differentiate
from linear import print_matrix
from nonlinear import bisect, newton_system, refine_root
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


def scalar(custom):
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
    start = lo / 2 + hi / 2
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
        print(f"{step:2}. x_next = phi({old:.12g}) = {new:.12g}; изменение = {abs(new - old):.9g}")
    print(f"Корень: {root:.12g}. Проверка подстановкой: f(x) = {f(root):.9g}.")
    change = abs(history[-1] - history[-2]) if len(history) > 1 else 0
    print(f"Итераций уточнения: {len(history) - 1}. Последнее изменение: {change:.3g}")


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
    "10": ("Дифференцирование методом неопределённых коэффициентов", derivative),
}
