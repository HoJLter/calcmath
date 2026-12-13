"""Консольный ввод и демонстрационные задачи."""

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
    print(f"Начальное приближение x^0 = ({formatted(start)})")
    print(f"Остановка: max(abs(x_i^(n+1) - x_i^n)) <= {eps:g}. Предел шагов: {steps}.")
    print("Решаем sum_j((df_i/dx_j)(x^n) * Delta_x_j) = -f_i(x^n). Затем x^(n+1) = x^n + Delta_x.")

    def trace(step, x, matrix, values, delta, updated):
        print(f"\nШаг {step}. x = ({formatted(x)})")
        print(f"f_i(x^n) = ({formatted(values)})")
        print("СЛАУ для Delta_x: частные производные слева, -f_i(x^n) справа.")
        rows = [[f"{value:.9g}" for value in (*row, -rhs)] for row, rhs in zip(matrix, values)]
        print_matrix(rows, bars=(len(x),))
        print(f"Delta_x = ({formatted(delta)}); x^(n+1) = ({formatted(updated)})")
        print(f"max(abs(x_i^(n+1) - x_i^n)) = {max(map(abs, delta)):.9g}")

    answer, history = newton_system(functions, jacobian, start, eps, steps, trace=trace)
    if not history:
        print("Начальное приближение уже удовлетворяет системе.")
    print("Решение:", ", ".join(f"{name} = {value:.12g}" for name, value in zip(variables, answer)))
    print(f"Итераций: {len(history)}. Макс. изменение координат: {history[-1] if history else 0:.3g}")
    print("Проверка подстановкой: f_i(x) = (" + formatted(f(*answer) for f in functions) + ")")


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
    update_formula = input("phi(x) для x_next = phi(x): ") if custom else "(x+2)^(1/3)"
    update = expression(update_formula)
    print(f"\n2. Метод простой итерации: x_next = phi(x), где phi(x) = {update_formula}.")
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
