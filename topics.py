"""Консольный ввод и демонстрационные задачи."""

from bisect import bisect_right
from functools import partial
from math import fsum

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


def points(custom, default_x, default_y):
    if custom:
        return ordered_points(vector(input("Узлы x через пробел: ")), vector(input("Значения y через пробел: ")))
    return default_x, default_y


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


def scalar(custom, default_mode=""):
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
    mode = input("Уточнение [Enter — вариант по умолчанию, 1 — простая итерация, 2 — Ньютон]: ").strip() if custom else ""
    mode = mode or default_mode
    start = lo / 2 + hi / 2
    derivative = update = None
    if mode in ("", "2"):
        print("\n2. Уточнение методом Ньютона: x_next = x - f(x) / f'(x).")
        derivative_formula = input("f'(x) = ") if custom else "3*x^2-1"
        derivative = expression(derivative_formula)
        print(f"f'(x) = {derivative_formula}")
        second_formula = input("f''(x) для выбора конца по лекции [Enter — середина]: ").strip() if custom else "6*x"
        if second_formula and lo != hi:
            second = expression(second_formula)
            products = [f(end) * second(end) for end in (lo, hi)]
            print(f"Проверяем f(x) * f''(x) > 0 на концах: {formatted(products)}.")
            start = next((end for end, product in zip((lo, hi), products) if product > 0), start)
        root, history = newton_root(f, derivative, start, eps, steps)
    elif mode == "1":
        update_formula = input("phi(x) для x_next = phi(x): ") if custom else "(x+2)^(1/3)"
        update = expression(update_formula)
        print(f"\n2. Метод простой итерации: x_next = phi(x), где phi(x) = {update_formula}.")
        root, history = refine_root(f, update, start, eps, steps)
    else:
        raise ValueError("Нажмите Enter или введите 1 или 2.")
    print(f"Старт уточнения: x0 = {start:.12g}. Остановка: abs(x_next - x) <= {eps:g}.")
    for step, (old, new) in enumerate(zip(history, history[1:]), 1):
        if derivative is None:
            substitution = f"phi({old:.12g})"
        else:
            substitution = f"{old:.12g} - ({f(old):.9g}) / ({derivative(old):.9g})"
        print(f"{step:2}. x_next = {substitution} = {new:.12g}; изменение = {abs(new - old):.9g}")
    print(f"Корень: {root:.12g}. Проверка подстановкой: f(x) = {f(root):.9g}.")
    change = abs(history[-1] - history[-2]) if len(history) > 1 else 0
    print(f"Итераций уточнения: {len(history) - 1}. Последнее изменение: {change:.3g}")


def approximate(custom):
    xs, ys = points(custom, [0, 0.7, 1.5, 2.6, 4], [0, 0.8, 1, 0.4, -0.7])
    x = number(input("Точка вычисления x: ")) if custom else 1.2
    if not xs[0] <= x <= xs[-1]:
        raise ValueError("Точка вычисления должна лежать в пределах узлов.")
    basis = input("Функции phi для МНК через ; [Enter — 1; x; x^2]: ").strip() if custom else ""
    formulas = [part.strip() for part in (basis or "1; x; x^2").split(";")]
    if not basis and len(xs) == 2:
        formulas = formulas[:2]
    functions = [expression(formula) for formula in formulas]
    differences = []
    newton, divided = newton_polynomial(xs, ys, trace=lambda k, row: differences.append((k, row)))
    linear, lines = linear_interpolation(xs, ys)
    spline, pieces = cubic_spline(xs, ys)
    fit, coefficients, matrix, rhs = least_squares_basis(xs, ys, functions)
    models = {"Ньютон": newton, "Линейная": linear, "Сплайн": spline, "МНК": fit}
    print("Условие: вычислить значения в точке x =", f"{x:g}")
    print_matrix([[f"{i}", f"{node:.9g}", f"{value:.9g}"] for i, (node, value) in enumerate(zip(xs, ys))],
                 headers=["i", "x_i", "y_i"])
    print("\n1. Интерполяционный многочлен Ньютона для неравноотстоящих узлов")
    print("f[x_i,...,x_j] = (f[x_(i+1),...,x_j] - f[x_i,...,x_(j-1)]) / (x_j - x_i).")
    print(f"Первая разность: ({ys[1]:g} - ({ys[0]:g})) / ({xs[1]:g} - ({xs[0]:g})) = {divided[1]:.9g}")
    for order, row in differences:
        print(f"Разности порядка {order}:", formatted(row))
    terms = [f"({c:.9g})" + "".join(f" * (x - ({node:g}))" for node in xs[:k])
             for k, c in enumerate(divided)]
    print("P(x) = " + " + ".join(terms))
    print(f"P({x:g}) = {newton(x):.10g}")

    i = min(bisect_right(xs, x) - 1, len(xs) - 2)
    left, right = xs[i:i+2]
    print("\n2. Кусочно-линейная интерполяция")
    print(f"Берём отрезок [{left:g}; {right:g}].")
    print(f"Наклон = ({ys[i+1]:g} - ({ys[i]:g})) / ({right:g} - ({left:g})) = {lines[i][1]:.9g}.")
    k_i = lines[i][1]
    b_i = ys[i] - k_i * left
    print(f"S_i(x) = k_i * x + b_i; b_i = y_(i-1) - k_i * x_(i-1) = {b_i:.9g}.")
    print(f"S_i({x:g}) = ({k_i:.9g}) * {x:g} + ({b_i:.9g}) = {linear(x):.10g}")

    print("\n3. Кубический сплайн")
    print("В узлах совпадают значения соседних кубиков, их первые и вторые производные.")
    print("Для i = 1, ..., n-1 решаем систему из формулы (25):")
    print("h_i*c_(i-1) + 2*(h_i+h_(i+1))*c_i + h_(i+1)*c_(i+1)")
    print("    = 6*((y_(i+1)-y_i)/h_(i+1) - (y_i-y_(i-1))/h_i).")
    print("Краевые условия: c_0 = c_n = 0.")
    print("После решения: d_i = (c_i-c_(i-1))/h_i; b_i = (y_i-y_(i-1))/h_i + c_i*h_i/2 - d_i*h_i^2/6.")
    print("h_i = x_i - x_(i-1); c_i:", formatted([0, *(2 * piece[2] for piece in pieces)]))
    a, b, c_half, d_sixth = pieces[i]
    print(f"На [{left:g}; {right:g}] берём t = x - ({right:g}).")
    print(f"S_i(x) = {a:.9g} + ({b:.9g})*t + ({2*c_half:.9g})*t^2/2 + ({6*d_sixth:.9g})*t^3/6.")
    print(f"S_i({x:g}) = {spline(x):.10g}")

    print("\n4. Метод наименьших квадратов")
    print("phi(x) = sum_j(a_j * phi_j(x)); минимизируем S = sum_i((phi(x_i) - y_i)^2).")
    print("Функции phi_j:", ", ".join(formulas))
    print("Из dS/da_j = 0 получаем систему: слева sum_i(phi_j(x_i)*phi_k(x_i)), справа sum_i(y_i*phi_j(x_i)).")
    print_matrix([[f"{v:.9g}" for v in (*row, target)] for row, target in zip(matrix, rhs)],
                 bars=(len(functions),))
    print("Коэффициенты a_j:", formatted(coefficients))
    print(f"phi({x:g}) = {fit(x):.10g}; сумма квадратов S = {fsum((fit(node) - y)**2 for node, y in zip(xs, ys)):.8g}.")


def quadratures(custom):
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
    print("I_(h/2),i считаем на двух половинах частичного отрезка.")
    formulas = ("h * f(m)", "h * (f(a) + f(b)) / 2", "h * (f(a) + 4*f(m) + f(b)) / 6")
    for method, rule_formula in zip(RULES, formulas):
        if eps is None:
            value, error, panels = integrate(f, a, b, n, method)
        else:
            value, error, panels = integrate_to_tolerance(f, a, b, eps, method)
        print(f"\n{method}: n = {len(panels)}, h = {(b - a) / len(panels):.9g}.")
        coarse = fsum(panel.coarse for panel in panels)
        _, order = RULES[method]
        print(f"На частичном отрезке I_h,i = {rule_formula}, m = (a + b) / 2.")
        first = panels[0]
        h = first.right - first.left
        center = first.left + h / 2
        fa, fm, fb = (f(v) for v in (first.left, center, first.right))
        print(f"Первый отрезок: [{first.left:g}; {first.right:g}], h = {h:g}.")
        if method == "Прямоугольники (средние)":
            substitution = f"{h:g} * ({fm:.9g})"
        elif method == "Трапеции":
            substitution = f"{h:g} * ({fa:.9g} + {fb:.9g}) / 2"
        else:
            substitution = f"{h:g} * ({fa:.9g} + 4 * {fm:.9g} + {fb:.9g}) / 6"
        print(f"I_h,1 = {substitution} = {first.coarse:.9g}.")
        print(f"Оценка по записи в лекции: abs({first.fine:.9g} - {first.coarse:.9g}) / (2^{order} - 1)"
              f" = {first.error:.9g}.")
        print(f"I_h = {coarse:.11g}, I_(h/2) = {value:.11g}, сумма оценок = {error:.4g}")
        print("  Отрезок                   I_h,i        I_(h/2),i   Оценка")
        for i, panel in enumerate(panels):
            if 8 <= i < len(panels) - 1:
                if i == 8:
                    print(f"  ... ещё {len(panels) - 9} отрезков ...")
                continue
            interval = f"[{panel.left:.6g}; {panel.right:.6g}]"
            print(f"  {interval:23s} {panel.coarse:12.6g} {panel.fine:12.6g} {panel.error:11.4g}")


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
            xs, ys = points(True, [], [])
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
    print("\n2. Находим C_i. По очереди подставляем U(x) = 1, x - x0, (x - x0)^2, ...")
    print("Слева записываем производную выбранной функции в x*. Справа — сумму её значений в узлах с коэффициентами C_i.")
    for k, (row, target) in enumerate(zip(matrix, rhs)):
        function_name = "1" if k == 0 else f"(x - x0)^{k}"
        rhs_formula = " + ".join(f"({v:.9g}) * C{i}" for i, v in enumerate(row))
        print(f"U(x) = {function_name}:")
        if k < order:
            print(f"  Производная порядка {order} равна 0.")
        else:
            multiplier = 1
            for factor in range(k - order + 1, k + 1):
                multiplier *= factor
            print(f"  Слева: {multiplier} * ({x:g} - ({xs[0]:g}))^{k-order} = {target:.9g}")
        print(f"  {target:.9g} = {rhs_formula}")
    print("\n3. Решаем СЛАУ методом Гаусса с выбором главного элемента по столбцу.")
    print(f"Исходная расширенная матрица [A | b]. Строки идут от U(x) = 1 до U(x) = (x - x0)^{len(xs)-1}.")
    headers = [f"C{i}" for i in range(len(xs))] + ["b"]

    def show(rows):
        print_matrix([[f"{v:.9g}" for v in row] for row in rows], headers=headers, bars=(len(xs),))

    show([(*row, target) for row, target in zip(matrix, rhs)])

    def trace(event, *data):
        if event == "pivot":
            col, row, value = data
            print(f"\nСтолбец C{col}: главный элемент {value:.9g} в строке {row + 1}.")
            if row != col:
                print(f"Меняем местами строки {col + 1} и {row + 1}.")
        elif event == "subtract":
            row, pivot, factor = data
            print(f"Строка {row + 1} = строка {row + 1} - ({factor:.9g}) * строка {pivot + 1}.")
        elif event == "matrix":
            show(data[0])
        else:
            i, row, tail, answer = data
            if i == len(xs) - 1:
                print("\nОбратный ход. Идём снизу вверх и подставляем уже найденные C_i.")
            terms = " + ".join(f"({row[j]:.9g}) * ({answer[j]:.9g})"
                               for j in range(i + 1, len(xs)) if row[j] != 0)
            if terms:
                print(f"  Сумма известных слагаемых: {terms} = {tail:.9g}.")
            print(f"  C{i} = ({row[-1]:.9g} - ({tail:.9g})) / ({row[i]:.9g}) = {answer[i]:.9g}")

    value, coefficients = differentiate(xs, ys, x, order, trace=trace)
    print("\nКоэффициенты C_i:", formatted(coefficients))
    print("\n4. Подставляем исходные значения U(x_i): " +
          " + ".join(f"({c:.9g}) * ({y:.9g})" for c, y in zip(coefficients, ys)))
    print(f"Ответ: U^({order})({x:g}) ≈ {value:.12g}")
    if order == 1 and exact is not None:
        print(f"Проверка по аналитической производной: U'({x:g}) = {exact(x):.12g}.")


TOPICS = {
    "6": ("Ньютон для системы нелинейных уравнений", system),
    "7": ("Половинное деление и уточнение корня", scalar),
    "8": ("Интерполяция и метод наименьших квадратов", approximate),
    "9": ("Интегрирование и оценки Рунге", quadratures),
    "10": ("Дифференцирование методом неопределённых коэффициентов", derivative),
    "11": ("Половинное деление и простая итерация", partial(scalar, default_mode="1")),
}
