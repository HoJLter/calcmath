def print_matrix(matrix, headers=None, bars=(), *, pivot=None):
    rows = []
    if headers is not None:
        rows.append(headers)
    for i, row in enumerate(matrix):
        rows.append([f"[{value}]" if (i, j) == pivot else str(value) for j, value in enumerate(row)])

    widths = []
    for j in range(len(rows[0])):
        widths.append(max(len(row[j]) for row in rows))

    for row in rows:
        line = "  "
        for j in range(len(row)):
            if j in bars:
                line += "  |  "
            elif j > 0:
                line += "   "
            line += row[j].rjust(widths[j])
        print(line)


def identity(n):
    matrix = []
    for i in range(n):
        row = [0] * n
        row[i] = 1
        matrix.append(row)
    return matrix


def back(matrix, column):
    n = len(matrix)
    x = [0] * n
    for i in range(n - 1, -1, -1):
        total = 0
        for j in range(i + 1, n):
            term = matrix[i][j] * x[j]
            print(f"Подставляем x{j + 1} = {x[j]}: ({matrix[i][j]}) * ({x[j]}) = {term}")
            total += term
        x[i] = (matrix[i][column] - total) / matrix[i][i]
        print(f"x{i + 1} = ({matrix[i][column]} - ({total})) / ({matrix[i][i]}) = {x[i]}")
    return x


def lower_triangular(a, b):
    n = len(a)
    unit = identity(n)
    matrix = []
    for i in range(n):
        matrix.append(a[i][:] + [b[i]] + unit[i])

    print("\nЗаписываем A * x = f и A * X = E. Начальная таблица [A | f | E].")
    print_matrix(matrix, bars=(n, n + 1))
    for k in range(n):
        if matrix[k][k] == 0:
            replacement = next((i for i in range(k + 1, n) if matrix[i][k] != 0), None)
            if replacement is None:
                raise ValueError("Матрица вырождена. Обратной матрицы нет.")
            matrix[k], matrix[replacement] = matrix[replacement], matrix[k]
            print(f"Нулевой опорный элемент. Меняем строки {k + 1} и {replacement + 1}.")
        pivot = matrix[k][k]
        print(f"\nШаг {k + 1}. Опорный элемент в квадратных скобках.")
        print_matrix(matrix, bars=(n, n + 1), pivot=(k, k))
        if k == n - 1:
            break

        lower = identity(n)
        for i in range(k + 1, n):
            lower[i][k] = -matrix[i][k] / pivot
            print(f"В L ставим число -({matrix[i][k]}) / ({pivot}) = {lower[i][k]} "
                  f"в строку {i + 1}, столбец {k + 1}")

        print(f"Матрица L{k + 1}")
        print_matrix(lower)

        # Умножение на L меняет только строки под текущей.
        for i in range(k + 1, n):
            factor = lower[i][k]
            print(f"Строка {i + 1} = строка {i + 1} + ({factor}) * строка {k + 1}")
            for j in range(2 * n + 1):
                matrix[i][j] += factor * matrix[k][j]
        print(f"После умножения: A^({k + 1}) = L{k + 1} * A^({k}), f^({k + 1}) = L{k + 1} * f^({k})")
        print_matrix(matrix, bars=(n, n + 1))

    print("\nРешаем СЛАУ. Берём преобразованный столбец f.")
    x = back(matrix, n)
    inverse = identity(n)
    for j in range(n):
        print(f"\nСтолбец {j + 1} обратной матрицы. Берём столбец {j + 1} преобразованной E.")
        column = back(matrix, n + 1 + j)
        for i in range(n):
            inverse[i][j] = column[i]

    print("\nОтвет:", ", ".join(str(value) for value in x))
    print("Обратная матрица")
    print_matrix(inverse)
    return x, inverse


def iterative(a, b, x, eps, steps, seidel, *, trace=None):
    n = len(a)
    x = x[:]
    for i in range(n):
        if a[i][i] == 0:
            raise ValueError(f"В строке {i + 1} на диагонали ноль.")

    if eps is None:
        print(f"Вариант 2: выполняем n0 = {steps} итераций.")
    else:
        print(f"Вариант 1: max_i(abs(x_i^(n+1) - x_i^n)) <= {eps:g}.")
    if seidel:
        print("x_i^(n+1) = f_i/a_ii - sum_(j<i)((a_ij/a_ii)*x_j^(n+1)) - sum_(j>i)((a_ij/a_ii)*x_j^n)")
    else:
        print("x_i^(n+1) = f_i/a_ii - sum_(j!=i)((a_ij/a_ii)*x_j^n)")
    print("\nВыражаем каждую переменную из её уравнения")
    for i in range(n):
        numerator = str(b[i])
        for j in range(n):
            if i == j or a[i][j] == 0:
                continue
            sign = "-" if a[i][j] > 0 else "+"
            coefficient = abs(a[i][j])
            term = f"x{j + 1}"
            if coefficient != 1:
                term = f"{coefficient} * {term}"
            numerator += f" {sign} {term}"
        print(f"x{i + 1} = ({numerator}) / ({a[i][i]})")

    print("\nНачальное приближение:", ", ".join(f"{value:.8g}" for value in x))
    for step in range(1, steps + 1):
        print(f"\nШаг {step}")
        old = x[:]
        for i in range(n):
            total = 0
            terms = []
            for j in range(n):
                if i == j:
                    continue
                value = old[j]
                label = "старое"
                if seidel and j < i:
                    value = x[j]
                    label = "новое"
                total += a[i][j] * value
                terms.append(f"({a[i][j]:g}) * ({value:.8g}, x{j + 1} {label})")

            x[i] = (b[i] - total) / a[i][i]
            if terms:
                print("Подставляем: " + " + ".join(terms))
            print(f"x{i + 1} = ({b[i]:g} - ({total:.8g})) / ({a[i][i]:g}) = {x[i]:.8g}")

        if trace is not None:
            trace(step, old, x[:])

        biggest_change = 0
        for i in range(n):
            change = abs(x[i] - old[i])
            print(f"Изменение x{i + 1}: |{x[i]:.8g} - ({old[i]:.8g})| = {change:.8g}")
            biggest_change = max(biggest_change, change)

        print(f"max_i(abs(x_i^(n+1) - x_i^n)) = {biggest_change:.8g}")
        if (eps is None and step == steps) or (eps is not None and biggest_change <= eps):
            if eps is None:
                print(f"Достигли n0 = {steps}. Изменение на последнем шаге: {biggest_change:.8g}.")
            else:
                print(f"{biggest_change:.8g} <= {eps:.8g}, останавливаемся.")
            print("Ответ:", ", ".join(f"{value:.8g}" for value in x))
            return x

    raise ValueError("За указанное число шагов нужная точность не получилась.")
