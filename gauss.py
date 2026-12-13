def show(matrix, variables, pivot=None):
    print("  " + "   ".join(variables) + "  |  f")
    for i, row in enumerate(matrix):
        coeffs = "   ".join(f"[{value}]" if (i, j) == pivot else str(value)
                             for j, value in enumerate(row[:-1]))
        print(f"  {coeffs}  |  {row[-1]}")


def gauss(matrix, mode):
    n = len(matrix)
    variables = [f"x{i + 1}" for i in range(n)]
    matrix = [row[:] for row in matrix]

    print("\nПрямой ход. Исходная расширенная матрица [A | f]")
    show(matrix, variables)

    for k in range(n):
        best = k
        if mode == "1":
            candidates = matrix[k][k:n]
            for j in range(k + 1, n):
                if abs(matrix[k][j]) > abs(matrix[k][best]):
                    best = j
            main_element = matrix[k][best]
            where = f"строке {k + 1}"
        else:
            candidates = []
            for i in range(k, n):
                candidates.append(matrix[i][k])
                if abs(matrix[i][k]) > abs(matrix[best][k]):
                    best = i
            main_element = matrix[best][k]
            where = f"столбце {k + 1}"

        print(f"\nШаг {k + 1}. Ищем в {where}: {', '.join(map(str, candidates))}")
        print(f"Главный элемент: {main_element}")
        show(matrix, variables, (k, best) if mode == "1" else (best, k))
        if main_element == 0:
            raise ValueError("Главный элемент равен нулю. Здесь делить нельзя.")

        if best == k:
            print("Главный элемент уже на диагонали.")
        elif mode == "1":
            print(f"Меняем столбцы {k + 1} и {best + 1}.")
            for row in matrix:
                row[k], row[best] = row[best], row[k]
            variables[k], variables[best] = variables[best], variables[k]
            show(matrix, variables)
        else:
            print(f"Меняем строки {k + 1} и {best + 1}")
            matrix[k], matrix[best] = matrix[best], matrix[k]
            show(matrix, variables)

        for i in range(k + 1, n):
            value = matrix[i][k]
            if value == 0:
                continue
            factor = value / main_element
            print(f"Множитель для строки {i + 1}: ({value}) / ({main_element}) = {factor}")
            print(f"Строка {i + 1} = строка {i + 1} - ({factor}) * строка {k + 1}")
            for j in range(k, n + 1):
                matrix[i][j] -= factor * matrix[k][j]
            print(f"В столбце {k + 1} получилось {value} - ({factor}) * ({main_element}) = {matrix[i][k]}")

            show(matrix, variables)

    print("\nОбратный ход.")
    answer = {}
    for i in range(n - 1, -1, -1):
        known_sum = 0
        for j in range(i + 1, n):
            slagaemoe = matrix[i][j] * answer[variables[j]]
            known_sum += slagaemoe
            print(f"Подставляем {variables[j]} = {answer[variables[j]]}: "
                  f"({matrix[i][j]}) * ({answer[variables[j]]}) = {slagaemoe}")
        right = matrix[i][-1]
        diagonal = matrix[i][i]
        value = (right - known_sum) / diagonal
        answer[variables[i]] = value
        print(f"{variables[i]} = ({right} - ({known_sum})) / ({diagonal}) = {value}")

    print("\nОтвет:")
    for i in range(n):
        name = f"x{i + 1}"
        print(f"{name} = {answer[name]}")
    return answer
