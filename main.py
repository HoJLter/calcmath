from fractions import Fraction

from gauss import gauss
from linear import iterative, lower_triangular, print_matrix
from topics import TOPICS


def read_matrix():
    n = int(input("Сколько неизвестных? "))
    if n < 1:
        raise ValueError("Нужно хотя бы одно уравнение.")

    print("Вводи строки через пробел. Последнее число в строке — правая часть.")
    matrix = []
    for i in range(n):
        parts = input(f"Строка {i + 1}: ").split()
        if len(parts) != n + 1:
            raise ValueError(f"В строке должно быть {n + 1} чисел.")
        row = []
        for part in parts:
            row.append(Fraction(part.replace(",", ".")))
        matrix.append(row)
    return matrix


def main():
    while True:
        print("\n1. Гаусс по строке")
        print("2. Гаусс по столбцу")
        print("3. Нижние треугольные матрицы — СЛАУ и обратная матрица")
        print("4. Якоби")
        print("5. Зейдель")
        for number, (label, _) in TOPICS.items():
            print(f"{number}. {label}")
        print("0. Выход")
        try:
            mode = input("Выбери метод: ").strip()
            if mode == "0":
                return
            if mode not in ("1", "2", "3", "4", "5") and mode not in TOPICS:
                print("Введи номер от 0 до 10.")
                continue

            edit = input("Enter — готовый пример, 1 — свой ввод: ").strip()
            if edit not in ("", "1"):
                print("Нажми Enter или введи 1.")
                continue
            if mode in TOPICS:
                TOPICS[mode][1](edit == "1")
                continue
            if edit == "":
                if mode in ("1", "2"):
                    matrix = [[Fraction(2), Fraction(4), Fraction(10)],
                              [Fraction(6), Fraction(2), Fraction(10)]]
                else:
                    matrix = [[Fraction(4), Fraction(1), Fraction(6)],
                              [Fraction(2), Fraction(5), Fraction(12)]]
            else:
                matrix = read_matrix()
            if mode in ("1", "2"):
                gauss(matrix, mode)
                continue

            a = []
            b = []
            for row in matrix:
                a.append(row[:-1])
                b.append(row[-1])

            if mode == "3":
                lower_triangular(a, b)
            else:
                start = [0] * len(a)
                eps = Fraction("0.01")
                steps = 30
                if edit == "1":
                    parts = input("Начальное приближение через пробел: ").split()
                    if len(parts) != len(a):
                        raise ValueError(f"Введи {len(a)} чисел.")
                    start = []
                    for part in parts:
                        start.append(Fraction(part.replace(",", ".")))
                    eps = Fraction(input("Введи точность (например, 0.01): ").replace(",", "."))
                    steps = int(input("Максимум шагов: "))
                    if eps <= 0 or steps <= 0:
                        raise ValueError("Допуск и число шагов должны быть больше нуля.")
                print("\nМатрица A и правая часть")
                print_matrix(matrix, bars=(len(a),))
                iterative(a, b, start, eps, steps, seidel=(mode == "5"))
        except (ValueError, ArithmeticError) as error:
            print("Ошибка:", error)
        except (EOFError, KeyboardInterrupt):
            return


if __name__ == "__main__":
    main()
