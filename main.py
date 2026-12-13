from argparse import ArgumentParser
from fractions import Fraction

import visualization as visual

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


def main(plots=True):
    if plots:
        try:
            import matplotlib
        except ImportError:
            print("Для графиков установи Matplotlib: python -m pip install -r requirements.txt")
            plots = False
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
                print("Введи номер от 0 до 11.")
                continue

            edit = input("Enter — готовый пример, 1 — свой ввод: ").strip()
            if edit not in ("", "1"):
                print("Нажми Enter или введи 1.")
                continue
            if mode in TOPICS:
                TOPICS[mode][1](edit == "1", plots=plots)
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
                shown = []
                count = 0

                def trace(step, old, new):
                    nonlocal count
                    count = step
                    if len(shown) < visual.LIMIT:
                        shown.append((step, list(map(float, old)), list(map(float, new))))

                seidel = mode == "5"
                show = plots and len(a) == 2
                answer = iterative(a, b, start, eps, steps, seidel, trace=trace if show else None)
                if show:
                    visual.linear_iterations(a, b, list(map(float, start)), shown,
                                             list(map(float, answer)), count, seidel)
        except (ValueError, ArithmeticError) as error:
            print("Ошибка:", error)
        except (EOFError, KeyboardInterrupt):
            return


if __name__ == "__main__":
    parser = ArgumentParser(description="Численные методы с пошаговыми графиками")
    parser.add_argument("--no-plots", action="store_true", help="выполнять расчёты без графиков")
    main(plots=not parser.parse_args().no_plots)
