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


LINEAR_METHODS = {
    "1": "Гаусс с выбором главного элемента по строке",
    "2": "Гаусс с выбором главного элемента по столбцу",
    "3": "Элементарные нижние треугольные матрицы",
    "4": "Метод Якоби",
    "5": "Метод Зейделя",
}
METHODS = {**LINEAR_METHODS, **{mode: label for mode, (label, _) in TOPICS.items()}}


def run_method(mode, *, custom, plots):
    print(f"\n{mode}. {METHODS[mode]}")
    if mode in TOPICS:
        TOPICS[mode][1](custom, plots=plots)
        return
    if not custom:
        if mode in ("1", "2"):
            matrix = [[Fraction(2), Fraction(4), Fraction(10)],
                      [Fraction(6), Fraction(2), Fraction(10)]]
        else:
            matrix = [[Fraction(4), Fraction(1), Fraction(6)],
                      [Fraction(2), Fraction(5), Fraction(12)]]
    else:
        matrix = read_matrix()
    if mode in ("1", "2"):
        answer = gauss(matrix, mode)
        print("\nПроверка подстановкой:")
        for row in matrix:
            left = " + ".join(f"({v}) * ({answer[f'x{i+1}']})" for i, v in enumerate(row[:-1]))
            value = sum(v * answer[f"x{i+1}"] for i, v in enumerate(row[:-1]))
            print(f"  {left} = {value}; правая часть = {row[-1]}")
        return

    a = []
    b = []
    for row in matrix:
        a.append(row[:-1])
        b.append(row[-1])

    if mode == "3":
        answer, inverse = lower_triangular(a, b)
        print("\nПроверка A * x:")
        print_matrix([[sum(v * x for v, x in zip(row, answer)), rhs] for row, rhs in zip(a, b)],
                     headers=["A * x", "b"], bars=(1,))
        print("Проверка A * A^(-1):")
        print_matrix([[sum(v * c for v, c in zip(row, column)) for column in zip(*inverse)] for row in a])
    else:
        start = [0] * len(a)
        eps = Fraction("0.01")
        steps = 30
        if custom:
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
        print("\nПроверка подстановкой:")
        print_matrix([[f"{sum(v * x for v, x in zip(row, answer)):.9g}", str(rhs)]
                      for row, rhs in zip(a, b)], headers=["A * x", "b"], bars=(1,))
        if show:
            visual.linear_iterations(a, b, list(map(float, start)), shown,
                                     list(map(float, answer)), count, seidel)


def main(plots=True):
    if plots:
        try:
            import matplotlib
        except ImportError:
            print("Для графиков установи Matplotlib: python -m pip install -r requirements.txt")
            plots = False
    while True:
        print()
        for number, label in METHODS.items():
            print(f"{number}. {label}")
        print("0. Выход")
        try:
            mode = input("Выбери метод: ").strip()
            if mode == "0":
                return
            if mode not in METHODS:
                print("Введи номер от 0 до 11.")
                continue

            edit = input("Enter — готовый пример, 1 — свой ввод: ").strip()
            if edit not in ("", "1"):
                print("Нажми Enter или введи 1.")
                continue
            run_method(mode, custom=(edit == "1"), plots=plots)
        except (ValueError, ArithmeticError) as error:
            print("Ошибка:", error)
        except (EOFError, KeyboardInterrupt):
            return


if __name__ == "__main__":
    parser = ArgumentParser(description="Численные методы с пошаговыми графиками")
    parser.add_argument("--no-plots", action="store_true", help="выполнять расчёты без графиков")
    parser.add_argument("--demo", choices=METHODS, metavar="НОМЕР",
                        help="показать решение готового примера (1–11) без меню и графиков")
    args = parser.parse_args()
    if args.demo is None:
        main(plots=not args.no_plots)
    else:
        run_method(args.demo, custom=False, plots=False)
