from argparse import ArgumentParser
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


LINEAR_METHODS = {
    "1": "Гаусс с выбором главного элемента по строке",
    "2": "Гаусс с выбором главного элемента по столбцу",
    "3": "Элементарные нижние треугольные матрицы",
    "4": "Метод Якоби",
    "5": "Метод Зейделя",
}
METHODS = {**LINEAR_METHODS, **{mode: label for mode, (label, _) in TOPICS.items()}}
SECTIONS = (
    (1, "Линейные уравнения и системы", ("1", "2", "3", "4", "5")),
    (2, "Нелинейные уравнения и системы", ("6", "11", "7")),
    (3, "Аппроксимация", ("3.1", "3.2", "3.3", "3.4")),
    (4, "Численное интегрирование", ("4.1", "4.2", "4.3")),
    (5, "Численное дифференцирование", ("10",)),
)
SECTION_CODES = {
    mode: f"{section}.{item}"
    for section, _, modes in SECTIONS
    for item, mode in enumerate(modes, 1)
}
MODE_BY_CODE = {code: mode for mode, code in SECTION_CODES.items()}


def run_method(mode, *, custom):
    print(f"\n{SECTION_CODES.get(mode, mode)} {METHODS[mode]}")
    if mode in TOPICS:
        TOPICS[mode][1](custom)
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
                     headers=["A * x", "f"], bars=(1,))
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
            target = input("Точность [Enter — выполнить фиксированное число итераций]: ").strip()
            eps = Fraction(target.replace(",", ".")) if target else None
            steps = int(input("Максимум шагов: " if target else "Число итераций n0: "))
            if steps <= 0 or (eps is not None and eps <= 0):
                raise ValueError("Допуск и число шагов должны быть больше нуля.")
        print("\nМатрица A и правая часть")
        print_matrix(matrix, bars=(len(a),))
        answer = iterative(a, b, start, eps, steps, seidel=(mode == "5"))
        print("\nПроверка подстановкой:")
        print_matrix([[f"{sum(v * x for v, x in zip(row, answer)):.9g}", str(rhs)]
                      for row, rhs in zip(a, b)], headers=["A * x", "f"], bars=(1,))


def main():
    while True:
        for section, heading, modes in SECTIONS:
            print(f"\n{section}. {heading}")
            for mode in modes:
                print(f"  {SECTION_CODES[mode]} {METHODS[mode]}")
        print("\n0. Выход")
        try:
            mode = input("Выбери метод: ").strip()
            if mode == "0":
                return
            mode = MODE_BY_CODE.get(mode, mode)
            if mode not in METHODS:
                print("Введи номер метода, например 1.1 или 5.1.")
                continue

            edit = input("Enter — готовый пример, 1 — свой ввод: ").strip()
            if edit not in ("", "1"):
                print("Нажми Enter или введи 1.")
                continue
            run_method(mode, custom=(edit == "1"))
        except (ValueError, ArithmeticError) as error:
            print("Ошибка:", error)
        except (EOFError, KeyboardInterrupt):
            return


if __name__ == "__main__":
    parser = ArgumentParser(description="Численные методы с пошаговым выводом")
    parser.add_argument("--demo", choices=tuple(dict.fromkeys((*MODE_BY_CODE, *METHODS))), metavar="НОМЕР",
                        help="показать готовый пример по номеру из меню, например 5.1")
    args = parser.parse_args()
    if args.demo is None:
        main()
    else:
        run_method(MODE_BY_CODE.get(args.demo, args.demo), custom=False)
