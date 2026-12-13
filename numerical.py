"""Общие вычислительные операции без зависимости от интерфейса."""

import ast
import math


def finite(value):
    if not math.isfinite(value):
        raise ValueError("Ожидалось конечное действительное число.")
    return value


def solve(matrix, rhs, *, trace=None):
    """Исключение Гаусса с выбором максимума в столбце."""
    n = len(rhs)
    if not n or len(matrix) != n or any(len(row) != n for row in matrix):
        raise ValueError("Размеры матрицы и правой части не согласованы.")
    rows = [[finite(float(value)) for value in (*row, b)] for row, b in zip(matrix, rhs)]
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(rows[i][k]))
        rows[k], rows[pivot] = rows[pivot], rows[k]
        if rows[k][k] == 0:
            raise ValueError("Матрица вырождена.")
        if trace is not None:
            trace("pivot", k, pivot, rows[k][k])
        changed = pivot != k
        for i in range(k + 1, n):
            if rows[i][k] == 0:
                continue
            factor = rows[i][k] / rows[k][k]
            rows[i][k] = 0
            changed = True
            for j in range(k + 1, n + 1):
                rows[i][j] = finite(rows[i][j] - factor * rows[k][j])
            if trace is not None:
                trace("subtract", i, k, factor)
        if trace is not None and changed:
            trace("matrix", rows)

    answer = [0.0] * n
    for i in reversed(range(n)):
        tail = math.fsum(rows[i][j] * answer[j] for j in range(i + 1, n))
        answer[i] = finite((rows[i][-1] - tail) / rows[i][i])
        if trace is not None:
            trace("back", i, rows[i], tail, answer)
    return answer


FUNCTIONS = {name: getattr(math, name) for name in
             ("sin", "cos", "tan", "asin", "acos", "atan", "exp", "log", "log10", "sqrt")}
FUNCTIONS["abs"] = abs
CONSTANTS = {"pi": math.pi, "e": math.e}


def expression(source, variables=("x",)):
    """Преобразует арифметическую формулу в функцию от указанных переменных."""
    try:
        tree = ast.parse(source.strip().replace("^", "**"), mode="eval")
    except SyntaxError as error:
        raise ValueError("Проверьте синтаксис формулы.") from error

    def validate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            node.value = finite(float(node.value))
        elif isinstance(node, ast.Name) and node.id in (*variables, *CONSTANTS):
            return
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            validate(node.left)
            validate(node.right)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            validate(node.operand)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id in FUNCTIONS and len(node.args) == 1 and not node.keywords):
            validate(node.args[0])
        else:
            raise ValueError("Используйте числа, указанные переменные, арифметику и математические функции.")

    validate(tree.body)
    code = compile(tree, "<формула>", "eval")
    namespace = {"__builtins__": {}, **FUNCTIONS, **CONSTANTS}

    def evaluate(*args):
        if len(args) != len(variables):
            raise ValueError("Неверное число аргументов формулы.")
        try:
            return finite(float(eval(code, namespace, dict(zip(variables, args)))))
        except (ValueError, ArithmeticError, TypeError) as error:
            raise ValueError(f"Формула «{source}» не определена при аргументах {args}.") from error

    return evaluate
