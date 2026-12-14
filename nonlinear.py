"""Решение нелинейных уравнений и систем."""


from numerical import finite, solve


def tolerance(eps, steps):
    if finite(eps) <= 0 or not isinstance(steps, int) or steps < 1:
        raise ValueError("Точность и число итераций должны быть положительными.")


def bisect(f, a, b, eps=1e-3, steps=200, *, trace=None):
    """Возвращает отрезок, содержащий корень непрерывной функции."""
    tolerance(eps, steps)
    if not finite(a) < finite(b):
        raise ValueError("Левая граница должна быть меньше правой.")
    fa, fb = finite(f(a)), finite(f(b))
    if fa == 0:
        return a, a
    if fb == 0:
        return b, b
    if (fa < 0) == (fb < 0):
        raise ValueError("На концах отрезка нужны значения разных знаков.")
    previous_mid = None
    for step in range(1, steps + 1):
        mid = a / 2 + b / 2
        if mid == a or mid == b:
            if b - a <= eps:
                return a, b
            raise ValueError("Достигнут предел точности представления чисел.")
        fm = finite(f(mid))
        if trace is not None:
            trace(step, a, b, mid, fa, fm)
        if fm == 0:
            return mid, mid
        if (fa < 0) == (fm < 0):
            a, fa = mid, fm
        else:
            b = mid
        if previous_mid is not None and abs(mid - previous_mid) <= eps:
            return a, b
        previous_mid = mid
    raise ValueError("За указанное число делений нужная точность не достигнута.")


def refine_root(f, update, start, eps=1e-10, steps=100):
    """Уточняет корень итерациями x_next = update(x)."""
    tolerance(eps, steps)
    x = finite(start)
    if finite(f(x)) == 0:
        return x, [x]
    history = [x]
    for _ in range(steps):
        new = finite(update(x))
        history.append(new)
        if abs(new - x) <= eps:
            return new, history
        x = new
    raise ValueError("Уточнение не сошлось. Проверьте формулу и начальное приближение.")


def newton_root(f, derivative, start, eps=1e-10, steps=100):
    """Уточняет корень по формуле Ньютона."""
    def update(x):
        value = finite(f(x))
        if value == 0:
            return x
        slope = finite(derivative(x))
        if slope == 0:
            raise ValueError("Производная равна нулю в текущем приближении Ньютона.")
        return x - value / slope

    return refine_root(f, update, start, eps, steps)


def newton_system(functions, jacobian, start, eps=1e-10, steps=100, *, trace=None):
    """Решает J(x)·Δ = −F(x), возвращает решение и размеры шагов."""
    tolerance(eps, steps)
    n = len(start)
    if not n or len(functions) != n or len(jacobian) != n or any(len(row) != n for row in jacobian):
        raise ValueError("Размеры системы, якобиана и начального приближения не согласованы.")
    x = [finite(value) for value in start]
    history = []
    for _ in range(steps):
        values = [finite(f(*x)) for f in functions]
        if not any(values):
            return x, history
        matrix = [[derivative(*x) for derivative in row] for row in jacobian]
        delta = solve(matrix, [-value for value in values])
        updated = [finite(value + step) for value, step in zip(x, delta)]
        if trace is not None:
            trace(len(history) + 1, x, matrix, values, delta, updated)
        x = updated
        history.append(max(map(abs, delta)))
        if history[-1] <= eps:
            return x, history
    raise ValueError("Метод Ньютона не сошёлся за указанное число итераций.")
