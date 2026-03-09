import csv
import matplotlib.pyplot as plt


def read_csv(filename):
    x = []
    y = []
    with open(filename, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            x.append(float(row['Month']))
            y.append(float(row['Temp']))
    return x, y


def form_matrix(x, m):
    A = []
    for i in range(m + 1):
        row = []
        for j in range(m + 1):
            s = 0.0
            for xi in x:
                s += xi ** (i + j)
            row.append(s)
        A.append(row)
    return A


def form_vector(x, y, m):
    b = []
    for i in range(m + 1):
        s = 0.0
        for xi, yi in zip(x, y):
            s += yi * (xi ** i)
        b.append(s)
    return b


def gauss_solve(A, b):
    n = len(b)
    A = [row[:] for row in A]
    b = b[:]

    for k in range(n):
        max_row = k
        for i in range(k + 1, n):
            if abs(A[i][k]) > abs(A[max_row][k]):
                max_row = i

        if abs(A[max_row][k]) < 1e-15:
            raise ValueError("Система вироджена або погано обумовлена.")

        if max_row != k:
            A[k], A[max_row] = A[max_row], A[k]
            b[k], b[max_row] = b[max_row], b[k]

        for i in range(k + 1, n):
            factor = A[i][k] / A[k][k]
            for j in range(k, n):
                A[i][j] -= factor * A[k][j]
            b[i] -= factor * b[k]

    x_sol = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = 0.0
        for j in range(i + 1, n):
            s += A[i][j] * x_sol[j]
        x_sol[i] = (b[i] - s) / A[i][i]

    return x_sol


def polynomial(x, coef):
    if isinstance(x, (int, float)):
        value = 0.0
        for i, c in enumerate(coef):
            value += c * (x ** i)
        return value

    y = []
    for xi in x:
        value = 0.0
        for i, c in enumerate(coef):
            value += c * (xi ** i)
        y.append(value)
    return y


def variance(y_true, y_approx):
    s = 0.0
    n = len(y_true)
    for yt, ya in zip(y_true, y_approx):
        s += (yt - ya) ** 2
    return s / n


def main():
    x, y = read_csv('temperatures.csv')

    max_m = 10
    variances = []
    coeffs = {}
    approximations = {}

    for m in range(1, max_m + 1):
        A = form_matrix(x, m)
        b = form_vector(x, y, m)
        coef = gauss_solve(A, b)
        y_approx = polynomial(x, coef)
        var = variance(y, y_approx)

        variances.append(var)
        coeffs[m] = coef
        approximations[m] = y_approx

    optimal_m = variances.index(min(variances)) + 1
    coef = coeffs[optimal_m]

    x_future = [25, 26, 27]
    y_future = polynomial(x_future, coef)

    print("======================================")
    print("РЕЗУЛЬТАТИ АПРОКСИМАЦІЇ МЕТОДОМ МНК")
    print("======================================")

    print("\nДисперсії для поліномів різного степеня:")
    for m, var in enumerate(variances, start=1):
        print(f"m = {m}: {var:.6f}")

    print(f"\nОптимальний степінь полінома: m = {optimal_m}")

    print("\nКоефіцієнти оптимального полінома:")
    for i, c in enumerate(coef):
        print(f"a{i} = {c:.10f}")

    print("\nПрогноз на наступні 3 місяці:")
    for xi, yi in zip(x_future, y_future):
        print(f"Місяць {xi}: {yi:.6f}")

    # 1. Графік дисперсії
    plt.figure(figsize=(8, 5))
    plt.plot(list(range(1, max_m + 1)), variances, marker='o')
    plt.xlabel('Степінь полінома m')
    plt.ylabel('Дисперсія')
    plt.title('Залежність дисперсії від степеня апроксимуючого полінома')
    plt.grid(True)

    # 2. Графік апроксимації + прогноз
    x_dense = [1 + i * (26 / 399) for i in range(400)]
    y_dense = polynomial(x_dense, coef)

    plt.figure(figsize=(9, 5))
    plt.scatter(x, y, label='Фактичні дані')
    plt.plot(x_dense, y_dense, label=f'МНК поліном m={optimal_m}')
    plt.scatter(x_future, y_future, marker='x', s=100, label='Прогноз на 3 місяці')
    plt.xlabel('Номер місяця')
    plt.ylabel('Температура')
    plt.title('Апроксимація температур методом найменших квадратів')
    plt.grid(True)
    plt.legend()

    # 3. Графіки похибок для m = 1..10
    for m in range(1, max_m + 1):
        error = [yt - ya for yt, ya in zip(y, approximations[m])]
        plt.figure(figsize=(8, 5))
        plt.plot(x, error, marker='o')
        plt.axhline(0, linewidth=1)
        plt.xlabel('Номер місяця')
        plt.ylabel('Похибка')
        plt.title(f'Похибка апроксимації для m = {m}')
        plt.grid(True)

    plt.show()


if __name__ == '__main__':
    main()
