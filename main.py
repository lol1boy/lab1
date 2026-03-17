import requests
import numpy as np
import matplotlib.pyplot as plt
# ------------------------------
# 1. Запит до Open-Elevation API
# ------------------------------
url = "https://api.open-elevation.com/api/v1/lookup?locations=48.164214,%2024.536044|48.164983,%2024.534836|48.165605,%2024.534068|48.166228,%2024.532915|48.166777,%2024.531927|48.167326,%2024.530884|48.167011,%2024.530061|48.166053,%2024.528039|48.166655,%2024.526064|48.166497,%2024.523574|48.166128,%2024.520214|48.165416,%2024.517170|48.164546,%2024.514640|48.163412,%2024.512980|48.162331,%2024.511715|48.162015,%2024.509462|48.162147,%2024.506932|48.161751,%2024.504244|48.161197,%2024.501793|48.160580,%2024.500537|48.160250,%2024.500106"
response = requests.get(url)
data = response.json()
latitudes = [point["latitude"] for point in data["results"]]
longitudes = [point["longitude"] for point in data["results"]]
print("Широти:")
print(latitudes)
print("Довготи:")
print(longitudes)
# ------------------------------
# 3. Побудова графіка маршруту
# ------------------------------
plt.figure()
plt.plot(longitudes, latitudes, marker='o')
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Маршрут за GPS координатами")
plt.grid(True)
plt.show()
elevations = [point["elevation"] for point in data["results"]]
print("\nВисоти (м):")
print(elevations)
# ------------------------------
# 2. Обчислення відстаней (Haversine)
# ------------------------------
coords = [(point["latitude"], point["longitude"]) for point in data["results"]]
def haversine(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)

    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlambda/2)**2
    return 2*R*np.arctan2(np.sqrt(a), np.sqrt(1-a))

distances = [0]
for i in range(1, len(coords)):
    d = haversine(*coords[i-1], *coords[i])
    distances.append(distances[-1] + d)

print("\nКумулятивні відстані (м):")
print(distances)

x = np.array(distances)
y = np.array(elevations)

# ------------------------------
# 3. Кубічний сплайн (натуральний)
# ------------------------------
n = len(x)
h = np.diff(x)

print("\nІнтервали h:")
print(h)

# Тридіагональна система
A = np.zeros(n)
B = np.zeros(n)
C = np.zeros(n)
D = np.zeros(n)

B[0] = 1
B[-1] = 1

for i in range(1, n-1):
    A[i] = h[i-1]
    B[i] = 2*(h[i-1] + h[i])
    C[i] = h[i]
    D[i] = 6*((y[i+1]-y[i])/h[i] - (y[i]-y[i-1])/h[i-1])

print("\nКоефіцієнти системи:")
print("A:", A)
print("B:", B)
print("C:", C)
print("D:", D)

# Метод прогонки
for i in range(1, n):
    m = A[i]/B[i-1]
    B[i] = B[i] - m*C[i-1]
    D[i] = D[i] - m*D[i-1]

M = np.zeros(n)
M[-1] = D[-1]/B[-1]

for i in range(n-2, -1, -1):
    M[i] = (D[i] - C[i]*M[i+1]) / B[i]

print("\nДругі похідні M:")
print(M)

# ------------------------------
# 4. Обчислення коефіцієнтів сплайна
# ------------------------------

a = y[:-1]
b = np.zeros(n-1)
c = M[:-1]/2
d = np.zeros(n-1)

for i in range(n-1):
    b[i] = (y[i+1]-y[i])/h[i] - h[i]*(2*M[i] + M[i+1])/6
    d[i] = (M[i+1]-M[i])/(6*h[i])

print("\nКоефіцієнти сплайна:")
for i in range(n-1):
    print(f"Інтервал {i}:")
    print(f"a={a[i]}, b={b[i]}, c={c[i]}, d={d[i]}")

# ------------------------------
# 5. Табуляція 500 точок
# ------------------------------
def spline_eval(xi):
    for i in range(n-1):
        if x[i] <= xi <= x[i+1]:
            dx = xi - x[i]
            return a[i] + b[i]*dx + c[i]*dx**2 + d[i]*dx**3
    return None

xx = np.linspace(x[0], x[-1], 500)
yy = np.array([spline_eval(xi) for xi in xx])

print("\nТабульовані значення (перші 10):")
print(yy[:10])

# ------------------------------
# 6. Градієнт (%)
# ------------------------------

def spline_derivative(xi):
    for i in range(n-1):
        if x[i] <= xi <= x[i+1]:
            dx = xi - x[i]
            return b[i] + 2*c[i]*dx + 3*d[i]*dx**2
    return 0

grad = np.array([spline_derivative(xi) for xi in xx]) * 100

print("\nГрадієнт (%) перші 10:")
print(grad[:10])

# ------------------------------
# 7. Кумулятивна енергія підйому
# ------------------------------
mass = 80
g = 9.81
energy = [0]

for i in range(1, len(xx)):
    dh = yy[i] - yy[i-1]
    if dh > 0:
        energy.append(energy[-1] + mass*g*dh)
    else:
        energy.append(energy[-1])

energy = np.array(energy)

print("\nКумулятивна енергія (Дж) останнє значення:")
print(energy[-1])

# ------------------------------
# 8. Похибка апроксимації
# ------------------------------

approx = np.array([spline_eval(xi) for xi in x])
error = np.abs(approx - y)

print("\nПохибка в вузлах:")
print(error)
print("Сумарна похибка:", np.sum(error))

# ------------------------------
# 9. Візуалізація
# ------------------------------

plt.figure()
plt.plot(x, y, 'o', label="GPS точки")
plt.plot(xx, yy, label="Кубічний сплайн")
plt.title("Профіль висоти")
plt.legend()
plt.show()
plt.figure()
plt.plot(xx, grad)
plt.title("Градієнт (%)")
plt.show()
plt.figure()
plt.plot(xx, energy)
plt.title("Кумулятивна енергія (Дж)")
plt.show()