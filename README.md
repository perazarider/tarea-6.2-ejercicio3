# tarea-6.2-ejercicio3
import numpy as np
import matplotlib.pyplot as plt

# Sistema de ecuaciones:
# y1 = y (posición), y2 = y' (velocidad)
# dy1/dt = y2
# dy2/dt = -2*y2 - 5*y1

def f(t, Y):
    y1, y2 = Y
    dy1 = y2
    dy2 = -2*y2 - 5*y1
    return np.array([dy1, dy2])

def runge_kutta_4_system(f, t0, Y0, t_end, h):
    t_vals = [t0]; Y_vals = [Y0]
    t, Y = t0, np.array(Y0)
    while t < t_end:
        k1 = f(t, Y)
        k2 = f(t + h/2, Y + h/2*k1)
        k3 = f(t + h/2, Y + h/2*k2)
        k4 = f(t + h, Y + h*k3)
        Y = Y + h*(k1 + 2*k2 + 2*k3 + k4)/6
        t += h
        t_vals.append(t); Y_vals.append(Y)
    return np.array(t_vals), np.array(Y_vals)

# Condiciones iniciales
t_vals, Y_vals = runge_kutta_4_system(f, 0, [1,0], 5, 0.1)
y1_vals = Y_vals[:,0]  # posición

# Gráfica
plt.figure(figsize=(8,5))
plt.plot(t_vals, y1_vals, 'bo-', label="Posición (RK4)")
plt.xlabel("Tiempo (s)")
plt.ylabel("Posición y (m)")
plt.title("Método de Runge-Kutta - Resorte amortiguado")
plt.legend(); plt.grid(True); plt.tight_layout()
plt.savefig("rk4_resorte.png")
plt.show()

# Resultados en puntos clave
print(f"y(0.5s) ≈ {y1_vals[int(0.5/0.1)]:.4f}")
print(f"y(1.0s) ≈ {y1_vals[int(1.0/0.1)]:.4f}")
print(f"y(2.0s) ≈ {y1_vals[int(2.0/0.1)]:.4f}")
print(f"y(5.0s) ≈ {y1_vals[-1]:.4f}")
