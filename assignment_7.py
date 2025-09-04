#Name-Eklavya Chauhan
#Roll no-2311067
#Question 1
import math
from mylib import Bisection, RegulaFalsi, NewtonRaphson

# Define function and derivative
def f(x):
    return 3*x + math.sin(x) - math.exp(x)

def df(x):
    return 3 + math.cos(x) - math.exp(x)

# Clear output file (don’t shadow f!)
with open("output1.txt", "w") as out:
    out.write("Root Finding Methods Comparison (Ques1)\n")
    out.write("="*80 + "\n\n")

# Interval and tolerance
a, b = -1.5, 1.5
tol = 1e-6

# Solve with different methods
bisect_solver = Bisection(f, a, b, tol=tol, outfile="output1.txt")
root_bis, iter_bis = bisect_solver.solve()

falsi_solver = RegulaFalsi(f, a, b, tol=tol, outfile="output1.txt")
root_falsi, iter_falsi = falsi_solver.solve()

newton_solver = NewtonRaphson(f, df, x0=0.0, tol=tol, outfile="output1.txt")
root_newton, iter_newton = newton_solver.solve()

# Print to console
print(f"Newton-Raphson: Root ≈ {root_newton:.6f}, Iterations = {iter_newton}")
print("\n=== Convergence Rate Comparison ===")
print(f"Bisection iterations:      {iter_bis}")
print(f"Regula Falsi iterations:   {iter_falsi}")
print(f"Newton-Raphson iterations: {iter_newton}")

# Append convergence comparison to file
with open("output1.txt", "a") as out:
    out.write("\n=== Convergence Rate Comparison ===\n")
    out.write(f"Bisection iterations:      {iter_bis}\n")
    out.write(f"Regula Falsi iterations:   {iter_falsi}\n")
    out.write(f"Newton-Raphson iterations: {iter_newton}\n")

#Ques2
from mylib import FixedPoint

# Define g(x) for f(x) = x^2 - 2x - 3
def g(x):
    return math.sqrt(2*x + 3)   # I chose 2x+3 to ensure convergence

# Clear output file
with open("output2.txt", "w") as out:
    out.write("Fixed Point Iteration for f(x) = x^2 - 2x - 3\n")
    out.write("="*80 + "\n\n")

# Initial guess
x0 = 2.0   # near the positive root
tol = 1e-6

# Solver
fixed_solver = FixedPoint(g, x0=x0, tol=tol, outfile="output2.txt")
root_fixed, iter_fixed = fixed_solver.solve()

print(f"\n\nFixed Point Method: Root ≈ {root_fixed:.6f}, Iterations = {iter_fixed}")


