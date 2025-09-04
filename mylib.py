#Name-Eklavya Chauhan
#Roll No- 2311067
#My Library
#This library contains classes for complex numbers, random number generation, Gauss-Jordan elimination, LU decomposition using Crout's method, Cholesky decomposition, Cholesky decomposition, Jacobi method, Gauss-Seidel method, and root-finding methods (Bisection, Regula Falsi, Newton-Raphson, Fixed Point Iteration).
import numpy as np
import math

class MyComplex:
    def __init__(self, real, imag=0.0):
        self.r = real
        self.i = imag

    def display_cmplx(self):
        print(f"{self.r} + {self.i}j")

    def add_cmplx(self, c1, c2):
        self.r = c1.r + c2.r
        self.i = c1.i + c2.i
        return MyComplex(self.r, self.i)

    def sub_cmplx(self, c1, c2):
        self.r = c1.r - c2.r
        self.i = c1.i - c2.i
        return MyComplex(self.r, self.i)

    def mul_cmplx(self, c1, c2):
        self.r = c1.r * c2.r - c1.i * c2.i
        self.i = c1.i * c2.r + c1.r * c2.i
        return MyComplex(self.r, self.i)

    def mod_cmplx(self):
        return np.sqrt(self.r**2 + self.i**2)
class random_number:
    def __init__(self, a=1103515245, c=12345, m=32768, seed=1):
    
        #Linear Congruential Generator: X_{n+1} = (a * X_n + c) mod m

        #Parameters: a, c, m : LCG parameters, seed : initial seed value
       
        self.a = a
        self.c = c
        self.m = m
        self.state = seed

    def next(self):
        """Generate the next random number (integer)."""
        self.state = (self.a * self.state + self.c) % self.m
        return self.state

    def next_float(self):
        """Generate the next random number as a float in [0, 1)."""
        return self.next() / self.m

    def generate_floats(self, n):
        """Generate a NumPy array of n floats in [0, 1)."""
        return np.array([self.next_float() for _ in range(n)])
class GaussJordan:
    def __init__(self, filename):
        # Read matrix from file
        self.A = []
        with open(filename, "r") as f:
            for line in f:
                if line.strip():
                    row = list(map(float, line.split()))
                    self.A.append(row)
        self.n = len(self.A)

    def print_matrix(self, step=""): # Print the current state of the matrix
        if step:
            print(step)
        for row in self.A:
            print(row)
        print()

    def solve(self): # Perform Gauss-Jordan elimination
        n = self.n # Number of equations
        if n == 0:
            print("No equations to solve.")
            return []
        
        A = self.A  # Augmented matrix

        self.print_matrix("Initial Augmented Matrix:")

        for i in range(n):
            # Partial pivoting
            max_row = max(range(i, n), key=lambda r: abs(A[r][i])) # Find the row with the largest pivot element
            if max_row != i:
                A[i], A[max_row] = A[max_row], A[i] # Swap rows
                self.print_matrix(f"After swapping rows {i+1} and {max_row+1}:")
            # Normalize pivot row
            pivot = A[i][i]
            for k in range(len(A[i])): # Normalize the pivot row
                A[i][k] /= pivot 
            self.print_matrix(f"After normalizing rows{i+1}:") # Print the matrix after normalization
            # Eliminate other rows
            for j in range(n): # Eliminate the current column in all other rows
                if j != i:
                    factor = A[j][i]
                    for k in range(len(A[j])): # Subtract the pivot row from the current row
                        A[j][k] -= factor * A[i][k]
            self.print_matrix(f"After eliminating column{i+1}:") # Print the matrix after elimination

        # Extract solution
        solution = [A[i][-1] for i in range(n)]
        print("Final Reduced Row Echelon Form:")    # Print the final reduced row echelon form
        self.print_matrix()
        print("Solution Vector:", solution) # Extract the solution vector
        return solution
import itertools
class LUdecomposition: # Class for LU decomposition using Crout's method
    def __init__(self, filename):
        self.matrix = self._read_matrix(filename)
        self.A = self.crout_decomp(self.matrix) # Perform Crout's decomposition on the matrix
    def _read_matrix(self, filename):
        A = []
        with open(filename, "r") as f:
            for line in f:
                if line.strip():
                    row = list(map(float, line.split()))
                    A.append(row)
        return np.array(A)
    def crout_decomp(self, M):
        n = M.shape[0]
        L = [[0.0 for _ in range(n)] for _ in range(n)]
        U = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]  # U with diagonal = 1
        for j in range(n):
            # Compute column j of L
            for i in range(j, n): # Lower triangle of L
                sum_l = sum(L[i][k] * U[k][j] for k in range(j))
                L[i][j] = M[i][j] - sum_l

            # Compute row j of U
            for i in range(j+1, n): # Upper triangle of U
                sum_u = sum(L[j][k] * U[k][i] for k in range(j))
                U[j][i] = (M[j][i] - sum_u) / L[j][j]
        # Store in a single matrix A
        A = [[0.0 for _ in range(n)] for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i >= j:   # Lower part (L)
                    A[i][j] = L[i][j]
                else:        # Upper part (U)
                    A[i][j] = U[i][j]
        return A
    def get_storage_matrix(self):
        #Return the storage matrix A (containing L and U).
        return self.A

class Cholesky:
    # Class for solving linear systems using Cholesky decomposition
    def __init__(self, filename):
        # Load augmented matrix from file
        self.coeffs, self.rhs = self._read_augmented(filename)
        self.n = len(self.coeffs)

    def _read_augmented(self, filename):
        # Read augmented matrix (A|b) from file
        A, b = [], []
        with open(filename, "r") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                row = [float(x) for x in parts]
                A.append(row[:-1])   # coefficient matrix
                b.append(row[-1])    # RHS
        return A, b

    def _cholesky_factor(self):
        # Perform Cholesky decomposition: A = L * L^T
        n = self.n
        L = [[0.0 for _ in range(n)] for _ in range(n)]
        for i in range(n):
            for j in range(i + 1):
                total = 0.0
                for k in range(j):
                    total += L[i][k] * L[j][k]
                if i == j:
                    L[i][j] = math.sqrt(self.coeffs[i][i] - total)
                else:
                    L[i][j] = (self.coeffs[i][j] - total) / L[j][j]
        return L

    def forward_substitution(self, L, b):
        # Solve L y = b
        n = len(b)
        y = [0.0 for _ in range(n)]
        for i in range(n):
            s = sum(L[i][j] * y[j] for j in range(i)) # Sum of products for forward substitution
            y[i] = (b[i] - s) / L[i][i]
        return y

    def backward_substitution(self, U, y):
        # Solve U x = y
        n = len(y)
        x = [0.0 for _ in range(n)]
        for i in reversed(range(n)):
            s = sum(U[i][j] * x[j] for j in range(i+1, n)) # Sum of products for backward substitution
            x[i] = (y[i] - s) / U[i][i]
        return x

    def solve(self):
        # Main solver function
        L = self._cholesky_factor()
        y = self.forward_substitution(L, self.rhs)
        Lt = [list(row) for row in zip(*L)]  # Transpose of L
        x = self.backward_substitution(Lt, y)
        return x

    def save_solution(self, outfile):
        # Write solution to file
        sol = self.solve()
        with open(outfile, "w") as f:
            f.write("Solution vector x:\n")
            for i, val in enumerate(sol, start=1):
                f.write(f"x{i} = {val:.6f}\n")

class Jacobi:
    def __init__(self, filename, tol=1e-6, max_iter=1000):
        self.A, self.b = self._load_augmented(filename)
        self.n = len(self.A)
        self.tol = tol
        self.max_iter = max_iter
        self.A, self.b = self._make_diagonally_dominant(self.A, self.b)

    def _load_augmented(self, filename):
        A, b = [], []
        with open(filename, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                nums = [float(x) for x in line.split()]
                A.append(nums[:-1])
                b.append(nums[-1])
        return A, b

    def _make_diagonally_dominant(self, A, b):
        n = len(A)
        A_new, b_new = [], []
        used = set()
        for i in range(n):
            best_row, max_val = None, -1
            for r in range(n):
                if r in used:
                    continue
                if abs(A[r][i]) > max_val:
                    max_val = abs(A[r][i])
                    best_row = r
            used.add(best_row)
            A_new.append(A[best_row])
            b_new.append(b[best_row])
        return A_new, b_new

    def step(self, guess):
        nxt = [0.0] * self.n
        for i in range(self.n):
            s = 0.0
            for j in range(self.n):
                if j != i:
                    s += self.A[i][j] * guess[j]
            nxt[i] = (self.b[i] - s) / self.A[i][i]
        return nxt

    def solve(self, f):
        x_curr = [0.0] * self.n
        f.write("Iteration Table (Jacobi Method)\n")
        header = "k\t" + "\t".join([f"x{i+1}" for i in range(self.n)])
        f.write(header + "\n")
        f.write("0\t" + "\t".join(f"{val:.6f}" for val in x_curr) + "\n")

        for k in range(1, self.max_iter + 1):
            x_next = self.step(x_curr)
            f.write(f"{k}\t" + "\t".join(f"{val:.6f}" for val in x_next) + "\n")
            err = max(abs(x_next[i] - x_curr[i]) for i in range(self.n))
            if err < self.tol:
                f.write("\nApproximate solution: " + str([round(val, 6) for val in x_next]) + "\n\n")
                return x_next
            x_curr = x_next

        f.write("\nJacobi method did not converge\n\n")
        return x_curr
 
class Jacobi:
    def __init__(self, filename, tol=1e-6, max_iter=1000):
        self.A, self.b = self._load_augmented(filename)
        self.n = len(self.A)
        self.tol = tol
        self.max_iter = max_iter
        self.A, self.b = self._make_diagonally_dominant(self.A, self.b)

    def _load_augmented(self, filename):
        A, b = [], []
        with open(filename, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                nums = [float(x) for x in line.split()]
                A.append(nums[:-1])
                b.append(nums[-1])
        return A, b

    def _make_diagonally_dominant(self, A, b):
        n = len(A)
        for perm in itertools.permutations(range(n)):
            A_perm = [A[i] for i in perm]
            b_perm = [b[i] for i in perm]
            ok = True
            for i in range(n):
                diag = abs(A_perm[i][i])
                off_diag = sum(abs(A_perm[i][j]) for j in range(n) if j != i)
                if diag < off_diag:
                    ok = False
                    break
            if ok:
                return A_perm, b_perm
        raise RuntimeError("Cannot rearrange into diagonally dominant form")

    def step(self, guess):
        nxt = [0.0] * self.n
        for i in range(self.n):
            s = sum(self.A[i][j] * guess[j] for j in range(self.n) if j != i)
            nxt[i] = (self.b[i] - s) / self.A[i][i]
        return nxt

    def solve(self):
        x_curr = [0.0] * self.n
        for k in range(1, self.max_iter + 1):
            x_next = self.step(x_curr)
            err = max(abs(x_next[i] - x_curr[i]) for i in range(self.n))
            if err < self.tol:
                return x_next
            x_curr = x_next
        raise RuntimeError("Jacobi method did not converge")


class GaussSeidel:
    def __init__(self, filename, tol=1e-6, max_steps=1000):
        A, b = self._load_augmented(filename)
        self.coeffs, self.rhs = self._make_diagonally_dominant(A, b)
        self.n = len(self.coeffs)
        self.tol = tol
        self.max_steps = max_steps

    def _load_augmented(self, filename):
        with open(filename, "r") as f:
            lines = [list(map(float, line.replace("−", "-").split())) for line in f if line.strip()]
        A = [row[:-1] for row in lines]
        b = [row[-1] for row in lines]
        return A, b

    def _make_diagonally_dominant(self, A, b):
        n = len(A)
        for perm in itertools.permutations(range(n)):
            A_perm = [A[i] for i in perm]
            b_perm = [b[i] for i in perm]
            ok = True
            for i in range(n):
                diag = abs(A_perm[i][i])
                off_diag = sum(abs(A_perm[i][j]) for j in range(n) if j != i)
                if diag < off_diag:
                    ok = False
                    break
            if ok:
                return A_perm, b_perm
        raise RuntimeError("Cannot rearrange into diagonally dominant form")

    def solve(self):
        x_curr = [0.0] * self.n
        for step in range(self.max_steps):
            x_old = x_curr.copy()
            for i in range(self.n):
                before = sum(self.coeffs[i][j] * x_curr[j] for j in range(i))
                after = sum(self.coeffs[i][j] * x_old[j] for j in range(i+1, self.n))
                x_curr[i] = (self.rhs[i] - before - after) / self.coeffs[i][i]
            err = max(abs(x_curr[k] - x_old[k]) for k in range(self.n))
            if err < self.tol:
                return x_curr
        raise RuntimeError("Gauss-Seidel did not converge")

class Bisection:
    def __init__(self, func, a, b, tol=1e-6, max_iter=1000, max_expand=50, outfile="output1.txt"):
        self.func = func
        self.left = a
        self.right = b
        self.tol = tol
        self.max_iter = max_iter
        self.max_expand = max_expand
        self.outfile = outfile
        self._bracket_steps = []

    def _find_bracket(self):
        a, b = self.left, self.right
        fa, fb = self.func(a), self.func(b)
        steps = 0

        while fa * fb > 0 and steps < self.max_expand:
            interval = b - a
            a = a - 0.5 * interval
            b = b + 0.5 * interval
            fa, fb = self.func(a), self.func(b)
            steps += 1
            self._bracket_steps.append((steps, a, b, fa, fb))

        if fa * fb > 0:
            raise ValueError("Could not bracket root within expansion limit.")

        self.left, self.right = a, b

    def solve(self):
        self._find_bracket()
        a, b = self.left, self.right
        fa, fb = self.func(a), self.func(b)

        with open(self.outfile, "a") as f:   # append mode
            # Bracketing info
            if self._bracket_steps:
                f.write("Bracketing expansions:\n")
                f.write(f"{'Step':<6}{'a':<15}{'b':<15}{'f(a)':<15}{'f(b)':<15}\n")
                f.write("-" * 70 + "\n")
                for step, a_b, b_b, fa_b, fb_b in self._bracket_steps:
                    f.write(f"{step:<6}{a_b:<15.6f}{b_b:<15.6f}{fa_b:<15.6e}{fb_b:<15.6e}\n")
                f.write("\n")
            f.write(f"Final Bracket Interval: [{self.left:.6f}, {self.right:.6f}]\n\n")

            f.write("==Bisection method==\n\n")
            header = f"{'Iter':<6}{'a':<15}{'f(a)':<15}{'b':<15}{'f(b)':<15}{'midpoint':<15}{'f(midpoint)':<15}\n"
            f.write(header)
            f.write("-" * len(header) + "\n")

            for iteration in range(1, self.max_iter + 1):
                midpoint = 0.5 * (a + b)
                fm = self.func(midpoint)

                f.write(f"{iteration:<6}{a:<15.6f}{fa:<15.6e}{b:<15.6f}{fb:<15.6e}{midpoint:<15.6f}{fm:<15.6e}\n")

                if abs(fm) < self.tol or (b - a) / 2 < self.tol:
                    f.write("\n")
                    f.write(f"Root ≈ {midpoint:.6f} found in {iteration} iterations\n")
                    f.write("="*80 + "\n\n")
                    return midpoint, iteration

                if fa * fm < 0:
                    b, fb = midpoint, fm
                else:
                    a, fa = midpoint, fm

        raise RuntimeError("Bisection did not converge within maximum iterations.")


class RegulaFalsi:
    def __init__(self, func, a, b, tol=1e-6, max_iter=1000, max_expand=50, outfile="output1.txt"):
        self.func = func
        self.left = a
        self.right = b
        self.tol = tol
        self.max_iter = max_iter
        self.max_expand = max_expand
        self.outfile = outfile
        self._bracket_steps = []

    def _find_bracket(self):
        a, b = self.left, self.right
        fa, fb = self.func(a), self.func(b)
        steps = 0

        while fa * fb > 0 and steps < self.max_expand:
            interval = b - a
            a = a - 0.5 * interval
            b = b + 0.5 * interval
            fa, fb = self.func(a), self.func(b)
            steps += 1
            self._bracket_steps.append((steps, a, b, fa, fb))

        if fa * fb > 0:
            raise ValueError("Could not bracket root within expansion limit.")

        self.left, self.right = a, b

    def solve(self):
        self._find_bracket()
        a, b = self.left, self.right
        fa, fb = self.func(a), self.func(b)

        with open(self.outfile, "a") as f:
            if self._bracket_steps:
                f.write("Bracketing expansions:\n")
                f.write(f"{'Step':<6}{'a':<15}{'b':<15}{'f(a)':<15}{'f(b)':<15}\n")
                f.write("-" * 70 + "\n")
                for step, a_b, b_b, fa_b, fb_b in self._bracket_steps:
                    f.write(f"{step:<6}{a_b:<15.6f}{b_b:<15.6f}{fa_b:<15.6e}{fb_b:<15.6e}\n")
                f.write("\n")
            f.write(f"Final Bracket Interval: [{self.left:.6f}, {self.right:.6f}]\n\n")

            f.write("==Regula Falsi method==\n\n")
            header = f"{'Iter':<6}{'a':<15}{'f(a)':<15}{'b':<15}{'f(b)':<15}{'c(false)':<15}{'f(c)':<15}\n"
            f.write(header)
            f.write("-" * len(header) + "\n")

            for iteration in range(1, self.max_iter + 1):
                c = (a * fb - b * fa) / (fb - fa)
                fc = self.func(c)

                f.write(f"{iteration:<6}{a:<15.6f}{fa:<15.6e}{b:<15.6f}{fb:<15.6e}{c:<15.6f}{fc:<15.6e}\n")

                if abs(fc) < self.tol:
                    f.write("\n")
                    f.write(f"Root ≈ {c:.6f} found in {iteration} iterations\n")
                    f.write("="*80 + "\n\n")
                    return c, iteration

                if fa * fc < 0:
                    b, fb = c, fc
                else:
                    a, fa = c, fc

        raise RuntimeError("Regula Falsi did not converge within maximum iterations.")
class NewtonRaphson:
    def __init__(self, func, dfunc, x0=1.0, tol=1e-6, max_iter=1000, outfile="output1.txt"):
        self.func = func # f(x) function
        self.dfunc = dfunc
        self.x0 = x0
        self.tol = tol
        self.max_iter = max_iter
        self.outfile = outfile

    def solve(self):
        x = self.x0
        with open(self.outfile, "a") as f: # append mode
            f.write("==Newton-Raphson method==\n\n")
            header = f"{'Iter':<6}{'x_n':<15}{'f(x_n)':<15}{'f\'(x_n)':<15}{'x_(n+1)':<15}{'|x_(n+1)-x_n|':<15}\n"
            f.write(header)
            f.write("-" * len(header) + "\n")

            for iteration in range(1, self.max_iter + 1): # Iteration loop
                fx = self.func(x)
                dfx = self.dfunc(x)

                if abs(dfx) < 1e-14: #  Prevent division by zero
                    raise ZeroDivisionError("Derivative too small (risk of divergence).")

                x_new = x - fx / dfx # Newton-Raphson formula
                error = abs(x_new - x)

                f.write(f"{iteration:<6}{x:<15.6f}{fx:<15.6e}{dfx:<15.6e}{x_new:<15.6f}{error:<15.6e}\n") # Log iteration details

                if error < self.tol or abs(fx) < self.tol: # Check convergence
                    f.write("\n")
                    f.write(f"Root ≈ {x_new:.6f} found in {iteration} iterations\n")
                    f.write("="*80 + "\n\n")
                    return x_new, iteration

                x = x_new

        raise RuntimeError("Newton-Raphson did not converge within maximum iterations.")
class FixedPoint:
    def __init__(self, gfunc, x0=1.0, tol=1e-6, max_iter=1000, outfile="output1.txt"):
        self.gfunc = gfunc # g(x) function for fixed point iteration
        self.x0 = x0
        self.tol = tol
        self.max_iter = max_iter
        self.outfile = outfile

    def solve(self):
        x = self.x0
        with open(self.outfile, "a") as f: # append mode
            f.write("==Fixed Point Iteration Method==\n\n")
            f.write("Iteration scheme:  x_(n+1) = g(x_n)\n")
            f.write("Stopping criteria: |x_(n+1) - x_n| < tol\n\n")

            header = f"{'Iter':<6}{'x_n':<15}{'g(x_n)':<15}{'|x_(n+1)-x_n|':<15}\n"
            f.write(header)
            f.write("-" * len(header) + "\n")

            for iteration in range(1, self.max_iter + 1): # Iteration loop
                x_new = self.gfunc(x)
                error = abs(x_new - x)

                f.write(f"{iteration:<6}{x:<15.6f}{x_new:<15.6f}{error:<15.6e}\n") # Log iteration details

                if error < self.tol: # Check convergence
                    f.write("\n")
                    f.write(f"Root ≈ {x_new:.6f} found in {iteration} iterations\n")
                    f.write("="*80 + "\n\n")
                    return x_new, iteration

                x = x_new

        raise RuntimeError("Fixed Point Iteration did not converge within maximum iterations.")