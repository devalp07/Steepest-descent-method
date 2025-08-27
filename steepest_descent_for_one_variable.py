import sympy as sp

# Steepest Descent Method for One Variable

z = sp.symbols('z')

# Take function as input
func_input = input("Enter function in terms of z (e.g. z**2 - 4*z - 10): ")
f = sp.sympify(func_input)

# Derivative (gradient)
df = sp.diff(f, z)

# User input for initial guess and step size
x = float(input("Enter the initial x value: "))
l = float(input("Enter the lambda (step size) value: "))

iterations = 0
max_iter = 10000

while iterations < max_iter:
    grad = df.subs(z, x)   # gradient at current x
    if abs(grad) < 0.000001:   # stopping condition
        break
    x_new = x - l * grad
    print(f"Iteration {iterations+1}: x = {x_new}, grad = {grad}")
    x = x_new
    iterations += 1

print("Total iterations:", iterations)
print("Final x (approx):", x)
