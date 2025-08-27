# Steepest descent method for two variables
import sympy as sp

# Step 1: Define variables
x, y = sp.symbols('x y')

# Step 2: Take function input (example: x**2 + y**2 - 4*x - 6*y)
func_input = input("Enter function in terms of x and y: ")
f = sp.sympify(func_input)

# Step 3: Gradient (partial derivatives)
df_dx = sp.diff(f, x)
df_dy = sp.diff(f, y)

# Step 4: Initial guesses
x_val = float(input("Enter initial x value: "))
y_val = float(input("Enter initial y value: "))

# Step 5: Learning rates (lambda values)
lx = float(input("Enter lambda_x value: "))
ly = float(input("Enter lambda_y value: "))

iterations = 0
max_iter = 10000

while iterations < max_iter:
    # Calculate gradients at current point
    grad_x = df_dx.subs({x: x_val, y: y_val})
    grad_y = df_dy.subs({x: x_val, y: y_val})

    # Stop if gradient is close to zero
    if abs(grad_x) < 1e-6 and abs(grad_y) < 1e-6:
        break

    # Update rules
    x_new = x_val - lx * grad_x
    y_new = y_val - ly * grad_y

    print(f"Iteration {iterations+1}: x = {x_new}, y = {y_new}, grad=({grad_x}, {grad_y})")

    x_val, y_val = x_new, y_new
    iterations += 1

print("Total iterations:", iterations)
print("Final (x, y) approx:", (x_val, y_val))
