"""
Robotic arm efficiency optimization.

Finds the speed v (in m/s) that maximizes the efficiency F(v) of a robotic arm
within its operating range [0, 2] m/s. It does this two ways:
  1. Analytically, using calculus (first and second derivative tests).
  2. Numerically, by evaluating F on a very fine grid and picking the largest value.
It then compares the two results and plots F(v) and F'(v).
"""

import sympy as sp, numpy as np, matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. Define the function symbolically
# ---------------------------------------------------------------------------
v = sp.symbols('v')                    # symbolic variable: speed v
F = v**3 - 6*v**2 + 9*v + 1            # efficiency function F(v), in %

# First derivative F'(v) (slope) and second derivative F''(v) (concavity)
F1, F2 = sp.diff(F, v), sp.diff(F, v, 2)

# ---------------------------------------------------------------------------
# 2. Find and classify critical points
# ---------------------------------------------------------------------------
# Critical points are where the slope is zero: solve F'(v) = 0
crit = sp.solve(F1, v)

# Second derivative test:
#   F''(c) < 0 -> curve is concave down -> local maximum
#   otherwise  -> treated as a local minimum (F''(c) > 0 means concave up)
kind = {c: "Max" if F2.subs(v, c) < 0 else "Min" for c in crit}

print("F'(v) =", F1, "| F''(v) =", F2)
print("Critical v =", crit)

# Print the function value, concavity and classification at each critical point
for c in crit:
    print(f"v={c}  F={F.subs(v, c)}  F''={F2.subs(v, c)}  -> {kind[c]}")

# ---------------------------------------------------------------------------
# 3. Find the optimal speed within the operating range [0, 2]
# ---------------------------------------------------------------------------
# On a closed interval, the maximum occurs either at a critical point inside
# the interval or at one of the endpoints. So the candidates are:
#   - critical points with 0 <= c <= 2
#   - the endpoints 0 and 2
# max(..., key=...) picks the candidate with the highest F value.
vo = max([c for c in crit if 0 <= c <= 2] + [0, 2], key=lambda s: F.subs(v, s))
print(f"Optimal v = {vo} m/s, Max F = {F.subs(v, vo)} %")

# ---------------------------------------------------------------------------
# 4. Numerical check
# ---------------------------------------------------------------------------
# Create 200,001 evenly spaced speeds between 0 and 2 (step = 0.00001)
grid = np.linspace(0, 2, 200001)

# lambdify turns the symbolic F into a fast NumPy function;
# evaluate it on the grid and take the speed where F is largest
vn = grid[np.argmax(sp.lambdify(v, F, 'numpy')(grid))]

# Percentage difference between the calculus answer and the numeric answer
# (guarded against division by zero if the numeric optimum is v = 0)
err = (float(vo) - vn) / vn * 100 if vn else 0.0
print(f"Check: calc v={float(vo):.3f}, numeric v={vn:.3f}, error={err:+.2f}%")

# ---------------------------------------------------------------------------
# 5. Plot F(v) and F'(v)
# ---------------------------------------------------------------------------
# Plotting range is a bit wider than [0, 2] so both critical points are visible
t = np.linspace(-0.5, 4.5, 300)

# Two stacked subplots sharing the same x-axis (speed)
fig, axs = plt.subplots(2, 1, figsize=(7.5, 7), sharex=True)

# Loop over both panels: top = F(v) in navy, bottom = F'(v) in orange
for ax, g, n, col in zip(axs, (F, F1), ("F(v)", "F'(v)"), ("navy", "darkorange")):
    # Draw the curve
    ax.plot(t, sp.lambdify(v, g, 'numpy')(t), color=col, lw=2, label=n)
    # Mark the critical points: red for maxima, green for minima
    ax.scatter(crit, [g.subs(v, c) for c in crit], s=70, zorder=5,
               color=["red" if kind[c] == "Max" else "green" for c in crit])
    ax.grid(True, alpha=0.6)
    ax.legend(loc="upper left")

# Label each critical point on the top plot with its type and coordinates.
# Max labels are offset up-right, Min labels down-left, so they don't overlap the curve.
for c in crit:
    axs[0].annotate(f"Local {kind[c]} ({c}, {F.subs(v, c)})", (c, F.subs(v, c)),
                    textcoords="offset points", xytext=(10, 12) if kind[c] == "Max" else (-35, -22))

# Note the operating range on the top plot
axs[0].text(0.15, 9.5, "Operating range [0, 2]")

# Horizontal line at 0 on the derivative plot: where F'(v) crosses it
# are exactly the critical points
axs[1].axhline(0, color="black", lw=0.9)

# Titles and axis labels
axs[0].set_title("Robotic arm efficiency vs speed")
axs[1].set_title("First derivative (zeros = critical points)")
axs[0].set_ylabel("Efficiency F (%)")
axs[1].set_ylabel("F'(v)")
axs[1].set_xlabel("Speed v (m/s)")

plt.tight_layout()   # prevent labels/titles from overlapping
plt.show()
