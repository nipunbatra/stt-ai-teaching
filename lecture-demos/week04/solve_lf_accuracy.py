"""
Solving for Labeling Function Accuracies
=========================================
This demo shows how Snorkel estimates LF accuracy from agreement patterns.

Given observed agreement rates between LF pairs, we solve for individual accuracies.

Run: python solve_lf_accuracy.py
"""

import numpy as np

print("=" * 60)
print("SOLVING FOR LF ACCURACIES FROM AGREEMENT PATTERNS")
print("=" * 60)

# =============================================================================
# The Setup
# =============================================================================

print("\n📊 OBSERVED AGREEMENT RATES:")
print("-" * 40)

# These are the observed agreement rates between LF pairs
# Agreement = P(both correct) + P(both wrong)
#           = α_i * α_j + (1-α_i) * (1-α_j)

agree_12 = 0.74  # LF1 and LF2 agree 74% of the time
agree_13 = 0.71  # LF1 and LF3 agree 71% of the time
agree_23 = 0.78  # LF2 and LF3 agree 78% of the time

print(f"  LF₁ & LF₂ agree: {agree_12:.0%}")
print(f"  LF₁ & LF₃ agree: {agree_13:.0%}")
print(f"  LF₂ & LF₃ agree: {agree_23:.0%}")

print("\n📐 THE EQUATIONS:")
print("-" * 40)
print("  α₁α₂ + (1-α₁)(1-α₂) = 0.74")
print("  α₁α₃ + (1-α₁)(1-α₃) = 0.71")
print("  α₂α₃ + (1-α₂)(1-α₃) = 0.78")
print("\n  3 equations, 3 unknowns → solvable!")

# =============================================================================
# Method 1: Iterative Solution
# =============================================================================

print("\n" + "=" * 60)
print("METHOD 1: EXACT ALGEBRAIC SOLUTION")
print("=" * 60)

def agreement(a_i, a_j):
    """Expected agreement rate given two LF accuracies."""
    return a_i * a_j + (1 - a_i) * (1 - a_j)

# Substitute β = 2α - 1 (β = 0 means coin-flip LF, β = 1 means perfect LF).
# Then α_iα_j + (1-α_i)(1-α_j) = (1 + β_iβ_j) / 2, i.e.  β_iβ_j = 2·agree_ij - 1.
c12, c13, c23 = 2 * agree_12 - 1, 2 * agree_13 - 1, 2 * agree_23 - 1
print(f"\n  β₁β₂ = {c12:.2f},  β₁β₃ = {c13:.2f},  β₂β₃ = {c23:.2f}")

# Multiply two products and divide by the third: β₁² = (β₁β₂)(β₁β₃)/(β₂β₃)
β1 = np.sqrt(c12 * c13 / c23)
β2 = np.sqrt(c12 * c23 / c13)
β3 = np.sqrt(c13 * c23 / c12)
α1, α2, α3 = (1 + β1) / 2, (1 + β2) / 2, (1 + β3) / 2   # take the α > 0.5 root
print(f"  β₁={β1:.3f}, β₂={β2:.3f}, β₃={β3:.3f}")
print(f"  → α₁={α1:.3f}, α₂={α2:.3f}, α₃={α3:.3f}")

# =============================================================================
# Verify Solution
# =============================================================================

print("\n" + "=" * 60)
print("VERIFICATION")
print("=" * 60)

print(f"\n  Final solution:")
print(f"    α₁ = {α1:.3f}  (LF₁ is correct {α1:.0%} of the time)")
print(f"    α₂ = {α2:.3f}  (LF₂ is correct {α2:.0%} of the time)")
print(f"    α₃ = {α3:.3f}  (LF₃ is correct {α3:.0%} of the time)")

print(f"\n  Predicted agreement rates:")
print(f"    LF₁ & LF₂: {agreement(α1, α2):.3f} (observed: {agree_12})")
print(f"    LF₁ & LF₃: {agreement(α1, α3):.3f} (observed: {agree_13})")
print(f"    LF₂ & LF₃: {agreement(α2, α3):.3f} (observed: {agree_23})")

# =============================================================================
# Method 2: Direct Optimization
# =============================================================================

print("\n" + "=" * 60)
print("METHOD 2: SCIPY OPTIMIZATION")
print("=" * 60)

from scipy.optimize import minimize

def objective(alphas):
    """Sum of squared errors between predicted and observed agreements."""
    a1, a2, a3 = alphas
    pred_12 = agreement(a1, a2)
    pred_13 = agreement(a1, a3)
    pred_23 = agreement(a2, a3)
    return (pred_12 - agree_12)**2 + (pred_13 - agree_13)**2 + (pred_23 - agree_23)**2

result = minimize(
    objective,
    x0=[0.7, 0.7, 0.7],  # initial guess
    bounds=[(0.5, 1.0), (0.5, 1.0), (0.5, 1.0)]  # accuracies between 50% and 100%
)

print(f"\n  Optimization result:")
print(f"    α₁ = {result.x[0]:.4f}")
print(f"    α₂ = {result.x[1]:.4f}")
print(f"    α₃ = {result.x[2]:.4f}")
print(f"    Final error: {result.fun:.10f}")

print("\n" + "=" * 60)
print("KEY INSIGHT")
print("=" * 60)
print("""
  Snorkel estimates LF accuracies WITHOUT knowing true labels!

  It only needs:
    - The label matrix (which LFs voted what on each example)
    - Counts of agreements/disagreements between LF pairs

  This is the magic of weak supervision!
""")
