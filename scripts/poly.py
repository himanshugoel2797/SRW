def evaluate(coeffs, x):
    """Evaluate a polynomial at x using Horner's method.

    coeffs are ordered highest-degree-first, e.g. [1, 0, -1] is x^2 - 1.
    """
    result = 0
    for c in coeffs:
        result = result * x + c
    return result
