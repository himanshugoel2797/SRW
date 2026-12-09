import math


def roots(a, b, c):
    """Return the two real roots of a*x^2 + b*x + c, sorted ascending."""
    disc = math.sqrt(b * b - 4 * a * c)
    r1 = (-b - disc) / (2 * a)
    r2 = (-b + disc) / (2 * a)
    return tuple(sorted((r1, r2)))
