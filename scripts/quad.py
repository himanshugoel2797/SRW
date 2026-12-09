import math


def roots(a, b, c):
    """Return the two real roots of a*x^2 + b*x + c as a tuple sorted ascending."""
    disc = b * b - 4 * a * c
    sq = math.sqrt(disc)
    r1 = (-b - sq) / (2 * a)
    r2 = (-b + sq) / (2 * a)
    return tuple(sorted((r1, r2)))
