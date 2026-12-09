import math


def cross_product(o, a, b):
    return (a[0] - o[0]) * (b[2] - o[2]) - (a[2] - o[2]) * (b[0] - o[0])


def is_strongly_convex(points, max_angle=180):
    if len(points) < 3:
        return False
    thres_deg = max_angle
    sorted_points = sorted(points, key=lambda p: (p[0], p[2]))

    lower = []
    for p in sorted_points:
        while len(lower) >= 2 and cross_product(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(sorted_points):
        while len(upper) >= 2 and cross_product(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]

    def get_angle(a, b, c):

        ba = (a[0] - b[0], a[2] - b[2])
        bc = (c[0] - b[0], c[2] - b[2])

        dot_prod = ba[0] * bc[0] + ba[1] * bc[1]
        mag_ba = math.sqrt(ba[0] ** 2 + ba[1] ** 2)
        mag_bc = math.sqrt(bc[0] ** 2 + bc[1] ** 2)

        if mag_ba == 0 or mag_bc == 0:
            return 0
        cosine_angle = max(-1.0, min(1.0, dot_prod / (mag_ba * mag_bc)))
        angle_rad = math.acos(cosine_angle)
        return math.degrees(angle_rad)

    if len(hull) != len(points):
        return False

    n = len(hull)
    for i in range(n):
        prev_p = hull[i - 1]
        curr_p = hull[i]
        next_p = hull[(i + 1) % n]

        angle = get_angle(prev_p, curr_p, next_p)

        if angle > thres_deg:
            return False

    return True
