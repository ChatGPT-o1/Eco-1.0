"""Example plug-in: two new tasks defined in a few lines. Use with  learner.py ... --tasks examples/my_tasks.py

A task is a function (rng, level) -> (question, answer). Optionally give a checker (here: Roman numerals are graded
by converting the reply back to a number, so any correct spelling counts) and a feedback mode per task.
"""

ROMAN = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
         (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def to_roman(n):
    out = ""
    for v, s in ROMAN:
        while n >= v:
            out, n = out + s, n - v
    return out


def roman(rng, level):
    n = rng.randint(1, [10, 40, 100, 400, 2000][level - 1])
    return f"Write {n} in Roman numerals.", to_roman(n)


def weekday(rng, level):
    d, k = rng.choice(DAYS), rng.randint(1, [3, 7, 14, 30, 100][level - 1])
    return f"What day of the week is it {k} days after {d.capitalize()}?", DAYS[(DAYS.index(d) + k) % 7]


TASKS = {"roman": roman, "weekday": weekday}
FEEDBACK = {"roman": "reveal", "weekday": "verify"}  # the base model never gets Roman numerals right, so show it


def check(name, reply, gold):
    import re
    if name == "roman":
        m = re.findall(r"\b[MDCLXVI]+\b", reply.upper())
        return float(bool(m) and m[0] == gold)
    m = re.findall(r"\b(" + "|".join(DAYS) + r")\b", reply.lower())
    return float(bool(m) and m[0] == gold)
