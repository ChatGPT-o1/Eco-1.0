"""Plug-in: simple Python functions, graded by running unit tests.  learner.py ... --tasks examples/py_tasks.py

Level 1: one-line arithmetic and list basics; level 2 adds conditions and strings; level 3+ adds small loops.
Constants vary (x plus 7, x plus 12, ...), and about 1 in 5 questions is held out for testing, so the test asks
for functions it never practised writing. Only pass/fail from the tests is given back (verify).
"""

import json
import math
import os
import re
import subprocess
import sys
import tempfile

T = [  # (level, signature, description, reference(k) -> function, test inputs)
    (1, "f(x)", "returns x plus {k}", lambda k: lambda x: x + k, [(0,), (5,), (-3,)]),
    (1, "f(x)", "returns x minus {k}", lambda k: lambda x: x - k, [(0,), (9,), (-2,)]),
    (1, "f(x)", "returns x times {k}", lambda k: lambda x: x * k, [(1,), (4,), (-2,)]),
    (1, "f(x)", "returns the square of x", lambda k: lambda x: x * x, [(3,), (-4,), (0,)]),
    (1, "f(xs)", "returns the first element of the list xs", lambda k: lambda xs: xs[0], [([3, 1, 2],), ([7],)]),
    (1, "f(xs)", "returns the length of the list xs", lambda k: len, [([3, 1, 2],), ([],), ([5, 5],)]),
    (2, "f(x)", "returns True if x is even and False otherwise", lambda k: lambda x: x % 2 == 0, [(4,), (7,), (0,)]),
    (2, "f(a, b)", "returns the larger of a and b", lambda k: max, [(3, 9), (10, 2), (-1, -5)]),
    (2, "f(x)", "returns the absolute value of x", lambda k: abs, [(-7,), (3,), (0,)]),
    (2, "f(xs)", "returns the sum of the list xs", lambda k: sum, [([1, 2, 3],), ([],), ([-4, 4, 10],)]),
    (2, "f(s)", "returns the string s in upper case", lambda k: str.upper, [("cat",), ("Hi there",)]),
    (2, "f(s)", "returns the string s reversed", lambda k: lambda s: s[::-1], [("abc",), ("hello",), ("",)]),
    (2, "f(s)", "returns the string s repeated {k} times", lambda k: lambda s: s * k, [("ab",), ("x",)]),
    (3, "f(s)", "returns the number of vowels in the string s",
     lambda k: lambda s: sum(c in "aeiou" for c in s), [("banana",), ("sky",), ("education",)]),
    (3, "f(xs)", "returns the largest number in the list xs", lambda k: max, [([3, 9, 2],), ([-5, -1],)]),
    (3, "f(xs)", "returns the sum of the even numbers in the list xs",
     lambda k: lambda xs: sum(x for x in xs if x % 2 == 0), [([1, 2, 3, 4],), ([5, 7],), ([10],)]),
    (3, "f(n)", "returns n factorial", lambda k: math.factorial, [(0,), (3,), (5,)]),
    (3, "f(s)", "returns True if the string s is a palindrome and False otherwise",
     lambda k: lambda s: s == s[::-1], [("racecar",), ("hello",), ("",)]),
    (3, "f(xs)", "returns the list xs sorted from smallest to largest", lambda k: sorted, [([3, 1, 2],), ([],)]),
]


def pyfunc(rng, level):
    lvl, sig, desc, ref, inputs = rng.choice([t for t in T if t[0] <= min(level, 3)])
    k = rng.randint(2, 4) if "repeated" in desc else rng.randint(1, 20)
    fn = ref(k)
    tests = [f"assert f({', '.join(map(repr, args))}) == {fn(*args)!r}" for args in inputs]
    return f"Write a Python function {sig} that {desc.format(k=k)}.", json.dumps(tests)


TASKS = {"pyfunc": pyfunc}
FEEDBACK = {"pyfunc": "verify"}
SUFFIX = {"pyfunc": " Reply with only the code."}


def _code(reply):
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", reply, re.S)
    if m:
        return m[0]
    m = re.search(r"```(?:python|py)?\s*\n(.*)", reply, re.S)
    return m.group(1) if m else reply


def _limits():
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
    resource.setrlimit(resource.RLIMIT_AS, (1 << 29, 1 << 29))


def check(name, reply, gold):
    prog = _code(reply) + "\n\n" + "\n".join(json.loads(gold)) + "\n"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "solution.py")
        with open(path, "w") as fh:
            fh.write(prog)
        try:
            r = subprocess.run([sys.executable, "-I", path], cwd=d, capture_output=True, timeout=5,
                               preexec_fn=_limits, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return 0.0
    return float(r.returncode == 0)
