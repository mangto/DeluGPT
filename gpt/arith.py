"""
Synthetic arithmetic practice documents (Korean + English), for teaching the base model to calculate.

Each document is a "worksheet": a header plus 20-60 lines of exact, verified arithmetic:
addition/subtraction up to 7 digits, multiplication up to 4x3 digits (sometimes with the
distributive-law steps written out), division with remainder, decimals, powers, multi-step
expressions with intermediate results, and short word problems.
"""
import random

HEADERS_KO = ["계산 연습", "연산 문제", "다음을 계산하시오.", "사칙연산 연습", "수학 연습 문제", ""]
HEADERS_EN = ["Arithmetic practice", "Calculate the following.", "Math drills", "Worked examples", ""]


def _num(rng, max_digits):
    d = rng.choices(range(1, max_digits + 1), weights=[max_digits + 1 - i for i in range(1, max_digits + 1)])[0]
    return rng.randint(10 ** (d - 1) if d > 1 else 0, 10 ** d - 1)


def _mul_sym(rng):
    return rng.choice(["×", "×", "*"])


def line_add(rng, ko):
    a, b = _num(rng, 7), _num(rng, 7)
    return f"{a} + {b} = {a + b}"


def line_sub(rng, ko):
    a, b = _num(rng, 7), _num(rng, 7)
    if rng.random() < 0.8 and b > a:
        a, b = b, a
    return f"{a} - {b} = {a - b}"


def line_mul(rng, ko):
    a, b = _num(rng, 4), _num(rng, 3)
    return f"{a} {_mul_sym(rng)} {b} = {a * b}"


def line_mul_steps(rng, ko):
    a, b = rng.randint(11, 999), rng.randint(11, 99)
    t, o = b - b % 10, b % 10
    m = _mul_sym(rng)
    if o == 0:
        return f"{a} {m} {b} = {a * b}"
    return f"{a} {m} {b} = {a} {m} {t} + {a} {m} {o} = {a * t} + {a * o} = {a * b}"


def line_div(rng, ko):
    b = rng.randint(2, 99)
    q = _num(rng, 4)
    if rng.random() < 0.5:
        return f"{b * q} ÷ {b} = {q}"
    r = rng.randint(1, b - 1)
    n = b * q + r
    if ko:
        return f"{n} ÷ {b} = {q} 나머지 {r}"
    return f"{n} ÷ {b} = {q} remainder {r}"


def line_decimal(rng, ko):
    p = rng.choice([1, 2])
    a, b = rng.randint(0, 99999) / 10 ** p, rng.randint(0, 99999) / 10 ** p
    op = rng.choice(["+", "-"])
    c = a + b if op == "+" else a - b
    return f"{a:.{p}f} {op} {b:.{p}f} = {c:.{p}f}"


def line_power(rng, ko):
    if rng.random() < 0.6:
        a = rng.randint(2, 99)
        return f"{a}^2 = {a * a}"
    a, e = rng.randint(2, 12), rng.randint(3, 6)
    return f"{a}^{e} = {a ** e}"


def line_chain(rng, ko):
    a, b, c = rng.randint(1, 999), rng.randint(1, 999), rng.randint(2, 99)
    m = _mul_sym(rng)
    form = rng.randrange(3)
    if form == 0:
        return f"({a} + {b}) {m} {c} = {a + b} {m} {c} = {(a + b) * c}"
    if form == 1:
        hi, lo = max(a, b), min(a, b)
        return f"({hi} - {lo}) {m} {c} = {hi - lo} {m} {c} = {(hi - lo) * c}"
    return f"{a} + {b} {m} {c} = {a} + {b * c} = {a + b * c}"


def line_word(rng, ko):
    a, b = rng.randint(2, 500), rng.randint(2, 500)
    k = rng.randrange(4)
    if ko:
        if k == 0:
            return f"사과가 {a}개 있었는데 {b}개를 더 샀다. 사과는 모두 {a} + {b} = {a + b}개이다."
        if k == 1:
            a, b = max(a, b), min(a, b)
            return f"{a}원이 있었는데 {b}원을 썼다. 남은 돈은 {a} - {b} = {a - b}원이다."
        if k == 2:
            n = rng.randint(2, 30)
            return f"한 상자에 연필이 {n}자루씩 들어 있다. {a}상자에는 연필이 {a} × {n} = {a * n}자루 있다."
        n = rng.randint(2, 30)
        return f"사탕 {a * n}개를 {n}명이 똑같이 나누면 한 사람당 {a * n} ÷ {n} = {a}개씩 받는다."
    if k == 0:
        return f"Sam has {a} marbles and finds {b} more. Now Sam has {a} + {b} = {a + b} marbles."
    if k == 1:
        a, b = max(a, b), min(a, b)
        return f"A shop had {a} books and sold {b}. It has {a} - {b} = {a - b} books left."
    if k == 2:
        n = rng.randint(2, 30)
        return f"Each box holds {n} pens. {a} boxes hold {a} × {n} = {a * n} pens."
    n = rng.randint(2, 30)
    return f"If {a * n} cookies are shared equally by {n} children, each gets {a * n} ÷ {n} = {a} cookies."


KINDS = [(line_add, 5), (line_sub, 4), (line_mul, 4), (line_mul_steps, 2), (line_div, 3),
         (line_decimal, 2), (line_power, 1), (line_chain, 2), (line_word, 2)]


def make_doc(rng: random.Random) -> str:
    ko = rng.random() < 0.5
    header = rng.choice(HEADERS_KO if ko else HEADERS_EN)
    funcs, weights = zip(*KINDS)
    if rng.random() < 0.5:  # single-topic worksheet
        funcs, weights = [rng.choices(funcs, weights)[0]], [1]
    lines = [rng.choices(funcs, weights)[0](rng, ko) for _ in range(rng.randint(20, 60))]
    numbered = rng.random() < 0.4
    if numbered:
        lines = [f"{i + 1}. {l}" for i, l in enumerate(lines)]
    body = "\n".join(lines)
    return f"{header}\n\n{body}" if header else body


def iter_docs(seed: int, batch: int = 2000):
    rng = random.Random(seed)
    while True:
        yield [make_doc(rng) for _ in range(batch)]


if __name__ == "__main__":
    r = random.Random(0)
    for _ in range(3):
        print(make_doc(r)[:600], "\n" + "=" * 40)
