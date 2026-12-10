"""Safe deterministic math evaluator with spoken numbers, Indian units (lakh/crore/rupees), and unit conversions."""

from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass
from typing import Any

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

def _safe_log(x: float, base: float | None = None) -> float:
    if x <= 0:
        raise SafeMathError("Logarithm input must be positive.")
    if base is None:
        return math.log10(x)
    if base <= 0 or base == 1:
        raise SafeMathError("Logarithm base must be positive and not 1.")
    return math.log(x, base)


def _safe_ln(x: float) -> float:
    if x <= 0:
        raise SafeMathError("Natural log input must be positive.")
    return math.log(x)


def _safe_log2(x: float) -> float:
    if x <= 0:
        raise SafeMathError("Logarithm input must be positive.")
    return math.log2(x)


def _safe_sqrt(x: float) -> float:
    if x < 0:
        raise SafeMathError("Square root input cannot be negative.")
    return math.sqrt(x)


def _safe_fact(x: float) -> float:
    if x < 0 or not float(x).is_integer() or x > 170:
        raise SafeMathError("Factorial requires a whole number between 0 and 170.")
    return float(math.factorial(int(x)))


def _safe_avg(*args: float) -> float:
    if not args:
        raise SafeMathError("Average requires at least one number.")
    return sum(args) / len(args)


_SAFE_FUNCS = {
    "sqrt": _safe_sqrt,
    "cbrt": math.cbrt,
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
    "log": _safe_log,
    "ln": _safe_ln,
    "log2": _safe_log2,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "radians": math.radians,
    "degrees": math.degrees,
    "fact": _safe_fact,
    "factorial": _safe_fact,
    "avg": _safe_avg,
    "min": min,
    "max": max,
}

_SAFE_CONSTS = {
    "pi": math.pi,
}

_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

_SCALES = {
    "hundred": 100,
    "thousand": 1_000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "lacs": 100_000,
    "million": 1_000_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
    "billion": 1_000_000_000,
}

# Unit conversion table: (canonical_unit, category) -> linear factor to base (m, g, s, MB) or special temp
_LINEAR_UNITS: dict[str, tuple[str, float, str]] = {
    "km": ("length", 1000.0, "kilometres"),
    "kilometer": ("length", 1000.0, "kilometres"),
    "kilometers": ("length", 1000.0, "kilometres"),
    "kilometre": ("length", 1000.0, "kilometres"),
    "kilometres": ("length", 1000.0, "kilometres"),
    "m": ("length", 1.0, "metres"),
    "meter": ("length", 1.0, "metres"),
    "meters": ("length", 1.0, "metres"),
    "metre": ("length", 1.0, "metres"),
    "metres": ("length", 1.0, "metres"),
    "cm": ("length", 0.01, "centimetres"),
    "centimeter": ("length", 0.01, "centimetres"),
    "centimeters": ("length", 0.01, "centimetres"),
    "mm": ("length", 0.001, "millimetres"),
    "mile": ("length", 1609.344, "miles"),
    "miles": ("length", 1609.344, "miles"),
    "mi": ("length", 1609.344, "miles"),
    "ft": ("length", 0.3048, "feet"),
    "foot": ("length", 0.3048, "feet"),
    "feet": ("length", 0.3048, "feet"),
    "inch": ("length", 0.0254, "inches"),
    "inches": ("length", 0.0254, "inches"),
    "yd": ("length", 0.9144, "yards"),
    "yard": ("length", 0.9144, "yards"),
    "yards": ("length", 0.9144, "yards"),
    "kg": ("mass", 1000.0, "kilograms"),
    "kilogram": ("mass", 1000.0, "kilograms"),
    "kilograms": ("mass", 1000.0, "kilograms"),
    "g": ("mass", 1.0, "grams"),
    "gram": ("mass", 1.0, "grams"),
    "grams": ("mass", 1.0, "grams"),
    "lb": ("mass", 453.59237, "pounds"),
    "lbs": ("mass", 453.59237, "pounds"),
    "pound": ("mass", 453.59237, "pounds"),
    "pounds": ("mass", 453.59237, "pounds"),
    "oz": ("mass", 28.349523, "ounces"),
    "ounce": ("mass", 28.349523, "ounces"),
    "ounces": ("mass", 28.349523, "ounces"),
    "l": ("volume", 1.0, "litres"),
    "litre": ("volume", 1.0, "litres"),
    "litres": ("volume", 1.0, "litres"),
    "liter": ("volume", 1.0, "litres"),
    "liters": ("volume", 1.0, "litres"),
    "ml": ("volume", 0.001, "millilitres"),
    "gal": ("volume", 3.785411784, "gallons"),
    "gallon": ("volume", 3.785411784, "gallons"),
    "gallons": ("volume", 3.785411784, "gallons"),
    "gb": ("data", 1024.0, "GB"),
    "mb": ("data", 1.0, "MB"),
    "kb": ("data", 1.0 / 1024.0, "KB"),
    "tb": ("data", 1024.0 * 1024.0, "TB"),
    "s": ("time", 1.0, "seconds"),
    "sec": ("time", 1.0, "seconds"),
    "secs": ("time", 1.0, "seconds"),
    "second": ("time", 1.0, "seconds"),
    "seconds": ("time", 1.0, "seconds"),
    "min": ("time", 60.0, "minutes"),
    "mins": ("time", 60.0, "minutes"),
    "minute": ("time", 60.0, "minutes"),
    "minutes": ("time", 60.0, "minutes"),
    "hr": ("time", 3600.0, "hours"),
    "hrs": ("time", 3600.0, "hours"),
    "hour": ("time", 3600.0, "hours"),
    "hours": ("time", 3600.0, "hours"),
    "day": ("time", 86400.0, "days"),
    "days": ("time", 86400.0, "days"),
    "week": ("time", 604800.0, "weeks"),
    "weeks": ("time", 604800.0, "weeks"),
    "mps": ("speed", 1.0, "m/s"),
    "kmh": ("speed", 1000.0 / 3600.0, "km/h"),
    "kmph": ("speed", 1000.0 / 3600.0, "km/h"),
    "kph": ("speed", 1000.0 / 3600.0, "km/h"),
    "mph": ("speed", 1609.344 / 3600.0, "mph"),
}

_TEMP_ALIASES = {
    "c": "c", "celsius": "c", "centigrade": "c",
    "f": "f", "fahrenheit": "f",
    "k": "k", "kelvin": "k",
}


class SafeMathError(ValueError):
    """Raised when an expression cannot be safely parsed or evaluated."""


def _safe_eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
        return float(_SAFE_CONSTS[node.id])
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_safe_eval_ast(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _safe_eval_ast(node.left)
        right = _safe_eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise SafeMathError("Exponent is too large.")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise SafeMathError("Cannot divide by zero.")
        return float(_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        if node.keywords:
            raise SafeMathError("Keyword arguments not allowed.")
        args = [_safe_eval_ast(a) for a in node.args]
        return float(_SAFE_FUNCS[node.func.id](*args))
    raise SafeMathError("Unsupported math expression.")


def safe_eval_expression(expr: str) -> float:
    """Safely evaluate a math expression AST using only whitelisted ops/functions (zero eval/exec)."""
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise SafeMathError("Could not parse math expression.") from exc
    val = _safe_eval_ast(tree)
    if not math.isfinite(val):
        raise SafeMathError("Result is not finite.")
    return val


def format_indian_number(val: float, is_currency: bool = False) -> str:
    """Format a number cleanly (with Indian lakh/crore comma grouping when >= 1000)."""
    rounded = round(val, 4)
    if abs(rounded - round(rounded)) < 1e-9:
        int_part = int(round(rounded))
        dec_part = ""
    else:
        s = f"{rounded:.4f}".rstrip("0").rstrip(".")
        if "." in s:
            ip, dec = s.split(".", 1)
            int_part = int(ip)
            dec_part = "." + dec
        else:
            int_part = int(s)
            dec_part = ""

    sign = "-" if int_part < 0 else ""
    digits = str(abs(int_part))
    if len(digits) > 3:
        last3 = digits[-3:]
        rest = digits[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        formatted_int = ",".join(reversed(groups)) + "," + last3
    else:
        formatted_int = digits

    prefix = "₹" if is_currency else ""
    return f"{sign}{prefix}{formatted_int}{dec_part}"


def _words_to_numbers(text: str) -> str:
    """Replace spoken English & Indian number phrases (including '2 lakh', 'two crore') with numeric literals."""
    tokens = text.split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        # Handle "<numeric> <scale>" like "2.5 lakh" or "3 crore"
        if re.fullmatch(r"\d+(?:\.\d+)?", tok) and i + 1 < len(tokens) and tokens[i + 1] in _SCALES:
            num = float(tok)
            i += 1
            while i < len(tokens) and tokens[i] in _SCALES:
                num *= _SCALES[tokens[i]]
                i += 1
            out.append(str(int(num) if num.is_integer() else num))
            continue

        # Handle word-based numbers ("two lakh fifty thousand")
        if tok in _UNITS or tok in _SCALES or tok in {"half", "quarter"}:
            if tok == "half":
                out.append("0.5")
                i += 1
                continue
            if tok == "quarter":
                out.append("0.25")
                i += 1
                continue
            total = 0
            current = 0
            consumed = False
            while i < len(tokens):
                w = tokens[i]
                if w == "and" and consumed and i + 1 < len(tokens) and (tokens[i + 1] in _UNITS or tokens[i + 1] in _SCALES):
                    i += 1
                    continue
                if w in _UNITS:
                    current += _UNITS[w]
                    consumed = True
                elif w == "hundred":
                    current = (current or 1) * 100
                    consumed = True
                elif w in _SCALES:
                    scale = _SCALES[w]
                    if current == 0 and total == 0:
                        current = 1
                    total += (current or 1) * scale
                    current = 0
                    consumed = True
                else:
                    break
                i += 1
            out.append(str(total + current))
            continue

        out.append(tok)
        i += 1
    return " ".join(out)


@dataclass
class MathResult:
    expression: str
    value: float
    formatted: str
    spoken: str
    is_currency: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "expression": self.expression,
            "value": self.value,
            "formatted": self.formatted,
            "spoken": self.spoken,
            "is_currency": self.is_currency,
        }


def _try_evaluate_math_single(raw_text: str, last_value: float | None = None) -> MathResult | None:
    """Detect and evaluate spoken/typed math, percentages, splits, and unit conversions. Returns None if not math."""
    txt = (raw_text or "").strip().lower().rstrip(".!?")
    if not txt:
        return None

    is_currency = bool(re.search(r"(₹|\brupees?\b|\brs\.?\b|\binr\b)", txt))
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", txt)
    cleaned = cleaned.replace("₹", " ")
    cleaned = re.sub(r"\b(rupees?|rs\.?|inr|people|persons|ways|friends|equal|equally)\b", " ", cleaned)
    cleaned = re.sub(r"^(?:what'?s|what is|calculate|compute|evaluate|find|how much is|convert)\s+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    # Follow-up math referencing previous answer ("and times 3", "plus 500", "divide that by 2", "divide it with 3")
    if last_value is not None:
        last_str = str(int(last_value) if float(last_value).is_integer() else last_value)
        m_follow = re.match(
            r"^(?:and\s+)?(times|multiplied by|\*|x|plus|\+|minus|-|divided by|divide by|/|over|to the power(?: of)?|\*\*|\^)\s+(.+)$",
            cleaned,
        )
        if m_follow:
            cleaned = f"{last_str} {m_follow.group(1)} {m_follow.group(2)}"
        elif re.search(r"\b(that|it|result|answer)\b", cleaned):
            cleaned = re.sub(r"\b(that|it|result|answer)\b", last_str, cleaned)

    cleaned = _words_to_numbers(cleaned)

    # 0a. Discount / off / tax / GST / tip patterns
    if m_disc := re.match(
        r"^([-+]?\d+(?:\.\d+)?)\s*(?:percent|%)\s*(?:off|discount)(?:\s+(?:on|of|from))?\s+([-+]?\d+(?:\.\d+)?)$",
        cleaned,
    ):
        pct, price = float(m_disc.group(1)), float(m_disc.group(2))
        val = price * (1.0 - pct / 100.0)
        fmt = format_indian_number(val, is_currency=is_currency)
        spoken_val = fmt.replace("₹", "") + (" rupees" if is_currency else "")
        return MathResult(
            expression=f"{format_indian_number(price, is_currency)} - {pct:g}%",
            value=val,
            formatted=fmt,
            spoken=f"After {pct:g} percent off, that is {spoken_val}.",
            is_currency=is_currency,
        )

    if m_disc_rev := re.match(
        r"^([-+]?\d+(?:\.\d+)?)\s+(?:with|after|minus|less)\s+(?:a\s+)?([-+]?\d+(?:\.\d+)?)\s*(?:percent|%)\s*(?:off|discount)?$",
        cleaned,
    ):
        price, pct = float(m_disc_rev.group(1)), float(m_disc_rev.group(2))
        val = price * (1.0 - pct / 100.0)
        fmt = format_indian_number(val, is_currency=is_currency)
        spoken_val = fmt.replace("₹", "") + (" rupees" if is_currency else "")
        return MathResult(
            expression=f"{format_indian_number(price, is_currency)} - {pct:g}%",
            value=val,
            formatted=fmt,
            spoken=f"After {pct:g} percent discount, that is {spoken_val}.",
            is_currency=is_currency,
        )

    if m_markup := re.match(
        r"^(?:add\s+)?([-+]?\d+(?:\.\d+)?)\s*(?:percent|%)\s*(?:gst|tax|tip|vat|interest|markup|extra)?\s*(?:on|to|for)\s+([-+]?\d+(?:\.\d+)?)$",
        cleaned,
    ):
        pct, price = float(m_markup.group(1)), float(m_markup.group(2))
        val = price * (1.0 + pct / 100.0)
        fmt = format_indian_number(val, is_currency=is_currency)
        spoken_val = fmt.replace("₹", "") + (" rupees" if is_currency else "")
        return MathResult(
            expression=f"{format_indian_number(price, is_currency)} + {pct:g}%",
            value=val,
            formatted=fmt,
            spoken=f"With {pct:g} percent added, the total is {spoken_val}.",
            is_currency=is_currency,
        )

    if m_markup_rev := re.match(
        r"^([-+]?\d+(?:\.\d+)?)\s+(?:plus|with)\s+([-+]?\d+(?:\.\d+)?)\s*(?:percent|%)(?:\s+(?:gst|tax|tip|vat|interest|markup))?$",
        cleaned,
    ):
        price, pct = float(m_markup_rev.group(1)), float(m_markup_rev.group(2))
        val = price * (1.0 + pct / 100.0)
        fmt = format_indian_number(val, is_currency=is_currency)
        spoken_val = fmt.replace("₹", "") + (" rupees" if is_currency else "")
        return MathResult(
            expression=f"{format_indian_number(price, is_currency)} + {pct:g}%",
            value=val,
            formatted=fmt,
            spoken=f"The total is {spoken_val}.",
            is_currency=is_currency,
        )

    # 1. Unit conversion: "<num> <unit_a> to/in <unit_b>"
    if m_conv := re.match(r"^([-+]?\d+(?:\.\d+)?)\s*([a-z]+)\s+(?:to|in|into|as)\s+([a-z]+)$", cleaned):
        num = float(m_conv.group(1))
        u_from = m_conv.group(2)
        u_to = m_conv.group(3)
        if u_from in _LINEAR_UNITS and u_to in _LINEAR_UNITS:
            cat1, f1, _ = _LINEAR_UNITS[u_from]
            cat2, f2, name2 = _LINEAR_UNITS[u_to]
            if cat1 == cat2:
                res_val = (num * f1) / f2
                fmt = format_indian_number(res_val, is_currency=False)
                expr = f"{format_indian_number(num)} {u_from} -> {name2}"
                return MathResult(
                    expression=expr,
                    value=res_val,
                    formatted=f"{fmt} {name2}",
                    spoken=f"{format_indian_number(num)} {u_from} is {fmt} {name2}.",
                    is_currency=False,
                )
        if u_from in _TEMP_ALIASES and u_to in _TEMP_ALIASES:
            tf, tt = _TEMP_ALIASES[u_from], _TEMP_ALIASES[u_to]
            c_val = num if tf == "c" else ((num - 32.0) * 5.0 / 9.0 if tf == "f" else num - 273.15)
            out_val = c_val if tt == "c" else (c_val * 9.0 / 5.0 + 32.0 if tt == "f" else c_val + 273.15)
            unit_lbl = {"c": "degrees Celsius", "f": "degrees Fahrenheit", "k": "Kelvin"}[tt]
            fmt = format_indian_number(out_val)
            return MathResult(
                expression=f"{num} {tf.upper()} -> {tt.upper()}",
                value=out_val,
                formatted=f"{fmt} {tt.upper()}",
                spoken=f"That is {fmt} {unit_lbl}.",
            )

    # 2. Split X between/among Y
    if m_split := re.match(r"^split\s+([-+]?\d+(?:\.\d+)?)\s+(?:between|among|by)\s+([-+]?\d+(?:\.\d+)?)$", cleaned):
        a, b = float(m_split.group(1)), float(m_split.group(2))
        if b == 0:
            raise SafeMathError("Cannot split by zero.")
        res_val = a / b
        fmt = format_indian_number(res_val, is_currency=is_currency)
        return MathResult(
            expression=f"{format_indian_number(a, is_currency)} / {format_indian_number(b)}",
            value=res_val,
            formatted=fmt,
            spoken=f"Each gets {fmt}.",
            is_currency=is_currency,
        )

    # 3. Verb-first phrases & natural shortcuts
    expr = cleaned
    if m_sub := re.match(r"^subtract\s+(.+?)\s+from\s+(.+)$", expr):
        expr = f"({m_sub.group(2)}) - ({m_sub.group(1)})"
    elif m_add := re.match(r"^add\s+(.+)$", expr):
        parts = [p.strip() for p in re.split(r"\s*(?:,|\band\b|\bplus\b|\bto\b|\bwith\b)\s*", m_add.group(1)) if p.strip()]
        if len(parts) >= 2:
            expr = " + ".join(f"({p})" for p in parts)
    elif m_mul := re.match(r"^multiply\s+(.+?)\s+(?:by|and|with)\s+(.+)$", expr):
        expr = f"({m_mul.group(1)}) * ({m_mul.group(2)})"
    elif m_div := re.match(r"^divide\s+(.+?)\s+(?:by|with|into|over)\s+(.+)$", expr):
        expr = f"({m_div.group(1)}) / ({m_div.group(2)})"
    elif m_avg := re.match(r"^(?:average|mean)\s+of\s+(.+)$", expr):
        parts = [p.strip() for p in re.split(r"\s*(?:,|\band\b|\s)\s*", m_avg.group(1)) if p.strip()]
        if len(parts) >= 1:
            expr = f"avg({', '.join(parts)})"

    expr = re.sub(r"\b(?:0\.5|half)\s+of\s+([-+]?\d+(?:\.\d+)?)", r"(0.5 * \1)", expr)
    expr = re.sub(r"\b(?:0\.25|quarter)\s+of\s+([-+]?\d+(?:\.\d+)?)", r"(0.25 * \1)", expr)
    expr = re.sub(r"\b(?:double|twice)(?:\s+of)?\s+([-+]?\d+(?:\.\d+)?)", r"(2 * \1)", expr)
    expr = re.sub(r"\btriple(?:\s+of)?\s+([-+]?\d+(?:\.\d+)?)", r"(3 * \1)", expr)

    # 4. Percentage: "15 percent of 2400" / "15% of 2400"
    expr = re.sub(r"(\d+(?:\.\d+)?)\s*(?:percent|%)\s+of\s+", r"(\1 / 100) * ", expr)
    expr = re.sub(r"(\d+(?:\.\d+)?)\s*(?:percent|%)", r"(\1 / 100)", expr)

    # 5. Functions & operators (log, ln, factorial, roots, trig, arithmetic)
    expr = re.sub(r"\blog\s+base\s+([-+]?\d+(?:\.\d+)?)\s+(?:of\s+)?([-+]?\d+(?:\.\d+)?)", r"log(\2, \1)", expr)
    expr = re.sub(r"\bnatural\s+log(?:arithm)?(?:\s+of)?\s+([-+]?\d+(?:\.\d+)?)", r"ln(\1)", expr)
    expr = re.sub(r"\bln(?:\s+of)?\s+([-+]?\d+(?:\.\d+)?)", r"ln(\1)", expr)
    expr = re.sub(r"\blog2(?:\s+of)?\s+([-+]?\d+(?:\.\d+)?)", r"log2(\1)", expr)
    expr = re.sub(r"\blog10(?:\s+of)?\s+([-+]?\d+(?:\.\d+)?)", r"log(\1)", expr)
    expr = re.sub(r"\blog(?:\s+of)?\s+([-+]?\d+(?:\.\d+)?)", r"log(\1)", expr)
    expr = re.sub(r"\bfactorial(?:\s+of)?\s+([-+]?\d+(?:\.\d+)?)", r"fact(\1)", expr)
    expr = re.sub(r"([-+]?\d+(?:\.\d+)?)\s*(?:factorial|!)", r"fact(\1)", expr)
    expr = re.sub(r"\b(sin|cos|tan)(?:\s+of)?\s+([-+]?\d+(?:\.\d+)?)\s*(?:degrees?|deg)\b", r"\1(radians(\2))", expr)
    expr = re.sub(r"\b(sin|cos|tan)(?:\s+of)?\s+([-+]?\d+(?:\.\d+)?)\b", r"\1(\2)", expr)
    expr = re.sub(r"\bcube root of\s+([-+]?\d+(?:\.\d+)?)", r"cbrt(\1)", expr)
    expr = re.sub(r"\bcbrt of\s+([-+]?\d+(?:\.\d+)?)", r"cbrt(\1)", expr)
    expr = re.sub(r"\bsquare root of\s+([-+]?\d+(?:\.\d+)?)", r"sqrt(\1)", expr)
    expr = re.sub(r"\bsqrt of\s+([-+]?\d+(?:\.\d+)?)", r"sqrt(\1)", expr)
    expr = re.sub(r"([-+]?\d+(?:\.\d+)?)\s+squared\b", r"(\1 ** 2)", expr)
    expr = re.sub(r"([-+]?\d+(?:\.\d+)?)\s+cubed\b", r"(\1 ** 3)", expr)
    expr = re.sub(r"\s+(?:to the power(?: of)?|raised to(?: the power of)?|power)\s+", " ** ", expr)
    expr = re.sub(r"\^", " ** ", expr)
    expr = re.sub(r"\b(?:multiplied by|times|into)\b", " * ", expr)
    expr = re.sub(r"(?<=\d)\s*x\s*(?=\d)", " * ", expr)
    expr = re.sub(r"\b(?:divided by|divide by|over)\b", " / ", expr)
    expr = re.sub(r"\bplus\b", " + ", expr)
    expr = re.sub(r"\bminus\b", " - ", expr)
    expr = re.sub(r"\bmodulo\b|\bmod\b", " % ", expr)
    expr = re.sub(r"\s+", " ", expr).strip()

    # Must look like a genuine math expression (contains digits, an operator/func, and only known math functions/consts)
    if not re.search(r"\d", expr):
        return None
    if not (re.search(r"[+\-*/%()]|\*\*", expr)):
        return None
    if not re.fullmatch(r"[0-9.,\s+\-*/%()a-z]+", expr):
        return None
    ident_tokens = re.findall(r"[a-z]+[0-9]*", expr)
    if any(tok not in _SAFE_FUNCS and tok not in _SAFE_CONSTS for tok in ident_tokens):
        return None

    val = safe_eval_expression(expr)
    fmt = format_indian_number(val, is_currency=is_currency)
    spoken_val = fmt.replace("₹", "") + (" rupees" if is_currency else "")
    return MathResult(
        expression=expr,
        value=val,
        formatted=fmt,
        spoken=f"The answer is {spoken_val}.",
        is_currency=is_currency,
    )


def try_evaluate_math(raw_text: str, last_value: float | None = None) -> MathResult | None:
    """Evaluate math directly, or recover self-corrected final clauses ('What is 68? What is 60 plus 40?')."""
    res = _try_evaluate_math_single(raw_text, last_value=last_value)
    if res is not None:
        return res
    # Handle spoken hesitation/self-correction across sentence boundaries from last clause backward
    clauses = [c.strip() for c in re.split(r"[?!;]+|\.(?=\s+|$)", raw_text or "") if c.strip()]
    if len(clauses) >= 2:
        for clause in reversed(clauses):
            sub = _try_evaluate_math_single(clause, last_value=last_value)
            if sub is not None:
                return sub
    return None

